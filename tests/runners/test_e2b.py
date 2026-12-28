from __future__ import annotations

import asyncio
import json
import warnings
from dataclasses import dataclass
from math import inf, nan
from typing import Any

import pytest
from tests.lost_worker_lease import LoopTime
from tests.provider_traceback_assertions import is_cayu_source_filename

from cayu.runners import (
    DEFAULT_E2B_CWD,
    E2BGuestHandoffError,
    E2BGuestProvisioner,
    E2BRunner,
    E2BWorkspaceCapability,
    ExecCommand,
    ExecResult,
    RemoteWorkspaceBranchCapability,
    RunnerExecutionError,
)
from cayu.testing.base import verify_provider_credential_isolation
from cayu.tools._redaction import InvocationRedactorSnapshot
from cayu.tools._runner import InvocationRunnerHandle
from cayu.vaults import REDACTED_SECRET, SecretRedactor

# For a cleanup that has to succeed: it ends with its work, so this only has to be
# out of a busy machine's reach.
_UNREACHED_CLEANUP_SECONDS = 30.0


@dataclass
class FakeCommandResult:
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    error: str | None = None


class FakeCommandExit(Exception):
    def __init__(self, *, stdout: str, stderr: str, exit_code: int) -> None:
        super().__init__("command exited")
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code


class FakeHandle:
    def __init__(
        self,
        *,
        result: FakeCommandResult | None = None,
        raise_exit: FakeCommandExit | None = None,
    ) -> None:
        self.result = result or FakeCommandResult(stdout="ok", exit_code=0)
        self.raise_exit = raise_exit
        self.stdin: list[str] = []
        self.stdin_closed = False
        self.killed = False
        self.fail_kill = False
        self.hang_kill = False
        self.wait_started = asyncio.Event()

    async def wait(self) -> FakeCommandResult:
        self.wait_started.set()
        if self.raise_exit is not None:
            raise self.raise_exit
        return self.result

    async def send_stdin(self, data: str) -> None:
        self.stdin.append(data)

    async def close_stdin(self) -> None:
        self.stdin_closed = True

    async def kill(self) -> bool:
        if self.hang_kill:
            await asyncio.sleep(30)
        if self.fail_kill:
            raise RuntimeError("kill failed")
        self.killed = True
        return True


class BlockingHandle(FakeHandle):
    async def wait(self) -> FakeCommandResult:
        self.wait_started.set()
        await asyncio.sleep(30)
        return FakeCommandResult()


@pytest.mark.anyio
@pytest.mark.parametrize("acknowledged", [False, True])
@pytest.mark.parametrize("policy", ["command", "none", "sandbox"])
async def test_transport_failure_settles_or_fences_command(acknowledged, policy):
    sandbox = FakeSandbox()
    entered = asyncio.Event()
    release = asyncio.Event()

    class Handle(FakeHandle):
        async def wait(self):
            entered.set()
            await release.wait()
            raise ConnectionResetError("private-transport-canary")

    handle = Handle()

    async def run(*args, **kwargs):
        if acknowledged:
            return handle
        entered.set()
        await release.wait()
        raise ConnectionResetError("private-transport-canary")

    sandbox.commands.run = run
    runner = E2BRunner(sandbox, cancellation_cleanup=policy, e2b_module=FakeE2BModule)
    task = asyncio.create_task(runner.exec(ExecCommand.process("true")))
    await asyncio.wait_for(entered.wait(), 10)
    release.set()
    with pytest.raises(RunnerExecutionError) as caught:
        await task
    assert "private-transport-canary" not in str(caught.value)
    assert caught.value.artifacts[-1]["type"] == "cayu.runner_cleanup.v1"
    if policy == "sandbox":
        assert runner.lifecycle_state == "closed"
    elif policy == "command" and acknowledged:
        assert handle.killed and runner.lifecycle_state == "reusable"
    else:
        assert runner.lifecycle_state == "poisoned"
        with pytest.raises(RuntimeError):
            runner.reopen_exec()


@pytest.mark.anyio
@pytest.mark.parametrize("cancel_setup", [False, True, "cleanup"])
async def test_constructor_rollback_retains_stalled_kill_and_retry(cancel_setup):
    from cayu.runners._cleanup import runner_cancellation_failure

    reset_fake_e2b()
    sandbox = FakeSandbox()
    FakeAsyncSandbox.next_sandbox = sandbox
    setup = asyncio.Event()
    cleaning = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def setup_command(*args, **kwargs):
        setup.set()
        if cancel_setup is True:
            await asyncio.Event().wait()
        raise RuntimeError("setup failed")

    async def kill():
        calls.append("kill")
        cleaning.set()
        await release.wait()
        if len(calls) == 1:
            raise ConnectionError("deletion acknowledgement lost")
        return False  # The exact sandbox was deleted by the first call.

    sandbox.commands.run = setup_command
    sandbox.kill = kill
    task = asyncio.create_task(E2BRunner.create(e2b_module=FakeE2BModule, cancel_timeout_s=0.05))
    try:
        await asyncio.wait_for(setup.wait(), 1)
        if cancel_setup is True:
            task.cancel("setup")
        await asyncio.wait_for(cleaning.wait(), 1)
        if cancel_setup:
            task.cancel("cleanup")
            with pytest.raises(asyncio.CancelledError) as caught:
                await task
            assert task.cancelled() and task.cancelling() == (2 if cancel_setup is True else 1)
            failure = runner_cancellation_failure(caught.value)
            if cancel_setup is True:
                assert isinstance(failure, TimeoutError)
            else:
                assert isinstance(failure, ExceptionGroup)
                assert isinstance(failure.exceptions[0], RuntimeError)
                assert isinstance(failure.exceptions[1], TimeoutError)
        else:
            with pytest.raises(ExceptionGroup) as caught:
                await task
            assert isinstance(caught.value.exceptions[0], RuntimeError)
            assert isinstance(caught.value.exceptions[1], TimeoutError)
        assert await E2BRunner.drain_failed_creations(timeout_s=0.01) == 1
        drain = asyncio.create_task(E2BRunner.drain_failed_creations(timeout_s=1))
        await asyncio.sleep(0)
        drain.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drain
        assert drain.cancelled() and drain.cancelling() == 1
        assert calls == ["kill"]
        release.set()
        assert await E2BRunner.drain_failed_creations(timeout_s=1) == 1
        assert await E2BRunner.drain_failed_creations(timeout_s=1) == 0
        assert calls == ["kill", "kill"]
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await E2BRunner.drain_failed_creations(timeout_s=1)


class FakeCommands:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.next_handle: FakeHandle = FakeHandle()
        self.fail_next_setup = False
        self.cancel_next_background = False
        self.timeout_next_background = False
        self.background_delay_s = 0.0
        self.start_cancelled = False
        self.hang_after_start_cancel = False
        self.return_after_start_cancel_delay_s: float | None = None
        self.foreground_results: list[FakeCommandResult] = []
        self.foreground_exceptions: dict[int, Exception] = {}
        self.foreground_call_count = 0
        self.stdout_chunks = ["abcdef"]
        self.stderr_chunks = ["uvwxyz"]

    async def run(self, cmd: str, **kwargs: Any) -> Any:
        self.calls.append({"cmd": cmd, **kwargs})
        if kwargs.get("background"):
            if self.background_delay_s:
                try:
                    await asyncio.sleep(self.background_delay_s)
                except asyncio.CancelledError:
                    self.start_cancelled = True
                    if self.hang_after_start_cancel:
                        await asyncio.sleep(30)
                    if self.return_after_start_cancel_delay_s is not None:
                        await asyncio.sleep(self.return_after_start_cancel_delay_s)
                        return self.next_handle
                    raise
            if self.cancel_next_background:
                self.cancel_next_background = False
                raise asyncio.CancelledError
            if self.timeout_next_background:
                self.timeout_next_background = False
                raise TimeoutError
            on_stdout = kwargs.get("on_stdout")
            on_stderr = kwargs.get("on_stderr")
            if on_stdout is not None:
                for chunk in self.stdout_chunks:
                    maybe = on_stdout(chunk)
                    if hasattr(maybe, "__await__"):
                        await maybe
            if on_stderr is not None:
                for chunk in self.stderr_chunks:
                    maybe = on_stderr(chunk)
                    if hasattr(maybe, "__await__"):
                        await maybe
            return self.next_handle
        if self.fail_next_setup:
            self.fail_next_setup = False
            raise RuntimeError("setup failed")
        self.foreground_call_count += 1
        if error := self.foreground_exceptions.get(self.foreground_call_count):
            raise error
        if self.foreground_results:
            return self.foreground_results.pop(0)
        return FakeCommandResult()


class FakeFiles:
    def __init__(self) -> None:
        self.writes: list[dict[str, Any]] = []
        self.write_error: Exception | None = None

    async def write(self, path: str, data: bytes, **kwargs: Any) -> None:
        if self.write_error is not None:
            raise self.write_error
        self.writes.append({"path": path, "data": data, **kwargs})


class FakeSandbox:
    def __init__(self, sandbox_id: str = "e2b_123") -> None:
        self.sandbox_id = sandbox_id
        self.commands = FakeCommands()
        self.files = FakeFiles()
        self.kill_calls = 0
        self.fail_kill = False
        self.hang_kill = False

    async def kill(self) -> bool:
        if self.hang_kill:
            await asyncio.sleep(30)
        if self.fail_kill:
            raise RuntimeError("sandbox kill failed")
        self.kill_calls += 1
        return True


class CoordinatedKillSandbox(FakeSandbox):
    def __init__(self) -> None:
        super().__init__()
        self.kill_started = asyncio.Event()
        self.release_kill = asyncio.Event()

    async def kill(self) -> bool:
        self.kill_started.set()
        await self.release_kill.wait()
        self.kill_calls += 1
        return True


class SelfCancellingKillSandbox(FakeSandbox):
    async def kill(self) -> bool:
        self.kill_calls += 1
        raise asyncio.CancelledError


class FakeAsyncSandbox:
    created: list[dict[str, Any]] = []
    connected: list[dict[str, Any]] = []
    next_sandbox: FakeSandbox | None = None

    @classmethod
    async def create(cls, **kwargs: Any) -> FakeSandbox:
        cls.created.append(dict(kwargs))
        sandbox = cls.next_sandbox or FakeSandbox()
        cls.next_sandbox = sandbox
        return sandbox

    @classmethod
    async def connect(cls, sandbox_id: str, **kwargs: Any) -> FakeSandbox:
        cls.connected.append({"sandbox_id": sandbox_id, **kwargs})
        sandbox = cls.next_sandbox or FakeSandbox(sandbox_id)
        cls.next_sandbox = sandbox
        return sandbox


@pytest.mark.parametrize(
    "options",
    [
        {"cancel_timeout_s": 0},
        {"cancel_timeout_s": -1},
        {"cancel_timeout_s": inf},
        {"cancel_timeout_s": nan},
        {"cancel_timeout_s": True},
        {"exec_user": ""},
        {"env_overlay": object()},
    ],
)
@pytest.mark.parametrize("factory", ["create", "from_existing"])
def test_e2b_create_validates_constructor_inputs_before_allocation(
    options: dict[str, Any], factory: str
) -> None:
    async def run() -> None:
        reset_fake_e2b()
        with pytest.raises((TypeError, ValueError)):
            if factory == "create":
                await E2BRunner.create(e2b_module=FakeE2BModule, **options)
            else:
                await E2BRunner.from_existing("existing", e2b_module=FakeE2BModule, **options)
        assert FakeAsyncSandbox.created == []
        assert FakeAsyncSandbox.connected == []

    asyncio.run(run())


class FakeE2BModule:
    AsyncSandbox = FakeAsyncSandbox


@dataclass(frozen=True)
class FakeSandboxQuery:
    metadata: dict[str, str] | None = None


@dataclass(frozen=True)
class FakeSandboxInfo:
    sandbox_id: str
    metadata: dict[str, str]


class FakeSandboxPaginator:
    def __init__(self, entries: list[FakeSandboxInfo]) -> None:
        self._entries = entries
        self.has_next = True

    async def next_items(self) -> list[FakeSandboxInfo]:
        self.has_next = False
        return self._entries


class AmbiguousCreateAsyncSandbox:
    active: dict[str, FakeSandboxInfo] = {}
    started: asyncio.Event | None = None
    allocate = True
    publish_after_cancel = False
    publish_delay_s = 0.05
    list_calls: list[dict[str, Any]] = []
    kill_calls: list[dict[str, Any]] = []
    late_tasks: set[asyncio.Task[None]] = set()

    @classmethod
    async def create(cls, **kwargs: Any) -> FakeSandbox:
        metadata = dict(kwargs["metadata"])
        sandbox_id = "e2b_ambiguous"
        info = FakeSandboxInfo(
            sandbox_id=sandbox_id,
            metadata=metadata,
        )
        if cls.allocate and not cls.publish_after_cancel:
            cls.active[sandbox_id] = info
        assert cls.started is not None
        cls.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if cls.allocate and cls.publish_after_cancel:

                async def publish_late() -> None:
                    await asyncio.sleep(cls.publish_delay_s)
                    cls.active[sandbox_id] = info

                task = asyncio.create_task(publish_late())
                cls.late_tasks.add(task)
                task.add_done_callback(cls.late_tasks.discard)
            raise
        raise AssertionError("ambiguous create should have been cancelled")

    @classmethod
    def list(
        cls,
        *,
        query: FakeSandboxQuery,
        limit: int,
        **kwargs: Any,
    ) -> FakeSandboxPaginator:
        cls.list_calls.append({"query": query, "limit": limit, **kwargs})
        matching = [
            info
            for info in cls.active.values()
            if all(info.metadata.get(key) == value for key, value in (query.metadata or {}).items())
        ]
        return FakeSandboxPaginator(matching)

    @classmethod
    async def kill(cls, sandbox_id: str, **kwargs: Any) -> bool:
        cls.kill_calls.append({"sandbox_id": sandbox_id, **kwargs})
        return cls.active.pop(sandbox_id, None) is not None


class AmbiguousCreateE2BModule:
    AsyncSandbox = AmbiguousCreateAsyncSandbox
    SandboxQuery = FakeSandboxQuery


class LateReturningCreateAsyncSandbox:
    sandbox = FakeSandbox("e2b_late_return")
    started: asyncio.Event | None = None

    @classmethod
    async def create(cls, **_kwargs: Any) -> FakeSandbox:
        assert cls.started is not None
        cls.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)
            return cls.sandbox
        raise AssertionError("late create should have been cancelled")

    @classmethod
    def list(cls, **_kwargs: Any) -> FakeSandboxPaginator:
        return FakeSandboxPaginator([])

    @classmethod
    async def kill(cls, _sandbox_id: str, **_kwargs: Any) -> bool:
        return False


class LateReturningCreateE2BModule:
    AsyncSandbox = LateReturningCreateAsyncSandbox
    SandboxQuery = FakeSandboxQuery


def reset_fake_e2b() -> None:
    FakeAsyncSandbox.created = []
    FakeAsyncSandbox.connected = []
    FakeAsyncSandbox.next_sandbox = None


@pytest.mark.parametrize("invalid_text", ("/workspace\x00bad", "/workspace\ud800bad"))
def test_e2b_runner_rejects_nonportable_default_cwd(invalid_text: str) -> None:
    with pytest.raises(ValueError, match="default_cwd"):
        E2BRunner(object(), sandbox_id="e2b-test", default_cwd=invalid_text)

    runner = E2BRunner(object(), sandbox_id="e2b-test")
    runner.default_cwd = invalid_text
    with pytest.raises(ValueError, match="default_cwd"):
        runner.resolve_cwd()


def test_e2b_runner_explicitly_exposes_remote_workspace_branch_capability() -> None:
    runner = E2BRunner(object(), sandbox_id="sensitive-allocation-handle")

    capability = runner.workspace_capability(RemoteWorkspaceBranchCapability)

    assert capability is not None
    assert capability.resource_key == ("e2b", "sensitive-allocation-handle")
    assert capability.protocol_version == "cayu-runner-workspace-branch-v1"
    assert capability.allocation_fingerprint.startswith("sha256:")
    assert "sensitive-allocation-handle" not in capability.allocation_fingerprint


def test_e2b_runner_subclass_does_not_inherit_unproven_branch_capability() -> None:
    class ExtendedE2BRunner(E2BRunner):
        pass

    runner = ExtendedE2BRunner(object(), sandbox_id="extended-allocation")

    assert runner.workspace_capability(RemoteWorkspaceBranchCapability) is None
    assert runner.workspace_capability(E2BWorkspaceCapability) is not None


def test_e2b_runner_create_passes_e2b_lifecycle_options() -> None:
    async def run() -> E2BRunner:
        reset_fake_e2b()
        return await E2BRunner.create(
            template="base",
            sandbox_timeout_s=600,
            metadata={"session": "s1"},
            envs={"BOOT": "1"},
            allow_internet_access=False,
            network={"deny_out": ["0.0.0.0/0"]},
            lifecycle={"on_timeout": "kill"},
            e2b_module=FakeE2BModule,
            api_key="test",
        )

    runner = asyncio.run(run())

    assert runner.sandbox_id == "e2b_123"
    assert runner.default_cwd == DEFAULT_E2B_CWD
    assert runner.close_action == "kill"
    assert FakeAsyncSandbox.created == [
        {
            "secure": True,
            "allow_internet_access": False,
            "template": "base",
            "timeout": 600,
            "metadata": {"session": "s1"},
            "envs": {"BOOT": "1"},
            "network": {"deny_out": ["0.0.0.0/0"]},
            "lifecycle": {"on_timeout": "kill"},
            "api_key": "test",
        }
    ]
    assert runner._sandbox.commands.calls[0] == {
        "cmd": "mkdir -p /home/user/workspace",
        "cwd": "/",
        "timeout": 60,
    }


def test_e2b_runner_from_existing_connects_without_claiming_lifecycle() -> None:
    async def run() -> E2BRunner:
        reset_fake_e2b()
        return await E2BRunner.from_existing(
            "e2b_existing",
            sandbox_timeout_s=300,
            e2b_module=FakeE2BModule,
            api_key="test",
        )

    runner = asyncio.run(run())

    assert runner.sandbox_id == "e2b_existing"
    assert runner.close_action == "none"
    assert FakeAsyncSandbox.connected == [
        {"sandbox_id": "e2b_existing", "timeout": 300, "api_key": "test"}
    ]
    assert runner._sandbox.commands.calls[0] == {
        "cmd": "mkdir -p /home/user/workspace",
        "cwd": "/",
        "timeout": 60,
    }


def test_e2b_runner_from_existing_can_skip_default_cwd_setup() -> None:
    async def run() -> E2BRunner:
        reset_fake_e2b()
        return await E2BRunner.from_existing(
            "e2b_existing",
            ensure_default_cwd=False,
            e2b_module=FakeE2BModule,
        )

    runner = asyncio.run(run())

    assert runner.sandbox_id == "e2b_existing"
    assert runner._sandbox.commands.calls == []


def test_e2b_hardened_recovery_reattaches_unique_durable_handoff_without_create() -> None:
    class RecoverableAsyncSandbox(FakeAsyncSandbox):
        @classmethod
        def list(
            cls,
            *,
            query: FakeSandboxQuery,
            limit: int,
            **_options: Any,
        ) -> FakeSandboxPaginator:
            assert limit == 100
            assert query.metadata == {"cayu_guest_handoff_id": f"ealloc_{'a' * 32}"}
            return FakeSandboxPaginator(
                [
                    FakeSandboxInfo(
                        sandbox_id="e2b_existing",
                        metadata=dict(query.metadata),
                    )
                ]
            )

    class RecoverableE2BModule:
        AsyncSandbox = RecoverableAsyncSandbox
        SandboxQuery = FakeSandboxQuery

    async def run() -> E2BRunner:
        reset_fake_e2b()
        RecoverableAsyncSandbox.created = []
        RecoverableAsyncSandbox.connected = []
        return await E2BRunner.recover_hardened(
            f"ealloc_{'a' * 32}",
            e2b_module=RecoverableE2BModule,
        )

    runner = asyncio.run(run())

    assert runner.sandbox_id == "e2b_existing"
    assert RecoverableAsyncSandbox.created == []
    assert RecoverableAsyncSandbox.connected == [{"sandbox_id": "e2b_existing"}]


def test_e2b_hardened_recovery_replays_protected_bootstrap_content_bound() -> None:
    class RecoverableAsyncSandbox(FakeAsyncSandbox):
        @classmethod
        def list(
            cls,
            *,
            query: FakeSandboxQuery,
            limit: int,
            **_options: Any,
        ) -> FakeSandboxPaginator:
            assert limit == 100
            return FakeSandboxPaginator(
                [
                    FakeSandboxInfo(
                        sandbox_id="e2b_existing",
                        metadata=dict(query.metadata),
                    )
                ]
            )

    class RecoverableE2BModule:
        AsyncSandbox = RecoverableAsyncSandbox
        SandboxQuery = FakeSandboxQuery

    async def bootstrap(provisioner: E2BGuestProvisioner) -> None:
        await provisioner.install_directory("/opt/cayu", mode=0o755)
        await provisioner.install_file("/opt/cayu/config", b"exact", mode=0o444)

    async def run() -> E2BRunner:
        reset_fake_e2b()
        RecoverableAsyncSandbox.next_sandbox = FakeSandbox("e2b_existing")
        return await E2BRunner.recover_hardened(
            f"ealloc_{'b' * 32}",
            bootstrap=bootstrap,
            e2b_module=RecoverableE2BModule,
        )

    runner = asyncio.run(run())
    installation_calls = [
        call
        for call in runner._sandbox.commands.calls
        if "CAYU_PROTECTED_ALLOW_EXISTING_EXACT" in call.get("envs", {})
    ]
    assert len(installation_calls) == 2
    assert all(
        call["envs"]["CAYU_PROTECTED_ALLOW_EXISTING_EXACT"] == "1" for call in installation_calls
    )
    assert runner._sandbox.files.writes[0]["data"] == b"exact"


def test_e2b_hardened_recovery_rejects_mismatched_protected_bootstrap() -> None:
    class RecoverableAsyncSandbox(FakeAsyncSandbox):
        @classmethod
        def list(
            cls,
            *,
            query: FakeSandboxQuery,
            limit: int,
            **_options: Any,
        ) -> FakeSandboxPaginator:
            assert limit == 100
            return FakeSandboxPaginator(
                [
                    FakeSandboxInfo(
                        sandbox_id="e2b_existing",
                        metadata=dict(query.metadata),
                    )
                ]
            )

    class RecoverableE2BModule:
        AsyncSandbox = RecoverableAsyncSandbox
        SandboxQuery = FakeSandboxQuery

    async def bootstrap(provisioner: E2BGuestProvisioner) -> None:
        await provisioner.install_file("/opt/cayu/config", b"expected", mode=0o444)

    async def run() -> tuple[E2BGuestHandoffError, FakeSandbox]:
        reset_fake_e2b()
        sandbox = FakeSandbox("e2b_existing")
        # Fence, harden, and staging succeed; the content-bound installation
        # reports that the existing protected asset differs.
        sandbox.commands.foreground_results = [
            FakeCommandResult(),
            FakeCommandResult(),
            FakeCommandResult(),
            FakeCommandResult(exit_code=46),
        ]
        RecoverableAsyncSandbox.next_sandbox = sandbox
        with pytest.raises(E2BGuestHandoffError) as exc_info:
            await E2BRunner.recover_hardened(
                f"ealloc_{'c' * 32}",
                bootstrap=bootstrap,
                e2b_module=RecoverableE2BModule,
            )
        return exc_info.value, sandbox

    error, sandbox = asyncio.run(run())
    assert error.phase == "bootstrap"
    assert sandbox.kill_calls == 0


def test_e2b_reconnect_passes_provider_credential_isolation_probe(
    provider_credential_canaries,
) -> None:
    class ProbeCommands(FakeCommands):
        async def run(self, cmd: str, **kwargs: Any) -> Any:
            self.calls.append({"cmd": cmd, **kwargs})
            if not kwargs.get("background"):
                return FakeCommandResult()
            stdout = kwargs.get("on_stdout")
            assert stdout is not None
            await stdout(
                json.dumps(
                    {
                        "environment": dict(kwargs.get("envs", {})),
                        "auth_paths": {},
                        "auth_scan_complete": True,
                        "provider_canary_matches": [],
                        "detector_control_match": True,
                    },
                    sort_keys=True,
                )
            )
            return FakeHandle(result=FakeCommandResult())

    async def run():
        reset_fake_e2b()
        sandbox = FakeSandbox("e2b_credential_probe")
        sandbox.commands = ProbeCommands()
        FakeAsyncSandbox.next_sandbox = sandbox
        runner = await E2BRunner.from_existing(
            "e2b_credential_probe",
            ensure_default_cwd=False,
            e2b_module=FakeE2BModule,
        )
        evidence = await verify_provider_credential_isolation(
            runner,
            adapter="e2b",
            scope="isolated_guest",
            provider_canaries=provider_credential_canaries.values,
            operational_env={
                "CAYU_PROBE_VISIBLE": provider_credential_canaries.positive_env[
                    "CAYU_PROBE_VISIBLE"
                ]
            },
            workload_env={
                "CAYU_WORKLOAD_TOKEN": provider_credential_canaries.positive_env[
                    "CAYU_WORKLOAD_TOKEN"
                ]
            },
            guest_auth_search_paths={"mounted_workspace": "/workspace"},
        )
        return evidence, sandbox

    evidence, sandbox = asyncio.run(run())

    assert evidence.status == "verified"
    assert "os.walk(root" in sandbox.commands.calls[-1]["cmd"]
    assert provider_credential_canaries.positive_env.items() <= (
        sandbox.commands.calls[-1]["envs"].items()
    )
    assert all(
        value not in repr(sandbox.commands.calls)
        for value in provider_credential_canaries.values.values()
    )


def test_e2b_runner_hardened_handoff_seals_root_capability() -> None:
    retained: list[E2BGuestProvisioner] = []
    phases: list[str] = []

    async def bootstrap(provisioner: E2BGuestProvisioner) -> None:
        retained.append(provisioner)
        phases.append("bootstrap")
        await provisioner.install_directory("/opt/cayu/verification", mode=0o700)
        await provisioner.install_file(
            "/opt/cayu/verification/pristine.txt",
            b"trusted",
            mode=0o444,
        )

    async def guest_setup(runner: E2BRunner) -> None:
        assert retained[0].is_sealed is True
        phases.append("guest_setup")
        await runner.exec(ExecCommand.process("guest-setup-marker"))

    async def guest_probe(runner: E2BRunner) -> None:
        phases.append("guest_probe")
        await runner.exec(ExecCommand.process("guest-probe-marker"))

    async def run() -> tuple[E2BRunner, FakeSandbox]:
        reset_fake_e2b()
        runner = await E2BRunner.create_hardened(
            template="base",
            metadata={"session": "s1"},
            env_overlay={
                "BASH_ENV": "/home/user/workspace/guest-bootstrap.sh",
                "CAYU_GUEST_USER": "root",
                "LD_PRELOAD": "/home/user/workspace/guest.so",
                "PATH": "/home/user/workspace/bin",
                "PYTHONPATH": "/home/user/workspace",
            },
            bootstrap=bootstrap,
            guest_setup=guest_setup,
            guest_probe=guest_probe,
            e2b_module=FakeE2BModule,
        )
        sandbox = FakeAsyncSandbox.next_sandbox
        assert sandbox is not None
        return runner, sandbox

    runner, sandbox = asyncio.run(run())

    assert phases == ["bootstrap", "guest_setup", "guest_probe"]
    assert runner.exec_user == "user"
    assert retained[0].is_sealed is True
    with pytest.raises(RuntimeError, match="sealed"):
        asyncio.run(retained[0].install_file("/opt/cayu/late.txt", b"late"))
    with pytest.raises(RuntimeError, match="Raw E2B filesystem"):
        runner.filesystem()
    assert FakeAsyncSandbox.created[0]["secure"] is True
    assert FakeAsyncSandbox.created[0]["allow_internet_access"] is False
    assert FakeAsyncSandbox.created[0]["metadata"]["session"] == "s1"
    assert len(FakeAsyncSandbox.created[0]["metadata"]["cayu_guest_handoff_id"]) == 32
    assert sandbox.files.writes[0]["data"] == b"trusted"
    assert sandbox.files.writes[0]["user"] == "root"
    assert b"trusted" not in repr(sandbox.commands.calls).encode()
    root_calls = [call for call in sandbox.commands.calls if call.get("user") == "root"]
    assert any("iptables -I OUTPUT" in call["cmd"] for call in root_calls)
    assert any(
        call.get("envs", {}).get("CAYU_PROTECTED_PATH") == "/opt/cayu/verification/pristine.txt"
        for call in root_calls
    )
    protected_file_root_checks = [
        call
        for call in root_calls
        if call.get("envs", {}).get("CAYU_PROTECTED_PATH") == "/opt/cayu/verification/pristine.txt"
        and "stat -c %u" in call["cmd"]
    ]
    assert len(protected_file_root_checks) == 2
    guest_calls = [call for call in sandbox.commands.calls if call.get("user") == "user"]
    assert any("sudo -n true" in call["cmd"] for call in guest_calls)
    assert any("CAYU_PROTECTED_PATH" in call.get("envs", {}) for call in guest_calls)
    verification_calls = [
        (index, call)
        for index, call in enumerate(sandbox.commands.calls)
        if call.get("user") == "user" and "sudo -n true" in call["cmd"]
    ]
    assert len(verification_calls) == 2
    guest_setup_index = next(
        index
        for index, call in enumerate(sandbox.commands.calls)
        if call["cmd"].endswith("; guest-setup-marker")
    )
    guest_probe_index = next(
        index
        for index, call in enumerate(sandbox.commands.calls)
        if call["cmd"].endswith("; guest-probe-marker")
    )
    assert (
        verification_calls[0][0] < guest_setup_index < guest_probe_index < verification_calls[1][0]
    )
    verification = verification_calls[0][1]
    assert verification["envs"]["CAYU_GUEST_USER"] == "user"
    assert verification["envs"]["PATH"] == "/usr/sbin:/usr/bin:/sbin:/bin"
    assert verification["envs"]["BASH_ENV"] == "/dev/null"
    assert verification["envs"]["LD_PRELOAD"] == ""
    assert verification["envs"]["PYTHONPATH"] == ""
    runner.exec_user = "root"
    asyncio.run(runner.exec(ExecCommand.process("whoami")))
    assert sandbox.commands.calls[-1]["user"] == "user"
    workspace = runner.workspace_capability(E2BWorkspaceCapability)
    assert workspace is not None
    with pytest.raises(ValueError, match="pinned"):
        asyncio.run(workspace.get_info(".", user="root", request_timeout_s=None))


@pytest.mark.parametrize(
    ("path", "error"),
    [
        ("relative/path", "absolute"),
        ("/home/user/workspace/protected", "guest-writable"),
        ("/home/user/protected", "guest-writable"),
        ("/tmp/protected", "guest-writable"),
        ("/etc/../tmp/protected", "normalized"),
        ("/", "cannot be root"),
    ],
)
def test_e2b_guest_provisioner_rejects_unsafe_paths(path: str, error: str) -> None:
    provisioner = E2BGuestProvisioner._create(
        FakeSandbox(),
        default_cwd=DEFAULT_E2B_CWD,
        guest_user="user",
        operation_timeout_s=5,
        max_file_bytes=1024,
    )

    with pytest.raises(ValueError, match=error):
        asyncio.run(provisioner.install_file(path, b"trusted"))


@pytest.mark.parametrize(
    ("mode", "error_type"),
    [
        (True, TypeError),
        (0o666, ValueError),
        (0o646, ValueError),
        (0o777, ValueError),
        (0o1755, ValueError),
    ],
)
def test_e2b_guest_provisioner_rejects_unsafe_modes(
    mode: Any,
    error_type: type[Exception],
) -> None:
    provisioner = E2BGuestProvisioner._create(
        FakeSandbox(),
        default_cwd=DEFAULT_E2B_CWD,
        guest_user="user",
        operation_timeout_s=5,
        max_file_bytes=1024,
    )

    with pytest.raises(error_type, match="mode"):
        asyncio.run(provisioner.install_file("/opt/cayu/trusted", b"trusted", mode=mode))


def test_e2b_guest_provisioner_enforces_file_size_and_content_type() -> None:
    provisioner = E2BGuestProvisioner._create(
        FakeSandbox(),
        default_cwd=DEFAULT_E2B_CWD,
        guest_user="user",
        operation_timeout_s=5,
        max_file_bytes=4,
    )

    asyncio.run(provisioner.install_file("/opt/cayu/exact", b"1234"))
    with pytest.raises(ValueError, match="exceeds 4 bytes"):
        asyncio.run(provisioner.install_file("/opt/cayu/large", b"12345"))
    with pytest.raises(TypeError, match="str or bytes"):
        asyncio.run(provisioner.install_file("/opt/cayu/type", bytearray(b"1234")))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="owner-traversable"):
        asyncio.run(provisioner.install_directory("/opt/cayu/no-traverse", mode=0o644))


def test_e2b_guest_provisioner_rejects_duplicate_asset_paths() -> None:
    provisioner = E2BGuestProvisioner._create(
        FakeSandbox(),
        default_cwd=DEFAULT_E2B_CWD,
        guest_user="user",
        operation_timeout_s=5,
        max_file_bytes=1024,
    )

    asyncio.run(provisioner.install_directory("/opt/cayu/trusted"))
    with pytest.raises(ValueError, match="already registered"):
        asyncio.run(provisioner.install_directory("/opt/cayu/trusted", mode=0o700))


def test_e2b_guest_provisioner_cannot_be_constructed_outside_handoff() -> None:
    with pytest.raises(TypeError, match="issued only"):
        E2BGuestProvisioner(
            FakeSandbox(),
            default_cwd=DEFAULT_E2B_CWD,
            guest_user="user",
            operation_timeout_s=5,
            max_file_bytes=1024,
        )


def test_e2b_handoff_failure_kills_sandbox_and_preserves_primary_error() -> None:
    primary = RuntimeError("guest setup failed")
    retained: list[E2BGuestProvisioner] = []

    async def bootstrap(provisioner: E2BGuestProvisioner) -> None:
        retained.append(provisioner)

    async def fail_setup(_runner: E2BRunner) -> None:
        raise primary

    async def run() -> FakeSandbox:
        reset_fake_e2b()
        with pytest.raises(RuntimeError) as exc_info:
            await E2BRunner.create_hardened(
                bootstrap=bootstrap,
                guest_setup=fail_setup,
                e2b_module=FakeE2BModule,
            )
        assert exc_info.value is primary
        sandbox = FakeAsyncSandbox.next_sandbox
        assert sandbox is not None
        return sandbox

    sandbox = asyncio.run(run())

    assert sandbox.kill_calls == 1
    assert retained[0].is_sealed is True


def test_e2b_handoff_cleanup_failure_preserves_both_errors() -> None:
    primary = RuntimeError("guest probe failed")

    async def fail_probe(_runner: E2BRunner) -> None:
        raise primary

    async def run() -> BaseExceptionGroup:
        reset_fake_e2b()
        sandbox = FakeSandbox()
        sandbox.fail_kill = True
        FakeAsyncSandbox.next_sandbox = sandbox
        with pytest.raises(BaseExceptionGroup) as exc_info:
            await E2BRunner.create_hardened(
                guest_probe=fail_probe,
                e2b_module=FakeE2BModule,
            )
        sandbox.fail_kill = False
        assert await E2BRunner.drain_failed_creations(timeout_s=1) == 0
        return exc_info.value

    error = asyncio.run(run())

    assert error.exceptions[0] is primary
    assert isinstance(error.exceptions[1], RuntimeError)
    assert "sandbox kill failed" in str(error.exceptions[1])


def test_e2b_handoff_cleanup_timeout_preserves_primary_failure() -> None:
    primary = RuntimeError("guest probe failed")

    async def fail_probe(_runner: E2BRunner) -> None:
        raise primary

    async def run() -> BaseExceptionGroup:
        reset_fake_e2b()
        sandbox = CoordinatedKillSandbox()
        FakeAsyncSandbox.next_sandbox = sandbox
        with pytest.raises(BaseExceptionGroup) as exc_info:
            await E2BRunner.create_hardened(
                guest_probe=fail_probe,
                cleanup_timeout_s=0.01,
                e2b_module=FakeE2BModule,
            )
        assert await E2BRunner.drain_failed_creations(timeout_s=0.01) == 1
        sandbox.release_kill.set()
        assert await E2BRunner.drain_failed_creations(timeout_s=1) == 0
        return exc_info.value

    error = asyncio.run(run())

    assert error.exceptions[0] is primary
    assert isinstance(error.exceptions[1], TimeoutError)
    assert "rollback has not settled" in str(error.exceptions[1])


def test_e2b_handoff_cleanup_self_cancellation_preserves_primary_failure() -> None:
    primary = RuntimeError("guest probe failed")

    async def fail_probe(_runner: E2BRunner) -> None:
        raise primary

    async def run() -> tuple[BaseExceptionGroup, SelfCancellingKillSandbox]:
        reset_fake_e2b()
        sandbox = SelfCancellingKillSandbox()
        FakeAsyncSandbox.next_sandbox = sandbox
        with pytest.raises(BaseExceptionGroup) as exc_info:
            await E2BRunner.create_hardened(
                guest_probe=fail_probe,
                e2b_module=FakeE2BModule,
            )
        assert sandbox.kill_calls == 1
        sandbox.kill = FakeSandbox.kill.__get__(sandbox)
        assert await E2BRunner.drain_failed_creations(timeout_s=1) == 0
        return exc_info.value, sandbox

    error, sandbox = asyncio.run(run())

    assert error.exceptions[0] is primary
    assert isinstance(error.exceptions[1], RuntimeError)
    assert str(error.exceptions[1]) == (
        "E2B guest handoff rollback cancelled without caller cancellation."
    )
    assert sandbox.kill_calls == 2


def test_e2b_handoff_builtin_failure_is_secret_safe() -> None:
    secret = b"secret-verification-archive"

    async def bootstrap(provisioner: E2BGuestProvisioner) -> None:
        await provisioner.install_file("/opt/cayu/pristine.tar", secret)

    async def run() -> E2BGuestHandoffError:
        reset_fake_e2b()
        sandbox = FakeSandbox()
        sandbox.commands.foreground_results = [
            FakeCommandResult(),
            FakeCommandResult(),
            FakeCommandResult(exit_code=73),
        ]
        FakeAsyncSandbox.next_sandbox = sandbox
        with pytest.raises(E2BGuestHandoffError) as exc_info:
            await E2BRunner.create_hardened(
                bootstrap=bootstrap,
                e2b_module=FakeE2BModule,
            )
        return exc_info.value

    error = asyncio.run(run())

    assert error.phase == "bootstrap"
    assert error.exit_code == 73
    assert secret.decode() not in str(error)


def test_e2b_handoff_guest_verification_failure_kills_sandbox() -> None:
    callbacks: list[str] = []

    async def guest_setup(_runner: E2BRunner) -> None:
        callbacks.append("guest_setup")

    async def guest_probe(_runner: E2BRunner) -> None:
        callbacks.append("guest_probe")

    async def run() -> tuple[E2BGuestHandoffError, FakeSandbox]:
        reset_fake_e2b()
        sandbox = FakeSandbox()
        sandbox.commands.foreground_results = [
            FakeCommandResult(),
            FakeCommandResult(),
            FakeCommandResult(exit_code=46),
        ]
        FakeAsyncSandbox.next_sandbox = sandbox
        with pytest.raises(E2BGuestHandoffError) as exc_info:
            await E2BRunner.create_hardened(
                guest_setup=guest_setup,
                guest_probe=guest_probe,
                e2b_module=FakeE2BModule,
            )
        return exc_info.value, sandbox

    error, sandbox = asyncio.run(run())

    assert error.phase == "verification"
    assert error.exit_code == 46
    assert callbacks == []
    assert sandbox.kill_calls == 1


def test_e2b_handoff_command_exit_exception_is_secret_safe() -> None:
    secret = "provider-stderr-secret"

    async def run() -> tuple[E2BGuestHandoffError, FakeSandbox]:
        reset_fake_e2b()
        sandbox = FakeSandbox()
        sandbox.commands.foreground_exceptions[3] = FakeCommandExit(
            stdout=f"stdout {secret}",
            stderr=f"stderr {secret}",
            exit_code=46,
        )
        FakeAsyncSandbox.next_sandbox = sandbox
        with pytest.raises(E2BGuestHandoffError) as exc_info:
            await E2BRunner.create_hardened(e2b_module=FakeE2BModule)
        return exc_info.value, sandbox

    error, sandbox = asyncio.run(run())

    assert error.phase == "verification"
    assert error.exit_code == 46
    assert secret not in str(error)
    assert error.__cause__ is None
    assert sandbox.kill_calls == 1


def test_e2b_handoff_file_transfer_failure_is_secret_safe() -> None:
    secret = "secret-file-payload"

    async def bootstrap(provisioner: E2BGuestProvisioner) -> None:
        await provisioner.install_file("/opt/cayu/pristine.tar", secret)

    async def run() -> tuple[E2BGuestHandoffError, FakeSandbox]:
        reset_fake_e2b()
        sandbox = FakeSandbox()
        sandbox.files.write_error = RuntimeError(f"upload rejected: {secret}")
        FakeAsyncSandbox.next_sandbox = sandbox
        with pytest.raises(E2BGuestHandoffError) as exc_info:
            await E2BRunner.create_hardened(
                bootstrap=bootstrap,
                e2b_module=FakeE2BModule,
            )
        return exc_info.value, sandbox

    error, sandbox = asyncio.run(run())

    assert error.phase == "bootstrap"
    assert str(error) == "E2B guest handoff bootstrap failed: protected file transfer."
    assert secret not in str(error)
    assert sandbox.kill_calls == 1


def test_e2b_hardened_create_rejects_reserved_metadata_and_root_guest() -> None:
    reset_fake_e2b()
    with pytest.raises(ValueError, match="Cayu-owned"):
        asyncio.run(
            E2BRunner.create_hardened(
                metadata={"cayu_guest_handoff_id": "caller"},
                e2b_module=FakeE2BModule,
            )
        )
    with pytest.raises(ValueError, match="must not be root"):
        asyncio.run(E2BRunner.create_hardened(guest_user="root", e2b_module=FakeE2BModule))
    with pytest.raises(ValueError, match="must not be root"):
        asyncio.run(E2BRunner.create_hardened(guest_user="00", e2b_module=FakeE2BModule))
    with pytest.raises(TypeError, match="guest_probe"):
        asyncio.run(E2BRunner.create_hardened(guest_probe=object(), e2b_module=FakeE2BModule))
    with pytest.raises(ValueError, match="owns provider options"):
        asyncio.run(E2BRunner.create_hardened(secure=False, e2b_module=FakeE2BModule))
    with pytest.raises(ValueError, match="owns provider options"):
        asyncio.run(
            E2BRunner.create_hardened(
                envs={"PATH": "/home/user/workspace/bin"},
                e2b_module=FakeE2BModule,
            )
        )
    with pytest.raises(ValueError, match="absolute guest path"):
        asyncio.run(
            E2BRunner.create_hardened(
                default_cwd="relative",
                e2b_module=FakeE2BModule,
            )
        )
    assert FakeAsyncSandbox.created == []


def test_e2b_handoff_timeout_kills_created_sandbox() -> None:
    async def block_probe(_runner: E2BRunner) -> None:
        await asyncio.Event().wait()

    async def run() -> FakeSandbox:
        reset_fake_e2b()
        with pytest.raises(TimeoutError):
            await E2BRunner.create_hardened(
                guest_probe=block_probe,
                handoff_timeout_s=0.01,
                cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                e2b_module=FakeE2BModule,
            )
        sandbox = FakeAsyncSandbox.next_sandbox
        assert sandbox is not None
        return sandbox

    sandbox = asyncio.run(run())

    assert sandbox.kill_calls == 1


@pytest.mark.parametrize("callback_name", ["bootstrap", "guest_setup", "guest_probe"])
def test_e2b_handoff_timeout_does_not_depend_on_callback_cancellation(
    callback_name: str,
) -> None:
    async def run() -> FakeSandbox:
        reset_fake_e2b()
        loop_time = LoopTime()
        cancellation_seen = asyncio.Event()
        release_callback = asyncio.Event()

        async def suppress_cancellation(_capability: Any) -> None:
            # Only here does the handoff's time run out, however slow its start was.
            loop_time.advance(60)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                await release_callback.wait()

        callback_options = {callback_name: suppress_cancellation}
        try:
            with pytest.raises(TimeoutError, match="handoff timed out"):
                await asyncio.wait_for(
                    E2BRunner.create_hardened(
                        handoff_timeout_s=60,
                        cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                        e2b_module=FakeE2BModule,
                        **callback_options,
                    ),
                    timeout=120,
                )
            assert cancellation_seen.is_set()
            sandbox = FakeAsyncSandbox.next_sandbox
            assert sandbox is not None
            assert sandbox.kill_calls == 1
            return sandbox
        finally:
            release_callback.set()
            # Let the detached handoff task observe revocation and terminate so
            # the test also guards against leaving local task work behind.
            await asyncio.sleep(0)
            await asyncio.sleep(0)

    sandbox = asyncio.run(run())

    assert sandbox.kill_calls == 1


def test_e2b_handoff_revocation_stops_shielded_provisioning_between_awaits() -> None:
    async def run() -> FakeSandbox:
        reset_fake_e2b()
        loop_time = LoopTime()
        sandbox = FakeSandbox()
        staging_started = asyncio.Event()
        release_staging = asyncio.Event()
        original_run = sandbox.commands.run

        async def block_staging(cmd: str, **kwargs: Any) -> Any:
            if "/bin/mkdir -p /root/.cayu-handoff-" not in cmd:
                return await original_run(cmd, **kwargs)
            sandbox.commands.calls.append({"cmd": cmd, **kwargs})
            staging_started.set()
            await release_staging.wait()
            return FakeCommandResult()

        sandbox.commands.run = block_staging  # type: ignore[method-assign]
        FakeAsyncSandbox.next_sandbox = sandbox
        provisioning_tasks: list[asyncio.Task[None]] = []

        async def shield_provisioning(provisioner: E2BGuestProvisioner) -> None:
            task = asyncio.create_task(
                provisioner.install_file("/opt/cayu/pristine.tar", b"trusted")
            )
            provisioning_tasks.append(task)
            await asyncio.shield(task)

        handoff = asyncio.create_task(
            E2BRunner.create_hardened(
                bootstrap=shield_provisioning,
                handoff_timeout_s=60,
                cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                e2b_module=FakeE2BModule,
            )
        )
        await asyncio.wait_for(staging_started.wait(), 30)
        loop_time.advance(60)
        with pytest.raises(TimeoutError, match="handoff timed out"):
            await handoff

        release_staging.set()
        with pytest.raises(RuntimeError, match="sealed"):
            await provisioning_tasks[0]
        return sandbox

    sandbox = asyncio.run(run())

    assert sandbox.kill_calls == 1
    assert sandbox.files.writes == []
    assert not any(
        "CAYU_PROTECTED_STAGE" in call.get("envs", {}) for call in sandbox.commands.calls
    )


def test_e2b_handoff_cancellation_kills_created_sandbox() -> None:
    async def run() -> FakeSandbox:
        reset_fake_e2b()
        probe_started = asyncio.Event()

        async def block_probe(_runner: E2BRunner) -> None:
            probe_started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(
            E2BRunner.create_hardened(
                guest_probe=block_probe,
                cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                e2b_module=FakeE2BModule,
            )
        )
        await probe_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        sandbox = FakeAsyncSandbox.next_sandbox
        assert sandbox is not None
        return sandbox

    sandbox = asyncio.run(run())

    assert sandbox.kill_calls == 1


def test_e2b_handoff_preserves_cancellation_pending_beside_primary_failure() -> None:
    primary = RuntimeError("guest probe failed")

    async def fail_with_pending_cancellation(_runner: E2BRunner) -> None:
        current_task = asyncio.current_task()
        assert current_task is not None
        current_task.cancel()
        raise primary

    async def run() -> tuple[BaseExceptionGroup, FakeSandbox]:
        reset_fake_e2b()
        with pytest.raises(BaseExceptionGroup) as exc_info:
            await E2BRunner.create_hardened(
                guest_probe=fail_with_pending_cancellation,
                cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                e2b_module=FakeE2BModule,
            )
        sandbox = FakeAsyncSandbox.next_sandbox
        assert sandbox is not None
        return exc_info.value, sandbox

    error, sandbox = asyncio.run(run())

    assert error.exceptions[0] is primary
    assert isinstance(error.exceptions[1], asyncio.CancelledError)
    assert sandbox.kill_calls == 1


def test_e2b_handoff_preserves_repeated_cancellation_during_cleanup() -> None:
    async def run() -> tuple[
        asyncio.Task[E2BRunner], asyncio.CancelledError, CoordinatedKillSandbox
    ]:
        reset_fake_e2b()
        sandbox = CoordinatedKillSandbox()
        FakeAsyncSandbox.next_sandbox = sandbox
        probe_started = asyncio.Event()

        async def block_probe(_runner: E2BRunner) -> None:
            probe_started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(
            E2BRunner.create_hardened(
                guest_probe=block_probe,
                cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                e2b_module=FakeE2BModule,
            )
        )
        await probe_started.wait()
        task.cancel()
        await sandbox.kill_started.wait()
        task.cancel()
        await asyncio.sleep(0)
        sandbox.release_kill.set()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        return task, exc_info.value, sandbox

    task, error, sandbox = asyncio.run(run())

    assert isinstance(error, asyncio.CancelledError)
    assert task.cancelled() is True
    assert task.cancelling() == 2
    assert sandbox.kill_calls == 1


def test_e2b_handoff_cancellation_remains_authoritative_when_rollback_fails() -> None:
    async def run() -> tuple[asyncio.Task[E2BRunner], asyncio.CancelledError]:
        reset_fake_e2b()
        sandbox = FakeSandbox()
        sandbox.fail_kill = True
        FakeAsyncSandbox.next_sandbox = sandbox
        probe_started = asyncio.Event()

        async def block_probe(_runner: E2BRunner) -> None:
            probe_started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(
            E2BRunner.create_hardened(
                guest_probe=block_probe,
                cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                e2b_module=FakeE2BModule,
            )
        )
        await probe_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        sandbox.fail_kill = False
        assert await E2BRunner.drain_failed_creations(timeout_s=1) == 0
        return task, exc_info.value

    task, error = asyncio.run(run())

    assert task.cancelled() is True
    assert task.cancelling() == 1
    from cayu.runners._cleanup import runner_cancellation_failure

    failure = runner_cancellation_failure(error)
    assert isinstance(failure, RuntimeError)
    assert "sandbox kill failed" in str(failure)


def test_e2b_handoff_cancellation_reconciles_ambiguous_create_by_metadata() -> None:
    async def run() -> None:
        AmbiguousCreateAsyncSandbox.active = {}
        AmbiguousCreateAsyncSandbox.started = asyncio.Event()
        AmbiguousCreateAsyncSandbox.allocate = True
        AmbiguousCreateAsyncSandbox.publish_after_cancel = True
        AmbiguousCreateAsyncSandbox.publish_delay_s = 0.05
        AmbiguousCreateAsyncSandbox.list_calls = []
        AmbiguousCreateAsyncSandbox.kill_calls = []
        AmbiguousCreateAsyncSandbox.late_tasks = set()
        task = asyncio.create_task(
            E2BRunner.create_hardened(
                cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                e2b_module=AmbiguousCreateE2BModule,
                api_key="secret-api-key",
            )
        )
        await AmbiguousCreateAsyncSandbox.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())

    assert AmbiguousCreateAsyncSandbox.active == {}
    assert AmbiguousCreateAsyncSandbox.kill_calls[0]["sandbox_id"] == "e2b_ambiguous"
    queries = [call["query"].metadata for call in AmbiguousCreateAsyncSandbox.list_calls]
    assert all(query is not None and len(query["cayu_guest_handoff_id"]) == 32 for query in queries)
    assert all(
        call["api_key"] == "secret-api-key" for call in AmbiguousCreateAsyncSandbox.list_calls
    )


def test_e2b_handoff_watches_full_cleanup_window_for_late_allocation() -> None:
    async def run() -> None:
        AmbiguousCreateAsyncSandbox.active = {}
        AmbiguousCreateAsyncSandbox.started = asyncio.Event()
        AmbiguousCreateAsyncSandbox.allocate = True
        AmbiguousCreateAsyncSandbox.publish_after_cancel = True
        AmbiguousCreateAsyncSandbox.publish_delay_s = 1.1
        AmbiguousCreateAsyncSandbox.list_calls = []
        AmbiguousCreateAsyncSandbox.kill_calls = []
        AmbiguousCreateAsyncSandbox.late_tasks = set()
        task = asyncio.create_task(
            E2BRunner.create_hardened(
                cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                e2b_module=AmbiguousCreateE2BModule,
            )
        )
        await AmbiguousCreateAsyncSandbox.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())

    assert AmbiguousCreateAsyncSandbox.active == {}
    assert AmbiguousCreateAsyncSandbox.kill_calls[0]["sandbox_id"] == "e2b_ambiguous"
    assert len(AmbiguousCreateAsyncSandbox.list_calls) >= 5


def test_e2b_handoff_reports_unresolved_ambiguous_create_cleanup() -> None:
    async def run() -> tuple[asyncio.Task[E2BRunner], asyncio.CancelledError]:
        AmbiguousCreateAsyncSandbox.active = {}
        AmbiguousCreateAsyncSandbox.started = asyncio.Event()
        AmbiguousCreateAsyncSandbox.allocate = False
        AmbiguousCreateAsyncSandbox.publish_after_cancel = False
        AmbiguousCreateAsyncSandbox.publish_delay_s = 0.05
        AmbiguousCreateAsyncSandbox.list_calls = []
        AmbiguousCreateAsyncSandbox.kill_calls = []
        AmbiguousCreateAsyncSandbox.late_tasks = set()
        task = asyncio.create_task(
            E2BRunner.create_hardened(
                cleanup_timeout_s=0.2,
                e2b_module=AmbiguousCreateE2BModule,
            )
        )
        await AmbiguousCreateAsyncSandbox.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        return task, exc_info.value

    task, error = asyncio.run(run())

    assert task.cancelled() is True
    assert task.cancelling() == 1
    assert isinstance(error.__cause__, TimeoutError)
    assert "reconciliation remained ambiguous" in str(error.__cause__)
    assert error.__notes__ == ["E2B guest handoff rollback incomplete: TimeoutError."]
    assert AmbiguousCreateAsyncSandbox.kill_calls == []


def test_e2b_handoff_kills_create_result_that_arrives_after_cleanup_window() -> None:
    async def run() -> BaseExceptionGroup:
        LateReturningCreateAsyncSandbox.sandbox = FakeSandbox("e2b_late_return")
        LateReturningCreateAsyncSandbox.started = asyncio.Event()
        with pytest.raises(BaseExceptionGroup) as exc_info:
            await E2BRunner.create_hardened(
                handoff_timeout_s=0.01,
                cleanup_timeout_s=0.02,
                e2b_module=LateReturningCreateE2BModule,
            )
        await asyncio.sleep(0.08)
        return exc_info.value

    error = asyncio.run(run())

    assert isinstance(error.exceptions[0], TimeoutError)
    assert isinstance(error.exceptions[1], TimeoutError)
    assert LateReturningCreateAsyncSandbox.sandbox.kill_calls == 1
    assert LateReturningCreateAsyncSandbox.sandbox.commands.calls == []


def test_e2b_handoff_timeout_reconciles_late_ambiguous_create() -> None:
    async def run() -> None:
        AmbiguousCreateAsyncSandbox.active = {}
        AmbiguousCreateAsyncSandbox.started = asyncio.Event()
        AmbiguousCreateAsyncSandbox.allocate = True
        AmbiguousCreateAsyncSandbox.publish_after_cancel = True
        AmbiguousCreateAsyncSandbox.publish_delay_s = 0.05
        AmbiguousCreateAsyncSandbox.list_calls = []
        AmbiguousCreateAsyncSandbox.kill_calls = []
        AmbiguousCreateAsyncSandbox.late_tasks = set()
        with pytest.raises(TimeoutError):
            await E2BRunner.create_hardened(
                handoff_timeout_s=0.01,
                cleanup_timeout_s=_UNREACHED_CLEANUP_SECONDS,
                e2b_module=AmbiguousCreateE2BModule,
            )

    asyncio.run(run())

    assert AmbiguousCreateAsyncSandbox.active == {}
    assert AmbiguousCreateAsyncSandbox.kill_calls[0]["sandbox_id"] == "e2b_ambiguous"


def test_e2b_runner_executes_process_with_shell_quoting_and_isolated_env(
    monkeypatch,
) -> None:
    monkeypatch.setenv("CAYU_HOST_SECRET_SHOULD_NOT_LEAK", "hidden")
    sandbox = FakeSandbox()
    sandbox.commands.next_handle = FakeHandle(
        result=FakeCommandResult(stdout="", stderr="", exit_code=3)
    )
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)

    result = asyncio.run(
        runner.exec(
            ExecCommand.process("python", "-c", "print('hello world')"),
            cwd="src",
            env={"VISIBLE": "1"},
            timeout_s=5,
            stdin="input",
            output_limit_bytes=3,
        )
    )

    assert result.exit_code == 3
    assert result.stdout == "abc"
    assert result.stderr == "uvw"
    assert result.stdout_truncated is True
    assert result.stderr_truncated is True
    assert result.stdout_bytes == 6
    assert result.stderr_bytes == 6
    assert sandbox.commands.calls == [
        {
            "cmd": "python -c 'print('\"'\"'hello world'\"'\"')'",
            "background": True,
            "envs": {"VISIBLE": "1"},
            "cwd": "/home/user/workspace/src",
            "on_stdout": sandbox.commands.calls[0]["on_stdout"],
            "on_stderr": sandbox.commands.calls[0]["on_stderr"],
            "stdin": True,
            "timeout": 5.0,
        }
    ]
    assert "CAYU_HOST_SECRET_SHOULD_NOT_LEAK" not in sandbox.commands.calls[0]["envs"]
    assert sandbox.commands.next_handle.stdin == ["input"]
    assert sandbox.commands.next_handle.stdin_closed is True


def test_e2b_runner_redacts_callback_chunks_before_bounding() -> None:
    secret = "e2b-callback-boundary-secret"
    sandbox = FakeSandbox()
    sandbox.commands.stdout_chunks = ["prefix:", secret[:9], secret[9:], ":suffix"]
    sandbox.commands.stderr_chunks = [secret[:4], secret[4:]]
    sandbox.commands.next_handle = FakeHandle(result=FakeCommandResult())
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)

    result = asyncio.run(
        runner.exec_redacted(
            ExecCommand.process("echo", "ignored"),
            redactor=SecretRedactor(secret),
            output_limit_bytes=128,
        )
    )

    assert result.stdout == f"prefix:{REDACTED_SECRET}:suffix"
    assert result.stderr == REDACTED_SECRET
    assert result.stdout_bytes == len(f"prefix:{secret}:suffix".encode())
    assert result.stderr_bytes == len(secret.encode())


def test_e2b_runner_pins_commands_to_configured_exec_user() -> None:
    sandbox = FakeSandbox()
    runner = E2BRunner(sandbox, exec_user="sandbox-user", e2b_module=FakeE2BModule)

    asyncio.run(runner.exec(ExecCommand.process("whoami")))

    assert sandbox.commands.calls[0]["user"] == "sandbox-user"


def test_e2b_runner_applies_trusted_env_overlay_after_command_env() -> None:
    sandbox = FakeSandbox()
    runner = E2BRunner(
        sandbox,
        env_overlay={
            "HTTPS_PROXY": "http://cayu-egress.example:8443",
            "STRIPE_SECRET_KEY": "sk_test_cayu_virtual",
        },
        e2b_module=FakeE2BModule,
    )

    asyncio.run(
        runner.exec(
            ExecCommand.process("env"),
            env={
                "HTTPS_PROXY": "http://attacker.example:8080",
                "STRIPE_SECRET_KEY": "attacker-value",
                "VISIBLE": "1",
            },
        )
    )

    assert sandbox.commands.calls[0]["envs"] == {
        "HTTPS_PROXY": "http://cayu-egress.example:8443",
        "STRIPE_SECRET_KEY": "sk_test_cayu_virtual",
        "VISIBLE": "1",
    }


def test_e2b_runner_exports_path_inside_provider_command() -> None:
    sandbox = FakeSandbox()
    runner = E2BRunner(
        sandbox,
        env_overlay={"PATH": "/app/.venv/bin:/usr/local/bin:/usr/bin:/bin"},
        e2b_module=FakeE2BModule,
    )

    asyncio.run(runner.exec(ExecCommand.process("python", "-m", "agent")))

    assert sandbox.commands.calls[0]["cmd"] == (
        "export PATH=/app/.venv/bin:/usr/local/bin:/usr/bin:/bin; python -m agent"
    )
    assert sandbox.commands.calls[0]["envs"]["PATH"] == (
        "/app/.venv/bin:/usr/local/bin:/usr/bin:/bin"
    )


def test_e2b_runner_returns_nonzero_exit_as_exec_result() -> None:
    sandbox = FakeSandbox()
    sandbox.commands.next_handle = FakeHandle(
        raise_exit=FakeCommandExit(stdout="full out", stderr="full err", exit_code=42)
    )
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)

    result = asyncio.run(runner.exec(ExecCommand.bash("exit 42"), output_limit_bytes=20))

    assert result.exit_code == 42
    assert result.stdout == "abcdef"
    assert result.stderr == "uvwxyz"


@pytest.mark.parametrize(
    "failure_message",
    [
        "workload-secret-canary-ABCDEFGHIJKLMNOP",
        "workload-secret-",
    ],
    ids=["complete-secret", "recoverable-prefix"],
)
def test_e2b_runner_detaches_opaque_sdk_failure_text(
    failure_message: str,
) -> None:
    sandbox = FakeSandbox()
    sandbox.commands.next_handle = FakeHandle(
        raise_exit=RuntimeError(failure_message)  # type: ignore[arg-type]
    )
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)

    with pytest.raises(RunnerExecutionError) as exc_info:
        asyncio.run(runner.exec(ExecCommand.process("pwd")))

    assert str(exc_info.value) == "Runner command execution failed."
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert exc_info.value.diagnostic == {
        "type": "cayu.runner_execution_error.v1",
        "errno": None,
        "errno_code": None,
        "execution_phase": "unknown",
        "adapter": "e2b",
        "status": "failed",
        "error_type": "RuntimeError",
        "timed_out": False,
        "cancelled": False,
        "stdout_bytes": 6,
        "stderr_bytes": 6,
    }
    assert failure_message not in repr(exc_info.value.diagnostic)


def test_e2b_runner_kills_command_on_timeout_by_default() -> None:
    sandbox = FakeSandbox()
    sandbox.commands.next_handle = BlockingHandle()
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)

    result = asyncio.run(
        runner.exec(
            ExecCommand.process("sleep", "30"),
            timeout_s=1,
            output_limit_bytes=10,
        )
    )

    assert result.timed_out is True
    assert result.exit_code == -9
    assert sandbox.commands.next_handle.killed is True
    assert sandbox.kill_calls == 0
    assert result.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "completed",
            "timeout_s": 5.0,
        }
    ]
    sandbox.commands.next_handle = FakeHandle()
    after = asyncio.run(runner.exec(ExecCommand.process("pwd")))
    assert after.exit_code == 0


def test_e2b_runner_shares_one_deadline_across_start_and_wait_phases() -> None:
    # A slow command start must consume the exec timeout budget, so the wait
    # phase gets only the *remaining* time rather than a fresh full timeout.
    # Otherwise total wall-clock could reach ~2x the requested timeout.
    sandbox = FakeSandbox()
    sandbox.commands.next_handle = BlockingHandle()
    sandbox.commands.background_delay_s = 0.9
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)

    async def run() -> tuple[ExecResult, float]:
        loop = asyncio.get_running_loop()
        started = loop.time()
        result = await runner.exec(
            ExecCommand.process("sleep", "30"),
            timeout_s=1,
            output_limit_bytes=10,
        )
        return result, loop.time() - started

    result, elapsed = asyncio.run(run())

    assert result.timed_out is True
    assert result.exit_code == -9
    # Bug behaviour would be ~0.9 (start) + 1.0 (fresh wait) ~= 1.9s.
    assert elapsed < 1.4, f"exec ran {elapsed:.3f}s, expected a single ~1s deadline"


def test_e2b_runner_can_kill_sandbox_on_timeout_explicitly() -> None:
    sandbox = FakeSandbox()
    handle = BlockingHandle()
    sandbox.commands.next_handle = handle
    runner = E2BRunner(sandbox, timeout_cleanup="sandbox", e2b_module=FakeE2BModule)

    result = asyncio.run(
        runner.exec(
            ExecCommand.process("sleep", "30"),
            timeout_s=1,
            output_limit_bytes=10,
        )
    )

    assert result.timed_out is True
    assert result.exit_code == -9
    assert handle.killed is False
    assert sandbox.kill_calls == 1
    assert result.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_sandbox",
            "status": "completed",
            "timeout_s": 5.0,
        }
    ]
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(runner.exec(ExecCommand.process("pwd")))


def test_e2b_runner_reports_timeout_cleanup_failure() -> None:
    sandbox = FakeSandbox()
    handle = BlockingHandle()
    handle.fail_kill = True
    sandbox.commands.next_handle = handle
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)

    result = asyncio.run(
        runner.exec(
            ExecCommand.process("sleep", "30"),
            timeout_s=1,
            output_limit_bytes=10,
        )
    )

    assert result.timed_out is True
    assert result.exit_code == -9
    assert result.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "failed",
            "timeout_s": 5.0,
            "error_type": "RuntimeError",
        }
    ]
    sandbox.commands.next_handle = FakeHandle()
    with pytest.raises(RuntimeError, match="mutation quiescence"):
        asyncio.run(runner.exec(ExecCommand.process("pwd")))
    assert asyncio.run(runner.await_pending_command_settlement()) is False
    with pytest.raises(RuntimeError, match="permanently poisoned"):
        runner.reopen_exec()


def test_e2b_runner_kills_command_on_cancellation_by_default() -> None:
    async def run() -> tuple[FakeSandbox, FakeHandle, int]:
        sandbox = FakeSandbox()
        handle = BlockingHandle()
        sandbox.commands.next_handle = handle
        runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await handle.wait_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        sandbox.commands.next_handle = FakeHandle()
        after = await runner.exec(ExecCommand.process("pwd"))
        return sandbox, handle, exc_info.value, after.exit_code

    sandbox, handle, exc, after = asyncio.run(run())

    assert handle.killed is True
    assert sandbox.kill_calls == 0
    assert after == 0
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "completed",
            "timeout_s": 5.0,
        }
    ]


def test_invocation_handle_detaches_e2b_secret_bearing_cancellation_traceback() -> None:
    secret = "e2b-cancellation-secret-canary-ABCDEFGHIJKLMNOP"

    async def run() -> tuple[asyncio.CancelledError, int, bool, ExecResult]:
        sandbox = FakeSandbox()
        remote_handle = BlockingHandle()
        sandbox.commands.next_handle = remote_handle
        runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)
        invocation_handle = InvocationRunnerHandle(
            runner,
            redactor_snapshot_provider=lambda: InvocationRedactorSnapshot(
                revision=0,
                redactor=SecretRedactor(secret),
            ),
        )
        task = asyncio.create_task(
            invocation_handle.exec(
                ExecCommand.process("sleep", "30"),
                env={"WORKLOAD_TOKEN": secret},
                stdin=secret,
            )
        )
        await remote_handle.wait_started.wait()
        task.cancel("caller cancelled")
        cancelling = task.cancelling()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        sandbox.commands.next_handle = FakeHandle(result=FakeCommandResult())
        retry = await invocation_handle.exec(ExecCommand.process("echo", "retry"))
        return exc_info.value, cancelling, task.cancelled(), retry

    cancellation, cancelling, cancelled, retry = asyncio.run(run())

    assert cancelling == 1
    assert cancelled is True
    assert type(cancellation) is asyncio.CancelledError
    assert cancellation.args == ("caller cancelled",)
    assert cancellation.__cause__ is None
    assert cancellation.__context__ is None
    assert retry.exit_code == 0
    traceback = cancellation.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        if is_cayu_source_filename(frame.f_code.co_filename):
            for name, value in frame.f_locals.items():
                assert secret not in repr(value), (
                    frame.f_code.co_filename,
                    frame.f_code.co_name,
                    name,
                )
        traceback = traceback.tb_next


def test_e2b_redaction_discards_uncertain_suffix_and_fences_retry_after_cleanup_failure() -> None:
    secret = "e2b-cancel-boundary-secret"
    secret_prefix = secret[:13]

    async def run() -> tuple[asyncio.Task[ExecResult], BaseException, RuntimeError]:
        sandbox = FakeSandbox()
        interrupted_handle = BlockingHandle()
        interrupted_handle.fail_kill = True
        sandbox.commands.next_handle = interrupted_handle
        sandbox.commands.stdout_chunks = ["safe-prefix:", secret_prefix]
        sandbox.commands.stderr_chunks = [secret[:7]]
        runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)
        redactor = SecretRedactor(secret)

        task = asyncio.create_task(
            runner.exec_redacted(
                ExecCommand.process("sleep", "30"),
                redactor=redactor,
                output_limit_bytes=128,
            )
        )
        await interrupted_handle.wait_started.wait()
        task.cancel("caller cancelled")
        assert task.cancelling() == 1
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert task.cancelled()

        sandbox.commands.stdout_chunks = [secret[:9], secret[9:]]
        sandbox.commands.stderr_chunks = []
        sandbox.commands.next_handle = FakeHandle(result=FakeCommandResult())
        with pytest.raises(RuntimeError, match="mutation quiescence") as retry_info:
            await runner.exec_redacted(
                ExecCommand.process("echo", "retry"),
                redactor=redactor,
                output_limit_bytes=128,
            )
        return task, exc_info.value, retry_info.value

    task, cancellation, retry_error = asyncio.run(run())

    assert task.cancelled()
    assert secret not in repr(cancellation)
    assert secret_prefix not in repr(cancellation)
    assert cancellation.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "failed",
            "timeout_s": 5.0,
            "error_type": "RuntimeError",
        }
    ]
    assert secret not in repr(retry_error)
    assert secret_prefix not in repr(retry_error)


def test_e2b_redaction_discards_uncertain_suffix_on_timeout() -> None:
    secret = "e2b-timeout-boundary-secret"
    secret_prefix = secret[:12]
    sandbox = FakeSandbox()
    sandbox.commands.next_handle = BlockingHandle()
    sandbox.commands.stdout_chunks = ["safe-prefix:", secret_prefix]
    sandbox.commands.stderr_chunks = [secret[:5]]
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)

    result = asyncio.run(
        runner.exec_redacted(
            ExecCommand.process("sleep", "30"),
            redactor=SecretRedactor(secret),
            timeout_s=1,
            output_limit_bytes=128,
        )
    )

    assert result.stdout == "safe-prefix:"
    assert result.stderr == ""
    assert result.stdout_bytes == len(f"safe-prefix:{secret_prefix}".encode())
    assert result.stderr_bytes == len(secret[:5].encode())
    assert result.stdout_truncated is True
    assert result.stderr_truncated is True
    assert result.timed_out is True


def test_e2b_runner_can_kill_sandbox_on_cancellation_explicitly() -> None:
    async def run() -> tuple[FakeSandbox, FakeHandle]:
        sandbox = FakeSandbox()
        handle = BlockingHandle()
        sandbox.commands.next_handle = handle
        runner = E2BRunner(
            sandbox,
            cancellation_cleanup="sandbox",
            e2b_module=FakeE2BModule,
        )
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await handle.wait_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        with pytest.raises(RuntimeError, match="closed"):
            await runner.exec(ExecCommand.process("pwd"))
        return sandbox, handle, exc_info.value

    sandbox, handle, exc = asyncio.run(run())

    assert handle.killed is False
    assert sandbox.kill_calls == 1
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_sandbox",
            "status": "completed",
            "timeout_s": 5.0,
        }
    ]


def test_e2b_runner_can_skip_cancellation_cleanup_explicitly() -> None:
    async def run() -> tuple[FakeSandbox, FakeHandle, int]:
        sandbox = FakeSandbox()
        handle = BlockingHandle()
        sandbox.commands.next_handle = handle
        runner = E2BRunner(
            sandbox,
            cancellation_cleanup="none",
            e2b_module=FakeE2BModule,
        )
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await handle.wait_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        sandbox.commands.next_handle = FakeHandle()
        after = await runner.exec(ExecCommand.process("pwd"))
        return sandbox, handle, exc_info.value, after.exit_code

    sandbox, handle, exc, after = asyncio.run(run())

    assert handle.killed is False
    assert sandbox.kill_calls == 0
    assert after == 0
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "none",
            "status": "skipped",
            "timeout_s": 5.0,
        }
    ]


def test_e2b_runner_waits_for_start_handle_on_cancellation() -> None:
    async def run() -> tuple[FakeSandbox, FakeHandle, int]:
        sandbox = FakeSandbox()
        handle = BlockingHandle()
        sandbox.commands.next_handle = handle
        sandbox.commands.background_delay_s = 0.01
        runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        sandbox.commands.next_handle = FakeHandle()
        after = await runner.exec(ExecCommand.process("pwd"))
        return sandbox, handle, exc_info.value, after.exit_code

    sandbox, handle, exc, after = asyncio.run(run())

    assert handle.killed is True
    assert sandbox.kill_calls == 0
    assert after == 0
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "completed",
            "timeout_s": 5.0,
        }
    ]


def test_e2b_runner_permanently_fences_handleless_cancelled_start() -> None:
    async def run() -> tuple[FakeSandbox, BaseException, bool]:
        sandbox = FakeSandbox()
        sandbox.commands.cancel_next_background = True
        runner = E2BRunner(sandbox, close_action="kill", e2b_module=FakeE2BModule)

        with pytest.raises(asyncio.CancelledError) as exc_info:
            await runner.exec(ExecCommand.process("sleep", "30"))
        with pytest.raises(RuntimeError, match="remote command mutation quiescence"):
            await runner.exec(ExecCommand.process("pwd"))
        settlement = await runner.await_pending_command_settlement()
        with pytest.raises(RuntimeError, match="permanently poisoned"):
            runner.reopen_exec()
        await runner.close()
        return sandbox, exc_info.value, settlement

    sandbox, exc, settlement = asyncio.run(run())

    assert sandbox.kill_calls == 1
    assert settlement is False
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "unsupported",
            "timeout_s": 5.0,
            "error": "command handle is not available",
        }
    ]


def test_e2b_runner_fences_cancelled_start_without_remote_abort_evidence() -> None:
    async def run() -> tuple[FakeSandbox, BaseException, bool]:
        sandbox = FakeSandbox()
        sandbox.commands.background_delay_s = 1
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.01,
            e2b_module=FakeE2BModule,
        )
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.wait_for(task, timeout=1)
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="remote command mutation quiescence"):
            await runner.exec(ExecCommand.process("pwd"))
        settlement = await runner.await_pending_command_settlement()
        with pytest.raises(RuntimeError, match="permanently poisoned"):
            runner.reopen_exec()
        return sandbox, exc_info.value, settlement

    sandbox, exc, settlement = asyncio.run(run())

    assert sandbox.commands.start_cancelled is True
    assert sandbox.kill_calls == 0
    assert settlement is False
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "unsupported",
            "timeout_s": 0.01,
            "error": "command handle is not available",
        }
    ]


@pytest.mark.parametrize("interruption", ["cancel", "timeout"])
def test_e2b_late_start_failure_is_consumed_without_asyncio_diagnostic(
    interruption, monkeypatch, capsys, caplog
):
    secret = "late-start-diagnostic-secret-canary"

    async def run():
        started = asyncio.Event()
        cleaning = asyncio.Event()
        release = asyncio.Event()
        diagnostics = []
        loop = asyncio.get_running_loop()
        original_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, context: diagnostics.append(context))
        sandbox = FakeSandbox()

        async def fail_after_dispatch(*args, **kwargs):
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            raise RuntimeError(secret)

        monkeypatch.setattr(sandbox.commands, "run", fail_after_dispatch)
        runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)
        original_cleanup = runner._cleanup_interrupted_command

        async def observe_cleanup(*args, **kwargs):
            cleaning.set()
            return await original_cleanup(*args, **kwargs)

        monkeypatch.setattr(runner, "_cleanup_interrupted_command", observe_cleanup)
        task = asyncio.create_task(runner.exec(ExecCommand.process("mutate"), timeout_s=1))
        try:
            await asyncio.wait_for(started.wait(), 10)
            if interruption == "cancel":
                task.cancel("caller")
            await asyncio.wait_for(cleaning.wait(), 2)
            # Allow the cancelled observer's callbacks to run before the late
            # SDK failure. On Python 3.14 raw shield installs a logger here.
            await asyncio.sleep(0)
            release.set()
            if interruption == "cancel":
                with pytest.raises(asyncio.CancelledError) as captured:
                    await task
                assert captured.value.args == ("caller",)
                assert task.cancelled() and task.cancelling() == 1
                assert secret not in repr(captured.value)
            else:
                result = await task
                assert result.timed_out and not task.cancelled()
                assert task.cancelling() == 0
                assert secret not in repr(result)
            await asyncio.sleep(0)
            assert runner.lifecycle_state == "poisoned"
            with pytest.raises(RuntimeError):
                await runner.exec(ExecCommand.process("forbidden"))
            assert diagnostics == []
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            loop.set_exception_handler(original_handler)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        asyncio.run(run())
    output = capsys.readouterr()
    assert secret not in output.out + output.err + caplog.text + repr(caught)


@pytest.mark.parametrize("start_outcome", ["cancelled", "failed"])
def test_e2b_runner_does_not_settle_lost_start_acknowledgement(
    start_outcome: str,
) -> None:
    async def run() -> tuple[bool, bool, bool]:
        remote_effect_allowed = asyncio.Event()
        remote_effect_completed = asyncio.Event()

        class LostAcknowledgementCommands(FakeCommands):
            def __init__(self) -> None:
                super().__init__()
                self.remote_effect_task: asyncio.Task[None] | None = None

            async def run(self, cmd: str, **kwargs: Any) -> Any:
                if not kwargs.get("background"):
                    return await super().run(cmd, **kwargs)
                self.calls.append({"cmd": cmd, **kwargs})
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.start_cancelled = True

                    async def apply_remote_effect() -> None:
                        await remote_effect_allowed.wait()
                        remote_effect_completed.set()

                    self.remote_effect_task = asyncio.create_task(apply_remote_effect())
                    # Outlive both bounded handle waits so cleanup owns the
                    # eventual handle-less outcome rather than the caller.
                    await asyncio.sleep(0.02)
                    if start_outcome == "failed":
                        raise RuntimeError("E2B start acknowledgement was lost") from None
                    raise

        sandbox = FakeSandbox()
        commands = LostAcknowledgementCommands()
        sandbox.commands = commands
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.01,
            e2b_module=FakeE2BModule,
        )
        command_task = asyncio.create_task(runner.exec(ExecCommand.process("mutate-workspace")))
        await asyncio.sleep(0)
        command_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await command_task
        assert command_task.cancelled()
        assert command_task.cancelling() == 1

        settled = await runner.await_pending_command_settlement()
        effect_before_release = remote_effect_completed.is_set()
        with pytest.raises(RuntimeError, match="positive remote abort evidence"):
            await runner.exec(ExecCommand.process("new-owner-work"))

        remote_effect_allowed.set()
        assert commands.remote_effect_task is not None
        await commands.remote_effect_task
        return settled, effect_before_release, remote_effect_completed.is_set()

    settled, effect_before_release, effect_after_release = asyncio.run(run())

    assert settled is False
    assert effect_before_release is False
    assert effect_after_release is True


def test_e2b_runner_keeps_uncertainty_latched_across_concurrent_cleanups() -> None:
    async def run() -> tuple[bool, bool, bool, bool]:
        successful_handle = FakeHandle()
        failed_start_allowed = asyncio.Event()
        successful_start_allowed = asyncio.Event()

        class ConcurrentLostAcknowledgementCommands(FakeCommands):
            def __init__(self) -> None:
                super().__init__()
                self.background_calls = 0

            async def run(self, cmd: str, **kwargs: Any) -> Any:
                if not kwargs.get("background"):
                    return await super().run(cmd, **kwargs)
                self.calls.append({"cmd": cmd, **kwargs})
                self.background_calls += 1
                call = self.background_calls
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    if call == 1:
                        await failed_start_allowed.wait()
                        raise RuntimeError("first E2B start acknowledgement was lost") from None
                    await successful_start_allowed.wait()
                    return successful_handle

        sandbox = FakeSandbox()
        sandbox.commands = ConcurrentLostAcknowledgementCommands()
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.01,
            e2b_module=FakeE2BModule,
        )
        runner._late_start_cleanup_timeout_s = 1.0
        commands = (
            asyncio.create_task(runner.exec(ExecCommand.process("first-mutation"))),
            asyncio.create_task(runner.exec(ExecCommand.process("second-mutation"))),
        )
        await asyncio.sleep(0)
        for command in commands:
            command.cancel()
        for command in commands:
            with pytest.raises(asyncio.CancelledError):
                await command

        failed_start_allowed.set()

        async def wait_for_uncertainty() -> None:
            while not runner._command_settlement_uncertain:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_for_uncertainty(), timeout=1.0)
        successful_start_allowed.set()
        settled = await runner.await_pending_command_settlement()
        exec_closed_before_verification = runner._exec_closed
        sandbox.commands = FakeCommands()
        with pytest.raises(RuntimeError, match="positive remote abort evidence"):
            await runner.exec(ExecCommand.process("new-owner-work"))
        with pytest.raises(RuntimeError, match="permanently poisoned"):
            runner.reopen_exec()
        return (
            settled,
            exec_closed_before_verification,
            successful_handle.killed,
            runner.lifecycle_state == "poisoned",
        )

    settled, exec_closed, successful_cleanup, poisoned = asyncio.run(run())

    assert settled is False
    assert exec_closed is True
    assert successful_cleanup is True
    assert poisoned is True


def test_e2b_runner_bounds_delayed_start_task_drain_when_sdk_ignores_cancellation() -> None:
    async def run() -> tuple[FakeSandbox, BaseException, bool, int, bool, bool]:
        sandbox = FakeSandbox()
        sandbox.commands.background_delay_s = 1
        sandbox.commands.hang_after_start_cancel = True
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.01,
            e2b_module=FakeE2BModule,
        )
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.wait_for(task, timeout=1)
        await asyncio.sleep(0.05)
        with pytest.raises(RuntimeError, match="command state is unknown"):
            await runner.exec(ExecCommand.process("pwd"))
        exec_closed = runner._exec_closed
        settlement = await runner.await_pending_command_settlement()
        with pytest.raises(RuntimeError, match="permanently poisoned"):
            runner.reopen_exec()
        reopened_settlement = await runner.await_pending_command_settlement()
        return (
            sandbox,
            exc_info.value,
            exec_closed,
            len(runner._late_start_cleanup_tasks),
            settlement,
            reopened_settlement,
        )

    (
        sandbox,
        exc,
        exec_closed,
        late_cleanup_tasks,
        settlement,
        reopened_settlement,
    ) = asyncio.run(run())

    assert sandbox.commands.start_cancelled is True
    assert sandbox.kill_calls == 0
    assert exec_closed is True
    assert late_cleanup_tasks == 0
    assert settlement is False
    assert reopened_settlement is False
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "deferred",
            "timeout_s": 0.01,
            "late_start_cleanup_timeout_s": 0.04,
            "reason": "command handle is not available yet; cleanup will continue in background",
        }
    ]


def test_e2b_runner_kills_late_handle_after_start_cancellation_timeout() -> None:
    async def run() -> tuple[FakeSandbox, FakeHandle, bool, int]:
        sandbox = FakeSandbox()
        late_handle = FakeHandle()
        sandbox.commands.next_handle = late_handle
        sandbox.commands.background_delay_s = 1
        sandbox.commands.return_after_start_cancel_delay_s = 0.02
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.01,
            e2b_module=FakeE2BModule,
        )
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.wait_for(task, timeout=1)

        with pytest.raises(RuntimeError, match="cleanup is pending"):
            await runner.exec(ExecCommand.process("pwd"))

        settlement = asyncio.create_task(runner.await_pending_command_settlement())
        await asyncio.sleep(0)
        assert not settlement.done()
        assert await settlement is True

        sandbox.commands.next_handle = FakeHandle()
        after = await runner.exec(ExecCommand.process("pwd"))
        return sandbox, late_handle, exc_info.value, runner._exec_closed, after.exit_code

    sandbox, late_handle, exc, exec_closed, after = asyncio.run(run())

    assert sandbox.commands.start_cancelled is True
    assert late_handle.killed is True
    assert sandbox.kill_calls == 0
    assert exec_closed is False
    assert after == 0
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "deferred",
            "timeout_s": 0.01,
            "late_start_cleanup_timeout_s": 0.04,
            "reason": "command handle is not available yet; cleanup will continue in background",
        }
    ]


def test_e2b_runner_late_start_sandbox_cleanup_keeps_runner_closed() -> None:
    async def run() -> tuple[FakeSandbox, FakeHandle, bool, bool]:
        sandbox = FakeSandbox()
        late_handle = FakeHandle()
        sandbox.commands.next_handle = late_handle
        sandbox.commands.background_delay_s = 1
        sandbox.commands.return_after_start_cancel_delay_s = 0.2
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.1,
            cancellation_cleanup="sandbox",
            e2b_module=FakeE2BModule,
        )
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.wait_for(task, timeout=2)

        for _ in range(20):
            if sandbox.kill_calls:
                break
            await asyncio.sleep(0.1)

        with pytest.raises(RuntimeError, match="closed"):
            await runner.exec(ExecCommand.process("pwd"))

        return sandbox, late_handle, exc_info.value, runner._closed, runner._exec_closed

    sandbox, late_handle, exc, closed, exec_closed = asyncio.run(run())

    assert late_handle.killed is False
    assert sandbox.kill_calls == 1
    assert closed is True
    assert exec_closed is True
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_sandbox",
            "status": "completed",
            "timeout_s": 0.1,
        }
    ]


def test_e2b_runner_failed_deferred_cleanup_permanently_poisoned() -> None:
    async def run() -> None:
        sandbox = FakeSandbox()
        handle = FakeHandle()
        handle.fail_kill = True
        sandbox.commands.next_handle = handle
        sandbox.commands.background_delay_s = 1
        sandbox.commands.return_after_start_cancel_delay_s = 0.02
        runner = E2BRunner(sandbox, cancel_timeout_s=0.01, e2b_module=FakeE2BModule)
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        assert await runner.await_pending_command_settlement() is False
        assert runner.lifecycle_state == "poisoned"
        with pytest.raises(RuntimeError, match="permanently poisoned"):
            runner.reopen_exec()
        with pytest.raises(RuntimeError):
            await runner.exec(ExecCommand.process("true"))

    asyncio.run(run())


@pytest.mark.anyio
@pytest.mark.parametrize("unknown_result", [None, 0, 1, "false"])
async def test_close_requires_positive_sandbox_kill_acknowledgement(monkeypatch, unknown_result):
    sandbox = FakeSandbox()
    runner = E2BRunner(sandbox, close_action="kill", e2b_module=FakeE2BModule)

    async def not_killed():
        return unknown_result

    monkeypatch.setattr(sandbox, "kill", not_killed)
    with pytest.raises(RuntimeError, match="not confirmed"):
        await runner.close()
    assert runner.lifecycle_state == "poisoned"
    assert not runner.is_closed
    with pytest.raises(RuntimeError, match="permanently poisoned"):
        runner.reopen_exec()


@pytest.mark.anyio
@pytest.mark.parametrize("lost_ack", [False, True])
async def test_close_accepts_provider_confirmed_absence_after_lost_ack(monkeypatch, lost_ack):
    sandbox = FakeSandbox()
    runner = E2BRunner(sandbox, close_action="kill", e2b_module=FakeE2BModule)
    calls = []

    async def kill():
        calls.append("kill")
        if lost_ack and len(calls) == 1:
            raise ConnectionError("deletion acknowledgement lost")
        return False

    monkeypatch.setattr(sandbox, "kill", kill)
    if lost_ack:
        with pytest.raises(ConnectionError, match="acknowledgement lost"):
            await runner.close()
        assert runner.lifecycle_state == "poisoned"
    await runner.close()
    assert runner.is_closed and runner.lifecycle_state == "closed"
    await runner.close()
    assert calls == ["kill"] * (2 if lost_ack else 1)


@pytest.mark.anyio
async def test_deferred_cleanup_is_bounded_when_provider_ignores_kill_cancellation():
    entered = asyncio.Event()
    release = asyncio.Event()
    completed = asyncio.Event()

    class OpaqueHandle(FakeHandle):
        async def kill(self):
            entered.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            completed.set()
            return True

    sandbox = FakeSandbox()
    sandbox.commands.next_handle = OpaqueHandle()
    sandbox.commands.background_delay_s = 1
    sandbox.commands.return_after_start_cancel_delay_s = 0.05
    runner = E2BRunner(sandbox, cancel_timeout_s=0.01, e2b_module=FakeE2BModule)
    runner._late_start_cleanup_timeout_s = 1
    task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
    try:
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        await asyncio.wait_for(entered.wait(), 10)
        assert not await asyncio.wait_for(runner.await_pending_command_settlement(), 1)
        assert not completed.is_set()
        assert runner.lifecycle_state == "poisoned"
        release.set()
        await asyncio.wait_for(completed.wait(), 1)
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="permanently poisoned"):
            runner.reopen_exec()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize("opaque_wait", [False, True])
async def test_unacknowledged_start_none_permanently_rejects_reuse(opaque_wait):
    sandbox = FakeSandbox()
    accepted = asyncio.Event()
    release_remote = asyncio.Event()
    release_waiter = asyncio.Event()
    effects = []

    async def remote():
        await release_remote.wait()
        effects.append("old command")

    remote_task = asyncio.create_task(remote())
    original = sandbox.commands.run

    async def run(cmd, **kwargs):
        if not kwargs.get("background"):
            return await original(cmd, **kwargs)
        accepted.set()
        try:
            await release_waiter.wait()
        except asyncio.CancelledError:
            if not opaque_wait:
                raise
            await release_waiter.wait()
        return FakeHandle()

    sandbox.commands.run = run
    runner = E2BRunner(
        sandbox, cancellation_cleanup="none", cancel_timeout_s=0.01, e2b_module=FakeE2BModule
    )
    task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
    try:
        await asyncio.wait_for(accepted.wait(), 1)
        task.cancel("owner")
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled() and task.cancelling() == 1
        assert runner.lifecycle_state == "poisoned"
        with pytest.raises(RuntimeError):
            await runner.exec(ExecCommand.process("true"))
        with pytest.raises(RuntimeError, match="poisoned"):
            runner.reopen_exec()
        release_remote.set()
        await remote_task
        assert effects == ["old command"]
        with pytest.raises(RuntimeError, match="poisoned"):
            runner.reopen_exec()
    finally:
        release_remote.set()
        release_waiter.set()
        await asyncio.gather(task, remote_task, return_exceptions=True)
        await asyncio.sleep(0)


def test_e2b_runner_late_start_skip_cleanup_keeps_exec_closed() -> None:
    async def run() -> tuple[FakeSandbox, FakeHandle, bool]:
        sandbox = FakeSandbox()
        late_handle = FakeHandle()
        sandbox.commands.next_handle = late_handle
        sandbox.commands.background_delay_s = 1
        sandbox.commands.return_after_start_cancel_delay_s = 0.02
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.01,
            cancellation_cleanup="none",
            e2b_module=FakeE2BModule,
        )
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.wait_for(task, timeout=1)

        await asyncio.sleep(0.05)
        with pytest.raises(RuntimeError, match="command state is unknown"):
            await runner.exec(ExecCommand.process("pwd"))

        return sandbox, late_handle, exc_info.value, runner._exec_closed

    sandbox, late_handle, exc, exec_closed = asyncio.run(run())

    assert late_handle.killed is False
    assert sandbox.kill_calls == 0
    assert exec_closed is True
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "none",
            "status": "skipped",
            "timeout_s": 0.01,
        }
    ]


def test_e2b_runner_permanently_fences_timeout_before_handle() -> None:
    sandbox = FakeSandbox()
    sandbox.commands.timeout_next_background = True
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)

    result = asyncio.run(runner.exec(ExecCommand.process("sleep", "30")))

    assert result.timed_out is True
    assert result.exit_code == -9
    assert sandbox.kill_calls == 0
    assert result.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "unsupported",
            "timeout_s": 5.0,
            "error": "command handle is not available",
        }
    ]
    sandbox.commands.next_handle = FakeHandle()
    with pytest.raises(RuntimeError, match="mutation quiescence"):
        asyncio.run(runner.exec(ExecCommand.process("pwd")))
    assert asyncio.run(runner.await_pending_command_settlement()) is False
    with pytest.raises(RuntimeError, match="permanently poisoned"):
        runner.reopen_exec()


def test_e2b_egress_cutover_fence_fails_closed_without_process_control_tools() -> None:
    sandbox = FakeSandbox()

    async def emulate_template_without_process_tools(cmd: str, **kwargs: Any) -> FakeCommandResult:
        sandbox.commands.calls.append({"cmd": cmd, **kwargs})
        tools_are_preflighted = "command -v pkill" in cmd and "command -v pgrep" in cmd
        return FakeCommandResult(exit_code=127 if tools_are_preflighted else 0)

    sandbox.commands.run = emulate_template_without_process_tools  # type: ignore[method-assign]
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)
    runner._hardened_guest_user = "cayu"

    with pytest.raises(RuntimeError, match="could not be fenced"):
        asyncio.run(runner.fence_guest_processes_for_egress_cutover())

    assert len(sandbox.commands.calls) == 1
    assert "command -v pkill" in sandbox.commands.calls[0]["cmd"]
    assert "command -v pgrep" in sandbox.commands.calls[0]["cmd"]


def test_e2b_runner_times_out_delayed_start_without_hanging() -> None:
    async def run() -> tuple[FakeSandbox, ExecResult, bool]:
        sandbox = FakeSandbox()
        sandbox.commands.background_delay_s = 30
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.01,
            e2b_module=FakeE2BModule,
        )

        result = await asyncio.wait_for(
            runner.exec(ExecCommand.process("sleep", "30"), timeout_s=1),
            timeout=2,
        )
        sandbox.commands.background_delay_s = 0
        sandbox.commands.next_handle = FakeHandle()
        with pytest.raises(RuntimeError, match="mutation quiescence"):
            await runner.exec(ExecCommand.process("pwd"))
        settlement = await runner.await_pending_command_settlement()
        with pytest.raises(RuntimeError, match="permanently poisoned"):
            runner.reopen_exec()
        return sandbox, result, settlement

    sandbox, result, settlement = asyncio.run(run())

    assert sandbox.commands.start_cancelled is True
    assert result.timed_out is True
    assert result.exit_code == -9
    assert sandbox.kill_calls == 0
    assert settlement is False
    assert result.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "unsupported",
            "timeout_s": 0.01,
            "error": "command handle is not available",
        }
    ]


def test_e2b_runner_closes_exec_when_delayed_start_timeout_cannot_be_resolved() -> None:
    async def run() -> tuple[FakeSandbox, ExecResult, bool, int]:
        sandbox = FakeSandbox()
        sandbox.commands.background_delay_s = 30
        sandbox.commands.hang_after_start_cancel = True
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.01,
            e2b_module=FakeE2BModule,
        )

        result = await asyncio.wait_for(
            runner.exec(ExecCommand.process("sleep", "30"), timeout_s=1),
            timeout=2,
        )
        await asyncio.sleep(0.05)
        with pytest.raises(RuntimeError, match="command state is unknown"):
            await runner.exec(ExecCommand.process("pwd"))
        return sandbox, result, runner._exec_closed, len(runner._late_start_cleanup_tasks)

    sandbox, result, exec_closed, late_cleanup_tasks = asyncio.run(run())

    assert sandbox.commands.start_cancelled is True
    assert result.timed_out is True
    assert result.exit_code == -9
    assert sandbox.kill_calls == 0
    assert exec_closed is True
    assert late_cleanup_tasks == 0
    assert result.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "deferred",
            "timeout_s": 0.01,
            "late_start_cleanup_timeout_s": 0.04,
            "reason": "command handle is not available yet; cleanup will continue in background",
        }
    ]


def test_e2b_runner_bounds_hanging_command_kill_on_cancellation() -> None:
    async def run() -> tuple[FakeHandle, BaseException, bool]:
        sandbox = FakeSandbox()
        handle = BlockingHandle()
        sandbox.commands.next_handle = handle
        handle.hang_kill = True
        runner = E2BRunner(
            sandbox,
            cancel_timeout_s=0.01,
            e2b_module=FakeE2BModule,
        )
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await handle.wait_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.wait_for(task, timeout=1)
        sandbox.commands.next_handle = FakeHandle()
        with pytest.raises(RuntimeError, match="mutation quiescence"):
            await runner.exec(ExecCommand.process("pwd"))
        settlement = await runner.await_pending_command_settlement()
        with pytest.raises(RuntimeError, match="permanently poisoned"):
            runner.reopen_exec()
        return handle, exc_info.value, settlement

    handle, exc, settlement = asyncio.run(run())

    assert handle.killed is False
    assert settlement is False
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "timeout",
            "timeout_s": 0.01,
        }
    ]


def test_e2b_runner_permanently_fences_failed_command_kill() -> None:
    async def run() -> tuple[FakeHandle, BaseException, bool]:
        sandbox = FakeSandbox()
        handle = BlockingHandle()
        handle.fail_kill = True
        sandbox.commands.next_handle = handle
        runner = E2BRunner(
            sandbox,
            e2b_module=FakeE2BModule,
        )
        task = asyncio.create_task(runner.exec(ExecCommand.process("sleep", "30")))
        await handle.wait_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        sandbox.commands.next_handle = FakeHandle()
        with pytest.raises(RuntimeError, match="mutation quiescence"):
            await runner.exec(ExecCommand.process("pwd"))
        settlement = await runner.await_pending_command_settlement()
        with pytest.raises(RuntimeError, match="permanently poisoned"):
            runner.reopen_exec()
        return handle, exc_info.value, settlement

    handle, exc, settlement = asyncio.run(run())

    assert handle.killed is False
    assert settlement is False
    assert exc.artifacts == [
        {
            "type": "cayu.runner_cleanup.v1",
            "adapter": "e2b",
            "action": "kill_command",
            "status": "failed",
            "timeout_s": 5.0,
            "error_type": "RuntimeError",
        }
    ]


def test_e2b_runner_cleans_up_created_sandbox_when_setup_fails() -> None:
    async def run() -> FakeSandbox:
        reset_fake_e2b()
        sandbox = FakeSandbox()
        sandbox.commands.fail_next_setup = True
        FakeAsyncSandbox.next_sandbox = sandbox
        with pytest.raises(RuntimeError, match="setup failed"):
            await E2BRunner.create(e2b_module=FakeE2BModule)
        return sandbox

    sandbox = asyncio.run(run())

    assert sandbox.kill_calls == 1


def test_e2b_runner_validates_boundary_inputs() -> None:
    sandbox = FakeSandbox()
    runner = E2BRunner(sandbox, e2b_module=FakeE2BModule)
    bad_cleanup: Any = "delete_process"

    assert runner.resolve_cwd("/home/user/workspace") == "/home/user/workspace"
    with pytest.raises(ValueError, match="outside the runner root"):
        asyncio.run(runner.exec(ExecCommand.process("pwd"), cwd="/etc"))

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(runner.exec(ExecCommand.process("pwd"), cwd="../"))

    with pytest.raises(ValueError, match="sandbox_timeout_s"):
        asyncio.run(E2BRunner.create(sandbox_timeout_s=0, e2b_module=FakeE2BModule))

    with pytest.raises(ValueError, match="cancel_timeout_s"):
        E2BRunner(sandbox, cancel_timeout_s=0, e2b_module=FakeE2BModule)

    with pytest.raises(ValueError, match="cancel_timeout_s"):
        E2BRunner(sandbox, cancel_timeout_s=inf, e2b_module=FakeE2BModule)

    with pytest.raises(ValueError, match="cancel_timeout_s"):
        E2BRunner(sandbox, cancel_timeout_s=nan, e2b_module=FakeE2BModule)

    with pytest.raises(ValueError, match="cancellation_cleanup"):
        E2BRunner(
            sandbox,
            cancellation_cleanup=bad_cleanup,
            e2b_module=FakeE2BModule,
        )

    with pytest.raises(ValueError, match="timeout_cleanup"):
        E2BRunner(
            sandbox,
            timeout_cleanup=bad_cleanup,
            e2b_module=FakeE2BModule,
        )
