"""Running a reviewed script in a sandbox: modules, parameters, output files and requests."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.runtime.test_egress_event_settlement import _managed

from cayu.events import Event, EventType
from cayu.runners import ExecCommand, ExecResult, LaunchedRunner, LocalRunner
from cayu.runners.base import Runner
from cayu.sandbox_broker import BrokeredSandboxRunner
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.workspaces import (
    SandboxScript,
    SandboxScriptOutputError,
    SandboxScriptResult,
    run_sandbox_script,
)
from cayu.workspaces.runner import DEFAULT_RUNNER_WORKSPACE_READ_LIMIT_BYTES, RunnerWorkspace

_REPORT = SandboxScript(
    source="""
import json, sys
import paging
from service.calls import fetch

parameters, output = json.load(open(sys.argv[1])), sys.argv[2]
for number, page in enumerate(paging.pages(fetch(parameters["account"]), parameters["size"])):
    with open(f"{output}/page-{number}.json", "w") as handle:
        json.dump(page, handle)
print("done", file=sys.stderr)
""",
    modules={
        "paging.py": "def pages(items, size):\n"
        "    return [items[at:at + size] for at in range(0, len(items), size)]\n",
        "service/__init__.py": "",
        "service/calls.py": "def fetch(account):\n    return [account + str(n) for n in range(3)]\n",
    },
)


def _runner(root: Path) -> LocalRunner:
    return LocalRunner(root, inherit_env=False)


def _run(runner: Runner, script: SandboxScript, **options: Any) -> SandboxScriptResult:
    options.setdefault("python_executable", sys.executable)
    return asyncio.run(run_sandbox_script(runner, script, **options))


def test_a_script_imports_its_modules_reads_parameters_and_returns_its_files(
    tmp_path: Path,
) -> None:
    result = _run(_runner(tmp_path), _REPORT, parameters={"account": "é-", "size": 2})

    assert result.execution.exit_code == 0, result.execution.stderr
    assert result.execution.stderr == "done\n"
    assert {path: json.loads(content) for path, content in result.files.items()} == {
        "page-0.json": ["é-0", "é-1"],
        "page-1.json": ["é-2"],
    }
    assert result.egress_requests is None  # This runner doesn't record requests.
    assert result.redacted_files == ()
    assert list(tmp_path.iterdir()) == []


def test_a_failed_script_is_a_result_with_the_files_it_wrote(tmp_path: Path) -> None:
    script = SandboxScript(
        "import os, sys\n"
        "os.makedirs(sys.argv[2] + '/deep/er')\n"
        "open(sys.argv[2] + '/deep/er/partial', 'wb').write(bytes([0, 255]))\n"
        "open(sys.argv[2] + '/empty', 'w')\n"
        "sys.exit(7)\n"
    )
    result = _run(_runner(tmp_path), script)

    assert result.execution.exit_code == 7
    assert dict(result.files) == {"deep/er/partial": b"\x00\xff", "empty": b""}
    assert list(tmp_path.iterdir()) == []


class _CappedRunner(LocalRunner):
    """A local runner that returns at most a fixed amount of a command's output."""

    max_exec_output_bytes = 16 * 1024

    async def exec(
        self, command: ExecCommand, *, output_limit_bytes: int | None = None, **kwargs: Any
    ) -> ExecResult:
        cap = self.max_exec_output_bytes
        assert cap is not None
        limit = cap if output_limit_bytes is None else min(cap, output_limit_bytes)
        return await super().exec(command, output_limit_bytes=limit, **kwargs)


def test_output_files_larger_than_one_commands_output_come_back_whole(tmp_path: Path) -> None:
    contents = {"large": os.urandom(40_000), "small": b"x", "medium": os.urandom(15_000)}
    for name, content in contents.items():
        (tmp_path / name).write_bytes(content)
    script = SandboxScript(
        "import json, shutil, sys\n"
        "for name in json.load(open(sys.argv[1]))['names']:\n"
        "    shutil.copy(f'../{name}', sys.argv[2])\n"
    )
    runner = _CappedRunner(tmp_path, inherit_env=False)
    result = _run(runner, script, parameters={"names": list(contents)})
    assert result.execution.exit_code == 0, result.execution.stderr
    assert dict(result.files) == contents


def test_a_file_rewritten_between_pages_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A process the script left behind replaces the file with one of the same size.
    read_bytes = RunnerWorkspace.read_bytes

    async def rewritten(self: RunnerWorkspace, path: str, **options: Any) -> Any:
        page = await read_bytes(self, path, **options)
        if page.offset == 0 and page.truncated:
            (Path(self.runner_cwd) / path).write_bytes(b"B" * page.total_bytes)
        return page

    monkeypatch.setattr(RunnerWorkspace, "read_bytes", rewritten)
    script = SandboxScript("import sys\nopen(sys.argv[2] + '/x', 'wb').write(b'A' * (9 << 20))\n")
    with pytest.raises(SandboxScriptOutputError, match="x changed while it was read"):
        _run(_runner(tmp_path), script)


@pytest.mark.parametrize("sizes", [[9 << 20], [3 << 20] * 2], ids=["one-large", "several"])
def test_one_command_never_reads_more_than_a_page(tmp_path: Path, sizes: list[int]) -> None:
    # A command holds what it returns in the sandbox's memory, which may be small.
    class Counting(LocalRunner):
        largest = 0

        async def exec(self, command: ExecCommand, **kwargs: Any) -> ExecResult:
            result = await super().exec(command, **kwargs)
            self.largest = max(self.largest, len(result.stdout))
            return result

    script = SandboxScript(
        "import json, sys\n"
        "for n, size in enumerate(json.load(open(sys.argv[1]))['sizes']):\n"
        "    open(f'{sys.argv[2]}/{n}', 'wb').truncate(size)\n"
    )
    runner = Counting(tmp_path, inherit_env=False)
    result = _run(runner, script, parameters={"sizes": sizes})
    assert [len(result.files[str(n)]) for n in range(len(sizes))] == sizes
    page = DEFAULT_RUNNER_WORKSPACE_READ_LIMIT_BYTES
    assert runner.largest <= 4 * ((page + 2) // 3) + 4096  # Base64, and a status line.


def test_files_over_the_callers_limit_are_refused_with_the_rest_of_the_result(
    tmp_path: Path,
) -> None:
    script = SandboxScript("import sys\nopen(sys.argv[2] + '/a', 'w').write('x' * 11)\n")
    with pytest.raises(SandboxScriptOutputError, match="hold 11 bytes") as caught:
        _run(_runner(tmp_path), script, max_files_bytes=10)
    assert caught.value.result.execution.exit_code == 0
    assert dict(caught.value.result.files) == {}
    assert list(tmp_path.iterdir()) == []
    assert dict(_run(_runner(tmp_path), script, max_files_bytes=11).files) == {"a": b"x" * 11}


def test_files_over_the_limit_are_not_read_into_this_process(tmp_path: Path) -> None:
    class Counting(LocalRunner):
        returned = 0

        async def exec(self, command: ExecCommand, **kwargs: Any) -> ExecResult:
            result = await super().exec(command, **kwargs)
            self.returned += len(result.stdout)
            return result

    script = SandboxScript(
        "import sys\n"
        "for n in range(16):\n"
        "    open(f'{sys.argv[2]}/{n}', 'wb').write(bytes(1 << 20))\n"
    )
    runner = Counting(tmp_path, inherit_env=False)
    with pytest.raises(SandboxScriptOutputError, match=f"hold {16 << 20} bytes"):
        _run(runner, script, max_files_bytes=1 << 20)
    assert runner.returned < 1 << 16


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every directory")
def test_the_rest_of_the_workspace_is_not_walked(tmp_path: Path) -> None:
    private = tmp_path / "private"
    private.mkdir(mode=0o000)
    script = SandboxScript("import sys\nopen(sys.argv[2] + '/a', 'w').write('x')\n")
    try:
        for limit in (None, 1):
            result = _run(_runner(tmp_path), script, max_files_bytes=limit)
            assert dict(result.files) == {"a": b"x"}
    finally:
        private.chmod(0o700)


def test_a_cancellation_during_the_cleanup_does_not_stop_it(tmp_path: Path) -> None:
    class SlowCleanup(LocalRunner):
        cleaning: asyncio.Event
        resume: asyncio.Event

        async def exec(self, command: ExecCommand, **kwargs: Any) -> ExecResult:
            if (command.argv or [""])[0] == "rm":
                self.cleaning.set()
                await self.resume.wait()
            return await super().exec(command, **kwargs)

    async def run() -> None:
        runner = SlowCleanup(tmp_path, inherit_env=False)
        runner.cleaning, runner.resume = asyncio.Event(), asyncio.Event()
        running = asyncio.create_task(
            run_sandbox_script(runner, SandboxScript(""), python_executable=sys.executable)
        )
        await runner.cleaning.wait()
        running.cancel()
        await asyncio.sleep(0)
        assert not running.done()
        runner.resume.set()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(run())
    assert list(tmp_path.iterdir()) == []


def test_a_script_that_times_out_returns_no_files(tmp_path: Path) -> None:
    script = SandboxScript(
        "import sys, time\nopen(sys.argv[2] + '/a', 'w').write('half')\ntime.sleep(60)\n"
    )
    result = _run(_runner(tmp_path), script, timeout_s=3)
    assert result.execution.timed_out
    assert dict(result.files) == {}
    assert list(tmp_path.iterdir()) == []


def test_a_cancelled_run_removes_its_files(tmp_path: Path) -> None:
    script = SandboxScript(
        "import sys, time\nopen(sys.argv[2] + '/started', 'w')\ntime.sleep(60)\n"
    )

    async def run() -> None:
        running = asyncio.create_task(
            run_sandbox_script(_runner(tmp_path), script, python_executable=sys.executable)
        )
        while not list(tmp_path.glob(".cayu-script-*/output/started")):
            assert not running.done()
            await asyncio.sleep(0.01)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(run())
    assert list(tmp_path.iterdir()) == []


def test_runs_at_the_same_time_keep_their_files_apart(tmp_path: Path) -> None:
    script = SandboxScript(
        "import json, sys\n"
        "open(sys.argv[2] + '/a', 'w').write(json.load(open(sys.argv[1]))['value'])\n"
    )

    async def run() -> list[SandboxScriptResult]:
        runner = _runner(tmp_path)
        return await asyncio.gather(
            *(
                run_sandbox_script(
                    runner,
                    script,
                    parameters={"value": value},
                    python_executable=sys.executable,
                )
                for value in ("one", "two", "three")
            )
        )

    assert [dict(result.files) for result in asyncio.run(run())] == [
        {"a": b"one"},
        {"a": b"two"},
        {"a": b"three"},
    ]


@pytest.mark.parametrize("stored", [True, False])
def test_the_result_lists_the_requests_made_while_the_script_ran(
    tmp_path: Path, stored: bool
) -> None:
    events: list[Event] = []

    async def emitter(event: Event) -> Event:
        events.append(event)
        return event

    class Requesting(LocalRunner):
        """Sends a request for each script run, as the script in a real sandbox would."""

        request: Any = None

        async def exec(self, command: ExecCommand, **kwargs: Any) -> ExecResult:
            if (command.argv or [""])[0] == "sh":
                await self.request("/v1/customers")
            return await super().exec(command, **kwargs)

    async def run() -> SandboxScriptResult:
        inner = Requesting(tmp_path, inherit_env=False)

        async def create(request: Any) -> Runner:
            del request
            return inner

        managed, request = await _managed(emitter if stored else None, runner_factory=create)
        inner.request = request
        await request("/v1/earlier")
        # A wrapper around the managed runner forwards what it records.
        wrapped = LaunchedRunner(managed, lambda command: command)
        result = await run_sandbox_script(
            wrapped, SandboxScript("print('ok')\n"), python_executable=sys.executable
        )
        await request("/v1/later")
        await managed.egress_events_settled()
        await managed.close()
        return result

    result = asyncio.run(run())
    assert result.execution.stdout == "ok\n"
    assert result.egress_requests is not None
    [seen] = result.egress_requests
    assert seen.type == EventType.EGRESS_REQUEST_AUTHORIZED
    assert seen.payload["path"] == "/v1/customers"
    requests = [event.payload["path"] for event in events if event.type == seen.type]
    assert requests == (["/v1/customers"] if stored else [])


def test_a_script_runs_in_a_brokered_sandbox(tmp_path: Path) -> None:
    async def run() -> SandboxScriptResult:
        client = FakeBroker(tmp_path / "cloud").client()
        created = await client.create(
            idempotency_key="script", image="coding-python", egress_mode="none", lease_seconds=60
        )
        sandbox = await client.wait_until_ready(created.id, timeout_s=5, poll_interval_s=0)
        runner = BrokeredSandboxRunner(client, sandbox, poll_wait_seconds=1)
        result = await run_sandbox_script(
            runner,
            _REPORT,
            parameters={"account": "a", "size": 5},
            python_executable=sys.executable,
        )
        await runner.close()
        return result

    result = asyncio.run(run())
    assert result.execution.exit_code == 0, result.execution.stderr
    assert dict(result.files) == {"page-0.json": b'["a0", "a1", "a2"]'}


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"source": "", "name": "a/b.py"}, ValueError),
        ({"source": "", "name": "../b.py"}, ValueError),
        ({"source": "", "modules": {"../b.py": ""}}, ValueError),
        ({"source": "", "modules": {"/b.py": ""}}, ValueError),
        ({"source": "", "modules": {"./script.py": ""}}, ValueError),
        ({"source": b""}, TypeError),
        ({"source": "", "modules": {"b.py": b""}}, TypeError),
    ],
)
def test_script_files_stay_in_the_scripts_directory(
    arguments: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        SandboxScript(**arguments)


def test_run_sandbox_script_rejects_unsupported_runner() -> None:
    with pytest.raises(TypeError, match="Runner or a tool's ctx.runner"):
        asyncio.run(run_sandbox_script(object(), SandboxScript("")))  # type: ignore[arg-type]


def test_tool_runs_two_scripts_in_one_egress_sandbox_with_redacted_files(
    tmp_path: Path,
) -> None:
    import base64

    from tests.core._workload_secret_support import FakeProvider, collect_events
    from tests.runtime.test_egress_event_settlement import _Upstream
    from tests.runtime.test_egress_factory import (
        _broker_request,
        _RecordingAdapter,
        _virtual_factory,
    )

    from cayu.agents import AgentSpec
    from cayu.applications import CayuApp
    from cayu.environments.base import EnvironmentSpec
    from cayu.messages import Message
    from cayu.providers.base import ModelStreamEvent
    from cayu.runners.base import RunnerExecutionError
    from cayu.sessions.requests import RunRequest
    from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
    from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor

    secret_value = "canary-sandbox-script-secret-value"
    encoded_secret = base64.b64encode(secret_value.encode("utf-8")).decode("ascii")
    # Exceeds _CappedRunner.max_exec_output_bytes (16 KiB) so output paging and digest check run.
    binary_payload = bytes(range(256)) * 160
    assert len(binary_payload) > _CappedRunner.max_exec_output_bytes

    (tmp_path / "binary.bin").write_bytes(binary_payload)
    # Multi-page file containing the secret so raw transport is paged and digest-checked first.
    large_secret_payload = (b"prefix-" * 3000) + secret_value.encode("utf-8") + (b"-suffix" * 3000)
    assert len(large_secret_payload) > _CappedRunner.max_exec_output_bytes
    (tmp_path / "large-secret.txt").write_bytes(large_secret_payload)

    script = SandboxScript(
        source="""
import json, shutil, sys

params = json.load(open(sys.argv[1]))
out = sys.argv[2]
print("stdout:" + params["leak"])
print("stderr:" + params["leak"], file=sys.stderr)
if params["step"] == "first":
    shutil.copy("../binary.bin", f"{out}/binary.bin")
    shutil.copy("../large-secret.txt", f"{out}/large-secret.txt")
    open(f"{out}/encoded.txt", "w").write("b64=" + params["encoded"])
    open(f"{out}/plain.txt", "w").write("clean-report")
else:
    open(f"{out}/second.txt", "w").write("step-two")
""",
        name="collect.py",
    )

    request_paths = iter(["/v1/customers", "/v1/payouts"])
    created_runners: list[Runner] = []
    adapter_holder: dict[str, Any] = {}

    class _CappedRequestingRunner(_CappedRunner):
        async def _maybe_request(self, command: ExecCommand) -> None:
            if (command.argv or [""])[0] == "sh":
                broker = adapter_holder["adapter"].captured["broker"]
                grant = adapter_holder["adapter"].captured["grant"]
                await broker.handle_request(
                    _broker_request(grant.presented_value, next(request_paths))
                )

        async def exec(
            self, command: ExecCommand, *, output_limit_bytes: int | None = None, **kwargs: Any
        ) -> ExecResult:
            await self._maybe_request(command)
            return await super().exec(command, output_limit_bytes=output_limit_bytes, **kwargs)

        async def exec_redacted(
            self, command: ExecCommand, *, output_limit_bytes: int | None = None, **kwargs: Any
        ) -> ExecResult:
            await self._maybe_request(command)
            cap = self.max_exec_output_bytes
            assert cap is not None
            limit = cap if output_limit_bytes is None else min(cap, output_limit_bytes)
            return await super().exec_redacted(command, output_limit_bytes=limit, **kwargs)

    async def create_inner(request: Any) -> Runner:
        del request
        inner = _CappedRequestingRunner(tmp_path, inherit_env=False)
        created_runners.append(inner)
        return inner

    adapter = _RecordingAdapter("fake", runner_factory=create_inner)
    adapter_holder["adapter"] = adapter
    factory = _virtual_factory(adapter=adapter, upstream=_Upstream())

    results: list[SandboxScriptResult] = []
    captured_handles: list[Any] = []

    class RunScriptTool(Tool):
        spec = ToolSpec(
            name="run_script",
            description="Run the reviewed script inside the session sandbox.",
            input_schema={
                "type": "object",
                "properties": {"step": {"type": "string"}},
                "required": ["step"],
            },
            max_terminal_payload_bytes=4096,
        )

        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            assert ctx.runner is not None
            captured_handles.append(ctx.runner)
            result = await run_sandbox_script(
                ctx.runner,
                script,
                parameters={
                    "step": args["step"],
                    "leak": secret_value,
                    "encoded": encoded_secret,
                },
                python_executable=sys.executable,
            )
            results.append(result)
            return ToolResult(content=f"ran:{args['step']}:{sorted(result.files)}")

    provider = FakeProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="call-script-1", name="run_script", arguments={"step": "first"}
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.tool_call(
                    id="call-script-2", name="run_script", arguments={"step": "second"}
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )

    redactor = SecretRedactor(secret_value).with_base64_forms()
    app = CayuApp(enable_logging=False, secret_redactor=redactor)
    app.register_provider(provider, default=True)
    app.register_environment_factory(EnvironmentSpec(name="egress-env"), factory, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[RunScriptTool()])

    async def scenario() -> list[Event]:
        events = await collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "run both scripts")],
            ),
        )
        # After the tool call has ended, the same handle refuses to run a script.
        with pytest.raises(RunnerExecutionError):
            await run_sandbox_script(
                captured_handles[0],
                SandboxScript("print('late')\n"),
                python_executable=sys.executable,
            )
        return events

    events = asyncio.run(scenario())

    # Both tool calls shared the same sandbox allocation.
    assert len(created_runners) == 1
    assert len(results) == 2

    first, second = results
    assert first.execution.exit_code == 0
    assert first.execution.stdout == f"stdout:{REDACTED_SECRET}\n"
    assert first.execution.stderr == f"stderr:{REDACTED_SECRET}\n"
    assert secret_value not in first.execution.stdout
    assert secret_value not in first.execution.stderr

    # Binary file without secret is complete (> output cap) and identical byte for byte.
    assert first.files["binary.bin"] == binary_payload
    assert first.files["plain.txt"] == b"clean-report"
    # Secret-bearing files (verbatim multi-page and base64-encoded) come back redacted.
    assert first.files["encoded.txt"] == f"b64={REDACTED_SECRET}".encode()
    expected_large = (b"prefix-" * 3000) + REDACTED_SECRET.encode() + (b"-suffix" * 3000)
    assert first.files["large-secret.txt"] == expected_large
    assert first.redacted_files == ("encoded.txt", "large-secret.txt")
    assert "binary.bin" not in first.redacted_files
    assert "plain.txt" not in first.redacted_files

    assert second.execution.exit_code == 0
    assert dict(second.files) == {"second.txt": b"step-two"}
    assert second.redacted_files == ()

    # Each script sees only the egress requests that completed while it ran.
    assert first.egress_requests is not None
    assert [event.payload["path"] for event in first.egress_requests] == ["/v1/customers"]
    assert first.egress_requests[0].type == EventType.EGRESS_REQUEST_AUTHORIZED
    assert second.egress_requests is not None
    assert [event.payload["path"] for event in second.egress_requests] == ["/v1/payouts"]
    assert second.egress_requests[0].type == EventType.EGRESS_REQUEST_DENIED

    # Commands were recorded under the session's tool calls and run directories were removed.
    runner_events = [
        event
        for event in events
        if event.type in {EventType.RUNNER_EXEC_STARTED, EventType.RUNNER_EXEC_COMPLETED}
    ]
    assert runner_events
    assert secret_value not in repr(events)
    assert encoded_secret not in repr(events)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["binary.bin", "large-secret.txt"]


def test_tool_handle_splits_large_parameters_on_deferred_brokered_runner(tmp_path: Path) -> None:
    from cayu.environments.deferred import DeferredRunner
    from cayu.sandbox_broker.runner import BROKERED_SANDBOX_ROOT
    from cayu.tools._redaction import InvocationRedactorSnapshot
    from cayu.tools._resources import InvocationWorkspaceMutationOwner
    from cayu.tools._runner import InvocationRunnerHandle
    from cayu.vaults.redaction import SecretRedactor

    large_value = "a" * 800_000
    script = SandboxScript(
        "import json, sys\n"
        "params = json.load(open(sys.argv[1]))\n"
        "open(sys.argv[2] + '/length.txt', 'w').write(str(len(params['payload'])))\n"
    )

    async def scenario() -> SandboxScriptResult:
        client = FakeBroker(tmp_path / "cloud").client()
        created = await client.create(
            idempotency_key="deferred-script",
            image="coding-python",
            egress_mode="none",
            lease_seconds=60,
        )
        sandbox = await client.wait_until_ready(created.id, timeout_s=5, poll_interval_s=0)
        live = BrokeredSandboxRunner(client, sandbox, poll_wait_seconds=1)

        class _State:
            materialized_runner: Runner | None = None

            async def materialize(self, reason: str) -> Runner:
                del reason
                self.materialized_runner = live
                return live

        deferred = DeferredRunner(
            _State(),  # type: ignore[arg-type]
            default_cwd=BROKERED_SANDBOX_ROOT,
            configured_candidate=None,
            environment_authority=None,
            isolation=live.isolation,
        )
        assert deferred.max_exec_stdin_bytes is None
        owner = InvocationWorkspaceMutationOwner()
        handle = InvocationRunnerHandle(
            deferred,
            redactor_snapshot_provider=lambda: InvocationRedactorSnapshot(
                revision=0, redactor=SecretRedactor()
            ),
            mutation_owner=owner,
        )
        try:
            result = await run_sandbox_script(
                handle,
                script,
                parameters={"payload": large_value},
                python_executable=sys.executable,
            )
            await owner.seal_and_wait()
            return result
        finally:
            await live.close()

    result = asyncio.run(scenario())
    assert result.execution.exit_code == 0, result.execution.stderr
    assert dict(result.files) == {"length.txt": str(len(large_value)).encode()}
    assert result.redacted_files == ()
