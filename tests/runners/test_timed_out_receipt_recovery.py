"""Recovery of a timed-out receipt command whose worker died before it verified the stop.

The Docker CLI is simulated and answers from one container's state; the tool,
its journal, the runner and the recovery functions are the shipped ones.
"""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import suppress
from typing import Any

import pytest
from tests.runners.test_command_or_sandbox_cleanup import (
    _bind_app_tool_call,
    _cleanup_steps,
    _evidence_runner,
    _is_observer,
    _observer_args,
)

import cayu.tools.structured_commands as structured_commands
from cayu.environments.docker_toolchains import (
    DockerCodingCommandAuthority,
    DockerCodingToolchainProfile,
)
from cayu.runners import docker as docker_module
from cayu.runners._docker_command_receipt import SCHEMA, guest_program, seal
from cayu.runners.base import ExecResult
from cayu.runners.docker_workload import (
    DockerImageIdentity,
    DockerTmpfsMount,
    DockerWorkloadRestrictions,
)
from cayu.tools._redaction import InvocationRedactorSnapshot
from cayu.tools._runner import (
    durable_runner_receipt_observer,
    durable_runner_recovery_authority,
    durable_runner_timeout_settler,
    invocation_runner_handle,
)
from cayu.tools.base import DurableToolRecoveryAuthority, DurableToolRecoveryIdentity, ToolContext
from cayu.tools.structured_commands import RunCommandTool
from cayu.vaults import SecretRedactor
from cayu.workspaces import LocalWorkspace

_ARGUMENTS = {"selector": "tests", "args": []}
CALL = {
    "parent_session_id": "session",
    "parent_run_epoch": 1,
    "execution_profile_fingerprint": "profile",
    "environment_name": "coding",
    "environment_allocation_fingerprint": "allocation",
    "model_step_id": "mstep_" + "1" * 32,
    "model_attempt_id": "mattempt_" + "1" * 32,
    "tool_round_id": "tround_" + "1" * 32,
    "tool_call_id": "call",
    "idempotency_key": "invocation",
    "arguments": _ARGUMENTS,
}


class _WorkerDied(BaseException):
    pass


async def recover_call(tool, runner, call, *, workspace, load, store):
    """Reconcile one call with the authority Runtime gives a recovering owner."""

    resource, operation = durable_runner_recovery_authority(runner)
    evidence = await tool.reconcile_durable_tool_call(
        **call,
        started=True,
        load_operation=load,
        recovery_authority=DurableToolRecoveryAuthority(
            agent_name="agent",
            environment_name=call["environment_name"],
            workspace=workspace,
            artifact_reader=None,
            compare_and_set_operation=store,
            runner_resource_identity=resource,
            reconcile_runner_operation=operation,
            reconcile_runner_receipt=durable_runner_receipt_observer(
                runner, redactor=SecretRedactor()
            ),
            settle_timed_out_command=durable_runner_timeout_settler(runner),
        ),
    )
    assert evidence is not None
    return evidence


class _Container:
    """One container, its receipt and the journal, which all outlive a worker."""

    def __init__(self, *, verified: bool = True, outcome: str = "timed_out") -> None:
        self.verified = verified
        self.outcome = outcome  # "timed_out", "finished" or "cancelled"
        self.names_supervisor = True
        self.exists = True
        self.receipt: bytes | None = None
        self.records: dict[str, dict[str, Any]] = {}
        self.issued: list[list[str]] = []
        self.dies_at: str | None = None
        self.read_failure: BaseException | None = None
        self.dead = False

    def step(self, name: str) -> None:
        """Nothing that a worker does after its death has an effect."""

        if name == self.dies_at:
            self.dead = True
        if self.dead:
            raise _WorkerDied

    async def __call__(self, command, **kwargs):
        argv = command.argv
        if guest_program() in argv:
            self.issued.append(argv)
            if self.outcome != "cancelled":
                self.sign(json.loads(kwargs["stdin"]))
            self.step("signed")
            if self.outcome == "cancelled":
                raise asyncio.CancelledError
            return ExecResult(timed_out=self.outcome == "timed_out", exit_code=-9)
        for mode in ("find", "verify"):
            if _is_observer(argv, mode):
                self.step(mode)
                self.issued.append(argv)
                if mode == "find":
                    return ExecResult(stdout="4321 9876\n")
                return ExecResult(exit_code=0 if self.exists and self.verified else 1)
        if argv[1:3] == ["rm", "-f"]:
            self.step("remove")
            self.issued.append(argv)
            self.exists, self.receipt = False, None
            self.step("removed")
            return ExecResult()
        if argv[-1].endswith("/receipt.json"):
            self.step("read")
            if self.read_failure is not None:
                raise self.read_failure
            if self.receipt is None:
                return ExecResult(exit_code=1)
            return ExecResult(stdout=self.receipt.decode())
        self.step("stop")
        self.issued.append(argv)
        return ExecResult(exit_code=0 if self.exists else 1)

    def sign(self, launch: dict[str, Any]) -> None:
        timed_out = self.outcome == "timed_out"
        payload = {
            "schema": SCHEMA,
            "identity": launch["identity"],
            "request_sha256": launch["request_sha256"],
            "timeout_seconds": launch["timeout_seconds"],
            "output_limit": launch["output_limit"],
            "exit_code": -9 if timed_out else 0,
            "timed_out": timed_out,
            "stdout": base64.b64encode(b"partial\n").decode(),
            "stderr": "",
            "stdout_bytes": 8,
            "stderr_bytes": 0,
        }
        if timed_out and self.names_supervisor:
            payload["supervisor"] = [77, 9876]
        self.receipt = seal(payload, bytes.fromhex(launch["key"]))

    def before_write(self, record: dict[str, Any]) -> None:
        result = record["runner_terminal_result"]
        if record["state"] == "terminal":
            self.step("terminal")
        elif result is not None:
            # The result alone, or also what happened to the command's processes.
            unsettled = result["structured"]["workspace_mutation_settlement"] == "uncertain"
            self.step("result" if unsettled else "checkpoint")

    @property
    def dispatches(self) -> int:
        return sum(guest_program() in argv for argv in self.issued)

    @property
    def removals(self) -> int:
        return sum(argv[1:3] == ["rm", "-f"] for argv in self.issued)


@pytest.fixture
def worker(monkeypatch, tmp_path):
    async def admitted(*args, **kwargs):
        return None

    monkeypatch.setattr(structured_commands, "ensure_coding_toolchain_runner_admission", admitted)
    authority = DockerCodingCommandAuthority(
        selector="tests",
        revision="1",
        description="Run the tests.",
        exposure="structured_command",
        executable="/usr/bin/python3",
        fixed_arguments=("-m", "pytest"),
        max_arguments=0,
        timeout_seconds=2,
        max_output_bytes=1024,
    )
    tool = RunCommandTool(
        toolchain_profile=DockerCodingToolchainProfile(
            profile_id="recovery",
            revision="1",
            image_identity=DockerImageIdentity(reference="test@sha256:" + "a" * 64),
            platform_architecture="amd64",
            command_authorities=(authority,),
        )
    )
    workspace = LocalWorkspace(tmp_path)

    class Worker:
        """A process that runs the tool or recovers its call, until it dies."""

        def __init__(self, container, *, dies_at=None, restrictions=None):
            self.container = container
            container.dies_at, container.dead = dies_at, False
            monkeypatch.setattr(docker_module, "run_subprocess", container)
            self.runner = _evidence_runner(restrictions)

        def run(self):
            ctx = ToolContext(
                session_id="session",
                agent_name="agent",
                environment_name="coding",
                workspace_id=workspace.id,
                idempotency_key="invocation",
                workspace=workspace,
                runner=invocation_runner_handle(
                    self.runner,
                    redactor_snapshot_provider=lambda: InvocationRedactorSnapshot(
                        revision=0, redactor=SecretRedactor()
                    ),
                ),
            )
            _bind_app_tool_call(
                ctx,
                tool_name="run_command",
                arguments=_ARGUMENTS,
                records=self.container.records,
                before_write=self.container.before_write,
            )
            with suppress(_WorkerDied, asyncio.CancelledError, BaseExceptionGroup):
                asyncio.run(tool.run(ctx, _ARGUMENTS))

        async def load(self, key):
            return self.container.records.get(key)

        async def store(self, key, expected, desired, secondary):
            assert self.container.records.get(key) == expected
            self.container.before_write(desired)
            self.container.records[key] = desired
            return desired

        def is_recoverable(self) -> bool:
            before = (self.container.exists, json.dumps(self.container.records))
            ready = asyncio.run(
                tool.inspect_durable_tool_call(
                    identity=DurableToolRecoveryIdentity(**CALL),
                    load_operation=self.load,
                    observe_receipt=durable_runner_receipt_observer(
                        self.runner, redactor=SecretRedactor()
                    ),
                )
            )
            assert before == (self.container.exists, json.dumps(self.container.records))
            return ready

        def recover(self):
            return asyncio.run(
                recover_call(
                    tool, self.runner, CALL, workspace=workspace, load=self.load, store=self.store
                )
            )

    return Worker


def _assert_known_timeout(evidence, container, *, kept: bool) -> None:
    assert evidence.disposition == "confirmed"
    structured = evidence.result.structured
    assert structured["status"] == "timed_out"
    assert (structured["stdout"], structured["stdout_truncated"]) == ("partial\n", False)
    assert structured["cleanup_uncertain"] is False
    assert structured["replayed"] is False
    assert _cleanup_steps(structured["artifacts"]) == (
        [("kill_command", "completed")]
        if kept
        else [("kill_command", "failed"), ("kill_sandbox", "completed")]
    )
    assert container.dispatches == 1
    assert container.exists is kept
    # The next recovery reads the same outcome from the journal alone.
    (record,) = container.records.values()
    assert record["state"] == "terminal"


@pytest.mark.parametrize("verified", [True, False])
@pytest.mark.parametrize(
    "dies_at", ["signed", "read", "result", "find", "stop", "verify", "checkpoint"]
)
def test_recovery_verifies_the_stop_its_worker_did_not(worker, dies_at, verified):
    container = _Container(verified=True if dies_at == "checkpoint" else verified)
    worker(container, dies_at=dies_at).run()
    assert container.exists
    # A stop that the dead worker verified, but did not record, is verified again.
    container.verified = verified
    issued = len(container.issued)

    recovery = worker(container)
    assert recovery.is_recoverable()
    evidence = recovery.recover()

    _assert_known_timeout(evidence, container, kept=verified)
    assert recovery.runner.lifecycle_state == ("reusable" if verified else "closed")
    stop, verify = container.issued[issued : issued + 2]
    # The supervisor is the one the receipt signed, not one found in the guest.
    assert stop[-2:] == ["77", "9876"] and "-u" not in stop
    assert _observer_args(verify) == ["verify", "77", "9876", "2.0"]
    replay = worker(container).recover()
    assert replay.disposition == "confirmed"
    assert container.removals == (0 if verified else 1)


def test_recovery_removes_a_container_whose_receipt_cannot_be_read(worker):
    container = _Container()
    # The result is in the journal already, so recovery doesn't need the receipt for it.
    worker(container, dies_at="find").run()
    container.read_failure = OSError(24, "Too many open files")

    recovery = worker(container)
    evidence = recovery.recover()

    _assert_known_timeout(evidence, container, kept=False)
    assert recovery.runner.lifecycle_state == "closed"


def test_an_interrupted_receipt_read_leaves_no_usable_runner(worker):
    container = _Container()
    worker(container, dies_at="find").run()
    container.read_failure = asyncio.CancelledError()

    recovery = worker(container)
    with pytest.raises(asyncio.CancelledError):
        recovery.recover()

    assert recovery.runner.lifecycle_state != "reusable"
    # The next recovery settles it.
    container.read_failure = None
    _assert_known_timeout(worker(container).recover(), container, kept=True)


@pytest.mark.parametrize("why", ["earlier version", "writable system tree"])
def test_recovery_removes_a_container_it_cannot_verify(worker, why):
    container = _Container()
    restrictions = None
    if why == "earlier version":
        container.names_supervisor = False
    else:
        restrictions = DockerWorkloadRestrictions(
            tmpfs=(
                *DockerWorkloadRestrictions().tmpfs,
                DockerTmpfsMount(target="/usr/local", size_bytes=1024 * 1024),
            )
        )
    worker(container, dies_at="signed", restrictions=restrictions).run()

    evidence = worker(container, restrictions=restrictions).recover()

    _assert_known_timeout(evidence, container, kept=False)
    assert not any(_is_observer(argv, "verify") for argv in container.issued)


@pytest.mark.parametrize(
    "dies_at", ["read", "stop", "verify", "result", "remove", "removed", "terminal"]
)
@pytest.mark.parametrize("verified", [True, False])
def test_second_crash_during_recovery_loses_nothing(worker, dies_at, verified):
    container = _Container(verified=verified)
    worker(container, dies_at="signed").run()
    with suppress(_WorkerDied, BaseExceptionGroup):
        worker(container, dies_at=dies_at).recover()
    if not container.exists:
        # The receipt went with the container; the journal has the result.
        assert container.receipt is None

    recovery = worker(container)
    assert recovery.is_recoverable()
    _assert_known_timeout(recovery.recover(), container, kept=verified)


@pytest.mark.parametrize("dies_at", ["remove", "removed", "checkpoint", "terminal"])
def test_worker_that_removed_the_container_leaves_the_result(worker, dies_at):
    """The container takes the receipt with it, so the worker records the result first."""

    container = _Container(verified=False)
    worker(container, dies_at=dies_at).run()
    assert container.exists is (dies_at == "remove")

    recovery = worker(container)
    assert recovery.is_recoverable()
    _assert_known_timeout(recovery.recover(), container, kept=False)


def test_failed_removal_stays_open_for_the_next_recovery(worker, monkeypatch):
    container = _Container(verified=False)
    worker(container, dies_at="signed").run()
    recovery = worker(container)

    async def refuse(self):
        raise RuntimeError("docker rm failed")

    with monkeypatch.context() as patch:
        patch.setattr(docker_module.DockerRunner, "_remove_container", refuse)
        evidence = recovery.recover()
    assert evidence.disposition == "unresolved"
    assert evidence.result.structured["cleanup_uncertain"] is True
    assert recovery.runner.lifecycle_state != "reusable"
    assert container.exists

    _assert_known_timeout(worker(container).recover(), container, kept=False)


@pytest.mark.parametrize("dies_at", ["signed", "checkpoint"])
def test_recovery_of_a_finished_command_keeps_its_container(worker, dies_at):
    container = _Container(verified=False, outcome="finished")
    worker(container, dies_at=dies_at).run()
    issued = len(container.issued)

    evidence = worker(container).recover()

    assert evidence.disposition == "confirmed"
    assert evidence.result.structured["status"] == "succeeded"
    assert evidence.result.structured["stdout"] == "partial\n"
    assert container.exists
    assert container.issued[issued:] == []  # Nothing is stopped, verified or removed.
    assert container.dispatches == 1


def test_recovery_of_a_cancelled_command_claims_nothing(worker):
    """The guest signs nothing for a cancelled command, so its outcome stays unknown."""

    container = _Container(outcome="cancelled")
    worker(container, dies_at="find").run()

    recovery = worker(container)
    assert not recovery.is_recoverable()
    evidence = recovery.recover()

    assert evidence.disposition == "unresolved"
    assert evidence.result.structured["status"] == "ambiguous"
    assert evidence.result.structured["cleanup_uncertain"] is True
    assert container.dispatches == 1
