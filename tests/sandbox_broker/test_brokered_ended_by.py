"""A brokered command the sandbox's watchdog ended carries ``ended_by`` as a local one does."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest

from cayu.runners import CommandEndedBy, ExecCommand, ExecResult
from cayu.sandbox_broker import BrokeredSandboxRunner, SandboxCommand
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker

MEMORY_END = {
    "kind": "memory_watchdog",
    "reason": (
        "the sandbox was using 3260 MiB of its 3584 MiB memory limit, so this command, "
        "which used the most (2900 MiB), was ended to keep the sandbox running"
    ),
    "used": 3260,
    "limit": 3584,
}
PROCESS_END = {
    "kind": "process_watchdog",
    "reason": (
        "the sandbox was running 2049 of its 2048 allowed processes and threads, so this "
        "command, which started the most, was ended to keep the sandbox running"
    ),
    "used": 2049,
    "limit": 2048,
}
# The command kills itself as the watchdog would, by SIGKILL.
KILLED = ExecCommand.process("sh", "-c", "kill -9 $$")


def _run(tmp_path: Path, finished_fields: dict[str, Any], command: ExecCommand) -> ExecResult:
    broker = FakeBroker(tmp_path / "cloud")
    broker.command_finished_fields = finished_fields

    async def scenario() -> ExecResult:
        client = broker.client()
        created = await client.create(
            idempotency_key="k", image="coding-python", egress_mode="none", lease_seconds=60
        )
        sandbox = await client.wait_until_ready(created.id, timeout_s=5, poll_interval_s=0)
        runner = BrokeredSandboxRunner(client, sandbox, poll_wait_seconds=1)
        try:
            return await runner.exec(command)
        finally:
            await runner.close()

    return asyncio.run(scenario())


@pytest.mark.parametrize("ended_by", [MEMORY_END, PROCESS_END], ids=["memory", "process"])
def test_a_watchdog_end_reaches_the_result_as_on_a_local_sandbox(
    tmp_path: Path, ended_by: dict[str, Any]
) -> None:
    result = _run(tmp_path, {"ended_by": ended_by}, KILLED)

    assert result.exit_code == -9
    assert result.ended_by == CommandEndedBy.model_validate(ended_by)
    assert result.ended_by.sentence == f"The sandbox ended this command: {ended_by['reason']}."
    assert result.model_dump()["ended_by"] == ended_by


@pytest.mark.parametrize(
    "finished_fields", [{}, {"ended_by": None}], ids=["older-broker", "not-ended"]
)
def test_a_command_the_watchdog_left_alone_has_no_ended_by(
    tmp_path: Path, finished_fields: dict[str, Any]
) -> None:
    result = _run(tmp_path, finished_fields, ExecCommand.process("true"))

    assert result.exit_code == 0
    assert result.ended_by is None
    assert "ended_by" not in result.model_dump()


@pytest.mark.parametrize(
    "malformed",
    ["memory_watchdog", {"kind": "memory_watchdog"}, {**MEMORY_END, "used": "3260"}],
    ids=["string", "missing-fields", "non-integer"],
)
def test_a_malformed_ended_by_is_logged_and_left_out(
    tmp_path: Path, malformed: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="cayu.sandbox_broker.client"):
        result = _run(tmp_path, {"ended_by": malformed}, KILLED)

    assert result.exit_code == -9
    assert result.ended_by is None
    assert "malformed ended_by" in caplog.text


def test_a_newer_brokers_extra_ended_by_fields_are_ignored() -> None:
    command = SandboxCommand.model_validate(
        {
            "command_id": "c",
            "status": "exited",
            "exit_code": -9,
            "ended_by": {**PROCESS_END, "pid": 42},
        }
    )

    assert command.ended_by == CommandEndedBy.model_validate(PROCESS_END)
