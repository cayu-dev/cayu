"""Public recovery of a check that timed out after its worker was killed.

Only Docker admission and transport are substituted, as in
``test_named_check_durable_recovery``: the guest's own supervisor stops the
command and signs the timeout, and the simulated tree observer decides whether
the recovering host can verify that stop.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.recovery.test_named_check_durable_recovery import build_app, wait_file
from tests.runners.test_docker_durable_commands import CONTAINER

from cayu.runners import docker
from cayu.runners._docker_command_receipt import guest_program
from cayu.runners.base import ExecResult
from cayu.runtime import _recovery_ownership, _recovery_plan_coordinator
from cayu.sessions import (
    RecoveryDecision,
    RecoveryExecutionRequest,
    RecoveryPlanAction,
    RecoveryPlanRequest,
    RecoveryPlanSelection,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor and SIGKILL")


async def recover(root: Path, *, verified: bool, dies_after_removal: bool = False):
    """Recover the session in a new app; return the commands it ran, and the events."""

    commands: list[str] = []
    removed = root / "container-removed"
    with pytest.MonkeyPatch.context() as patch:
        app, store, provider = build_app(root, patch)
        attached = docker.run_subprocess

        async def transport(command, **kwargs):
            argv = command.argv
            if argv[1:3] == ["rm", "-f"]:
                commands.append("remove")
                removed.touch()
                for receipt in (root / "receipts").glob("*/receipt.json"):
                    receipt.unlink()
                if dies_after_removal:
                    os._exit(9)
                return ExecResult()
            if argv[1:3] == ["container", "ls"]:
                return ExecResult(stdout="" if removed.exists() else CONTAINER)
            if removed.exists():
                return ExecResult(exit_code=1, stderr="No such container")
            if docker._COMMAND_TREE_OBSERVER in argv:
                commands.append("verify")
                return ExecResult(exit_code=0 if verified else 1)
            assert guest_program() not in argv, "Recovery must not dispatch the command again"
            return await attached(command, **kwargs)

        patch.setattr(docker, "run_subprocess", transport)
        if dies_after_removal:
            patch.setattr(
                _recovery_ownership, "_INCOMPLETE_RECOVERY_CLAIM_LEASE", timedelta(seconds=8)
            )
            patch.setattr(_recovery_plan_coordinator, "_RECOVERY_PLAN_EXECUTION_LEASE_SECONDS", 8)
            patch.setattr(_recovery_plan_coordinator, "_RECOVERY_PLAN_TASK_LEASE_SECONDS", 8)
        try:
            task = await app.task_store.load_task("check-task")
            if task.lease_expires_at is not None:
                remaining = (task.lease_expires_at - datetime.now(UTC)).total_seconds()
                await asyncio.sleep(max(0, remaining) + 0.05)
            request = RecoveryPlanRequest(
                selection=RecoveryPlanSelection(
                    session_ids=("recovery-check",), inactive_for_seconds=0
                )
            )
            async with asyncio.timeout(20):
                while True:
                    plan = await app.plan_recovery(request)
                    # A dead recovery holds its claims until their short leases expire.
                    if RecoveryPlanAction.AUTOMATIC_REPAIR in plan.items[0].allowed_actions:
                        break
                    await asyncio.sleep(0.2)
            assert commands == []  # Planning only reads.
            result = await app.execute_recovery(
                RecoveryExecutionRequest(
                    plan=plan,
                    decisions=(
                        RecoveryDecision(
                            item_id=plan.items[0].item_id,
                            action=RecoveryPlanAction.AUTOMATIC_REPAIR,
                        ),
                    ),
                    execution_id=f"recover-check-{os.getpid()}",
                )
            )
            assert result.items[0].error_code is None, result
            assert not provider.requests
            return commands, await store.load_events("recovery-check")
        finally:
            assert await app.drain_recovery_cleanups()
            await app.drain_environment_cleanups()
            await store.close()
            await app.task_store.close()


@pytest.fixture
def timed_out_after_worker_death(tmp_path, request):
    """Kill the worker while the check runs, and wait for the signed timeout."""

    factory_mode = request.param
    (tmp_path / "times-out").touch()
    if factory_mode:
        (tmp_path / "factory-mode").touch()
    worker = subprocess.Popen(
        [sys.executable, "-m", "tests.recovery.test_named_check_durable_recovery", str(tmp_path)]
    )
    try:
        wait_file(tmp_path / "started", worker)
        worker.kill()
        worker.wait(timeout=10)
        deadline = time.monotonic() + 20
        while not list((tmp_path / "receipts").glob("*/receipt.json")):
            assert time.monotonic() < deadline
            time.sleep(0.02)
        yield tmp_path
    finally:
        (tmp_path / "release").touch()
        if worker.poll() is None:
            worker.kill()
        worker.wait(timeout=10)


def _assert_known_timeout(events, *cleanup: tuple[str, str]) -> None:
    (terminal,) = [
        event for event in events if event.type.value in {"tool.call.completed", "tool.call.failed"}
    ]
    structured = terminal.payload["result"]["structured"]
    assert structured["status"] == "timed_out"
    assert structured["stdout"] == "partial\n"
    assert structured["replayed"] is False
    assert structured["cleanup_uncertain"] is False
    assert [(item["action"], item["status"]) for item in structured["artifacts"]] == list(cleanup)


@pytest.mark.parametrize(
    ("timed_out_after_worker_death", "verified"),
    [(False, False), (True, True), (True, False)],
    indirect=["timed_out_after_worker_death"],
)
def test_public_recovery_verifies_a_signed_timeout(timed_out_after_worker_death, verified):
    root = timed_out_after_worker_death
    commands, events = asyncio.run(recover(root, verified=verified))
    if verified:
        assert commands == ["verify"]
        _assert_known_timeout(events, ("kill_command", "completed"))
        # The workspace of the kept container is published, as after a live timeout.
        assert (root / "source" / "checked.txt").read_text() == "retained-command-effect"
    else:
        assert commands == ["verify", "remove"]
        _assert_known_timeout(events, ("kill_command", "failed"), ("kill_sandbox", "completed"))


@pytest.mark.parametrize("timed_out_after_worker_death", [True], indirect=True)
def test_recovery_that_died_after_a_removal_leaves_the_result(timed_out_after_worker_death):
    """No later recovery can reconnect, but the journal has the result."""

    root = timed_out_after_worker_death
    first = subprocess.run(
        [sys.executable, "-m", "tests.recovery.test_timed_out_check_recovery", str(root)],
        timeout=120,
    )
    assert first.returncode == 9
    assert (root / "container-removed").exists()
    (root / "reconnected").unlink()
    commands, events = asyncio.run(recover(root, verified=False))
    assert commands == []
    assert not (root / "reconnected").exists()
    _assert_known_timeout(events, ("kill_sandbox", "completed"))


if __name__ == "__main__":
    asyncio.run(recover(Path(sys.argv[1]), verified=False, dies_after_removal=True))
