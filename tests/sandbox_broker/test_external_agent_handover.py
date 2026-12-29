"""A coding CLI whose sandbox changes brokers mid-run says that this is what ended it."""

from __future__ import annotations

import asyncio
import shlex
import sys
from pathlib import Path

import pytest
from tests.external_agent_sdk import require_or_skip_vendor_sdk

from cayu import CayuApp, RunRequest
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import (
    ClaudeAgentAdapter,
    CodexAgentAdapter,
    ExternalAgentError,
    run_external_agent,
    runner_agent_launch,
)
from cayu.tasks import InMemoryTaskStore, TaskQuery
from cayu.testing import FakeSandboxBroker

_FIXTURE = Path(__file__).parents[1] / "fixtures/external_cli_events.py"


def _run(tmp_path: Path, vendor: str, *, failure: str):
    """Run the scripted CLI in a sandbox; return (raised error, task, events)."""

    require_or_skip_vendor_sdk(vendor)
    started = tmp_path / "started"
    cli = tmp_path / vendor
    # Claude's SDK asks for the version first; only the run itself counts as started.
    cli.write_text(
        f"#!/bin/sh\nexport CLI_FAILURE={failure}\n"
        f'case "$*" in *--version*) ;; *) touch {shlex.quote(str(started))} ;; esac\n'
        f'exec {shlex.quote(sys.executable)} {shlex.quote(str(_FIXTURE))} "$@"\n'
    )
    cli.chmod(0o755)

    async def scenario():
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()

        def launch(_context):
            return runner_agent_launch(runner=runner, cli=str(cli), environment={})

        adapter = (ClaudeAgentAdapter if vendor == "claude" else CodexAgentAdapter)(
            model="named", launch=launch
        )
        app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
        try:
            run = asyncio.create_task(
                run_external_agent(
                    app,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(60),
                    ),
                    adapter,
                    prompt="test",
                )
            )
            if failure == "hang":
                while not started.exists() and not run.done():
                    await asyncio.sleep(0.01)
                await broker.hand_over(runner.sandbox_id)
            with pytest.raises(ExternalAgentError) as caught:
                await run
            # The sandbox is still there, for the run that is started again.
            assert runner.loss_reason is None
            [task] = await app.task_store.list_tasks(TaskQuery())
            return caught.value, task, await app.session_store.load_events(task.session_id)
        finally:
            await app.aclose()
            await runner.close()

    return asyncio.run(scenario())


@pytest.mark.parametrize("vendor", ["claude", "codex"])
def test_a_run_a_handover_ended_says_so(tmp_path: Path, vendor: str) -> None:
    error, task, events = _run(tmp_path, vendor, failure="hang")
    assert error.codes == {"interrupted": "broker_handover"}
    assert "can be started again" in str(error)
    assert task.error is not None and task.error["codes"] == error.codes
    assert events[-1].payload["codes"] == error.codes


@pytest.mark.parametrize("vendor,failure", [("claude", "exit"), ("codex", "crash")])
def test_a_cli_that_died_by_itself_names_no_handover(
    tmp_path: Path, vendor: str, failure: str
) -> None:
    error, _task, _events = _run(tmp_path, vendor, failure=failure)
    assert "interrupted" not in error.codes
