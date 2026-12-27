"""The approval queue `cayu guide long-running` prints works as printed, with no table."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from cayu.cli import main

if TYPE_CHECKING:
    import pytest

_APP = """
from cayu import AgentSpec, CayuApp
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.storage import SQLiteSessionStore

{guide}


class Scripted(ModelProvider):
    name = "scripted"
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="scripted", behavior_version="1", implementation_version="1")

    async def stream(self, request):
        if any(message.role == "tool" for message in request.messages):
            yield ModelStreamEvent.text_delta("Done.")
        else:
            yield ModelStreamEvent.tool_call(
                id="call-1", name="pay_invoice", arguments={{"invoice_id": "INV-<7>"}})
        yield ModelStreamEvent.completed()


def build_app():
    app = CayuApp(session_store=SQLiteSessionStore("sessions.sqlite"),
                  human_review_policy=review_policy, enable_logging=False)
    app.register_provider(Scripted(), default=True)
    app.register_agent(AgentSpec(name="payer", model="test"), tools=[PayInvoice()],
                       tool_policy=approval_policy)
    return app
"""

_ASK = """
import asyncio, sys
from cayu import Message, RunRequest
from app import build_app

async def ask(session_id):
    async with build_app() as app:
        request = RunRequest(agent_name="payer", session_id=session_id,
                             messages=[Message.text("user", "Pay it.")])
        async for _ in app.run(request):
            pass

asyncio.run(ask(sys.argv[1]))
"""


def _guide(section: str, capsys: pytest.CaptureFixture[str]) -> str:
    assert main(["guide", f"long-running#{section}"]) == 0
    return capsys.readouterr().out


def _blocks(guide: str, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", guide, re.DOTALL)


def test_the_guide_shows_each_waiting_call_and_reads_a_denied_one_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = _blocks(_guide("approval-before-a-side-effect", capsys), "python")[0]
    guide = _guide("show-a-person-what-they-approve", capsys)
    policy, queue = _blocks(guide, "python")
    [commands] = _blocks(guide, "sh")
    waiting, approve, deny, show = commands.splitlines()
    [make_key] = re.findall(r"`(cayu keys generate [^`]*)`", guide)
    (tmp_path / "app.py").write_text(_APP.format(guide=f"{tool}\n{policy}"))
    (tmp_path / "ask.py").write_text(_ASK)
    (tmp_path / "approval_queue.py").write_text(queue)
    # As a reader's shell has it: the project's environment is active, and nothing set the key.
    environment = {
        **os.environ,
        "VIRTUAL_ENV": sys.prefix,
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
        "PYTHONPATH": str(Path(__file__).parents[2] / "src"),
    }
    environment.pop("CAYU_HUMAN_REVIEW_KEY", None)

    def run(command: str, answer: str = "") -> str:
        done = subprocess.run(
            shlex.split(command),
            cwd=tmp_path,
            env=environment,
            input=answer,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    run(make_key)
    run("uv run --env-file .env python ask.py first")
    run("uv run --env-file .env python ask.py second")
    listed = run(waiting)
    assert listed.count("INV-<7>") == 2
    [approval] = re.findall(r"^first  (\S+)  pay_invoice$", listed, re.MULTILINE)
    assert "INV-<7>" in run(deny.replace("SESSION", "first"), "y\n")
    run(approve.replace("SESSION", "second"), "y\n")
    assert run(waiting) == ""
    show = show.replace("APPROVAL", approval)
    shown = run(show.replace("SESSION", "first"))
    assert shown.startswith("denied\n") and "INV-<7>" in shown
    assert run(show.replace("SESSION", "gone")).startswith("session_not_found\n")
