"""``cayu.testing.try_tool_call``: one real call, with the checks of production."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_tool_runs import Decide, Hook, Probe, Wrap

import cayu
from cayu.approvals.proposals import ToolCallProposalStatus
from cayu.environments import Environment, EnvironmentSpec
from cayu.events import EventType
from cayu.runners.local import LocalRunner
from cayu.testing import try_tool_call
from cayu.tools import WriteFileTool
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult
from cayu.tools.policy import ToolPolicyDecision
from cayu.tools.tool_runs import ToolPlace
from cayu.workspaces.local import LocalWorkspace


class Writes(Tool):
    """Writes a file into a copy, or wrongly into the session's own workspace."""

    spec = Wrap.spec
    runs_tools = (WriteFileTool(),)

    def __init__(self, folder: Path) -> None:
        super().__init__(type(self).spec)
        self.folder = folder

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        place = ToolPlace("copy", LocalWorkspace(self.folder))
        return await ctx.tools.run(
            "write_file", {"path": "a.txt", "content": "new", "mode": "create"}, at=place
        )


def _environment(folder: Path) -> Environment:
    return Environment(
        EnvironmentSpec(name="local"), workspace=LocalWorkspace(folder), runner=LocalRunner(folder)
    )


def test_an_inner_tool_really_runs_in_its_place(tmp_path: Path) -> None:
    trial = asyncio.run(try_tool_call(Writes(tmp_path)))
    assert trial.outcome.status is ToolCallProposalStatus.COMPLETED
    assert trial.result is not None and not trial.result.is_error
    assert (tmp_path / "a.txt").read_text() == "new"
    [place] = trial.places
    assert (place["place"], place["tool"], place["runs"]) == ("copy", "write_file", 1)


def test_it_refuses_what_production_refuses(tmp_path: Path) -> None:
    """A fake ``ctx.tools`` would let each of these pass."""

    own = asyncio.run(try_tool_call(Writes(tmp_path), environment=_environment(tmp_path)))
    assert own.outcome.status is not ToolCallProposalStatus.COMPLETED
    assert not (tmp_path / "a.txt").exists()

    policy = Decide(
        lambda request: (
            ToolPolicyDecision.ALLOW if request.place is None else ToolPolicyDecision.DENY
        )
    )
    denied = asyncio.run(try_tool_call(Writes(tmp_path), tool_policy=policy))
    assert [place["refused"] for place in denied.places] == [1]
    assert not (tmp_path / "a.txt").exists()


def test_a_tool_that_runs_no_other_tool(tmp_path: Path) -> None:
    async def body(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content=f"{args['name']} in {ctx.workspace_id is not None}")

    probe, hook = Probe(body), Hook("other", None)
    trial = asyncio.run(
        try_tool_call(
            probe, {"name": "x"}, environment=_environment(tmp_path), runtime_hooks=(hook,)
        )
    )
    assert trial.result is not None and trial.result.content == "x in True"
    assert hook.seen == ["probe"] and trial.places == ()
    assert EventType.TOOL_CALL_COMPLETED in [event.type for event in trial.events]


@pytest.mark.parametrize(
    ("decision", "status"),
    [
        (ToolPolicyDecision.REQUIRE_APPROVAL, ToolCallProposalStatus.PENDING_APPROVAL),
        (ToolPolicyDecision.DENY, ToolCallProposalStatus.BLOCKED),
    ],
)
def test_a_call_that_did_not_run(decision: ToolPolicyDecision, status: Any) -> None:
    probe = Probe()
    trial = asyncio.run(try_tool_call(probe, tool_policy=Decide(lambda request: decision)))
    assert trial.outcome.status is status
    assert probe.contexts == [] and trial.places == ()


def test_a_tool_that_raises() -> None:
    async def raises(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        raise LookupError("no such thing")

    trial = asyncio.run(try_tool_call(Probe(raises, effect=ToolEffect.NONE)))
    assert trial.outcome.status is ToolCallProposalStatus.FAILED
    external = asyncio.run(try_tool_call(Probe(raises, effect=ToolEffect.EXTERNAL)))
    # As in production, nobody knows what it did.
    assert external.outcome.status is ToolCallProposalStatus.UNSETTLED
    assert external.result is None


def test_the_guides_example(tmp_path: Path) -> None:
    guide = (Path(cayu.__file__).parent / "guides/authoring.md").read_text()
    code = guide.split("### Test a tool that runs another tool")[1].split("```python\n")[1]
    names: dict[str, Any] = {}
    exec(code.split("```")[0], names)
    names["test_checks_run_in_the_copy"](tmp_path)
