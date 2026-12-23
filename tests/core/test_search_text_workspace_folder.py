"""``search_text`` searches the folder the workspace's paths start from."""

from __future__ import annotations

import asyncio
import shutil

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runners import LocalRunner
from cayu.tools import ListFilesTool, ReadFileTool, SearchTextTool
from cayu.tools.base import ToolContext
from cayu.workspaces import LocalWorkspace, RunnerWorkspace

pytestmark = pytest.mark.skipif(shutil.which("rg") is None, reason="needs ripgrep")

CALLS = (
    ("search_text", {"pattern": "needle"}),
    # A path narrows the search through a second listing in the same command.
    ("search_text", {"pattern": "needle", "path": "src", "mode": "content"}),
    ("list_files", {"pattern": "**/*.py"}),
    ("read_file", {"path": "src/inside.py"}),
)


def _checkout(tmp_path):
    (tmp_path / "app" / "src").mkdir(parents=True)
    (tmp_path / "app" / "src" / "inside.py").write_text("needle\n")
    (tmp_path / "outside.py").write_text("needle\n")
    return LocalRunner(tmp_path)


@pytest.mark.parametrize("kind", ["runner", "local"])
def test_the_file_tools_agree_on_a_workspace_below_the_runners_folder(tmp_path, kind) -> None:
    runner = _checkout(tmp_path)
    workspace = (
        RunnerWorkspace(runner, cwd="app") if kind == "runner" else LocalWorkspace(tmp_path / "app")
    )
    turns = [
        [
            ModelStreamEvent.tool_call(id="call", name=name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        for name, arguments in CALLS
    ]
    turns.append([ModelStreamEvent.completed({"finish_reason": "stop"})])

    async def scenario() -> list[str]:
        app = CayuApp(enable_logging=False)
        app.register_provider(ScriptedModelProvider(turns), default=True)
        app.register_agent(
            AgentSpec(name="reader", model="model"),
            tools=[SearchTextTool(), ListFilesTool(), ReadFileTool()],
        )
        app.register_environment(
            Environment(EnvironmentSpec(name="checkout"), workspace=workspace, runner=runner),
            default=True,
        )
        request = RunRequest(agent_name="reader", messages=[Message.text("user", "Look")])
        events = [event async for event in app.run(request)]
        await app.aclose()
        return [str(event.payload) for event in events if event.type == "tool.call.completed"]

    results = asyncio.run(scenario())
    assert len(results) == len(CALLS)
    for result in results:
        assert "inside.py" in result and "outside.py" not in result and "app/src" not in result


@pytest.mark.parametrize("kind", ["runner", "local", "another runner's"])
def test_a_tool_called_directly_searches_only_a_folder_of_its_own_runner(tmp_path, kind) -> None:
    runner = _checkout(tmp_path)
    workspace = {
        "runner": lambda: RunnerWorkspace(runner, cwd="app"),
        "local": lambda: LocalWorkspace(tmp_path / "app"),
        "another runner's": lambda: RunnerWorkspace(LocalRunner(tmp_path), cwd="app"),
    }[kind]()
    context = ToolContext(session_id="s", runner=runner, workspace=workspace)
    result = asyncio.run(SearchTextTool().run(context, {"pattern": "needle"}))
    assert ("outside.py" in result.content) is (kind == "another runner's")
