"""A generated project's tool-result projection keeps results whole without a store.

`policies/context.py` externalizes oversized tool results through the environment's
artifact store. An agent that has no artifact store, such as a slice registered
with no environment, gets its results exactly as with no projection policy.
"""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import Iterator
from pathlib import Path

import pytest

from cayu import AgentSpec, Message, RunRequest
from cayu.cli import main
from cayu.cli.project import project_context
from cayu.environments import NO_ENVIRONMENT
from cayu.events import EventType
from cayu.providers import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.tools import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.result_projection import (
    DEFAULT_TOOL_RESULT_MAX_INLINE_BYTES,
    MAX_PROJECTED_TOOL_RESULT_CONTENT_BYTES,
)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    parent = tmp_path_factory.mktemp("context-defaults")
    assert main(["new", "context-app", "--dir", str(parent)]) == 0
    root = parent / "context-app"
    with project_context(root):
        yield root


class _EvidenceTool(Tool):
    spec = ToolSpec(
        name="collect_evidence",
        description="Return one large evidence report.",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        effect=ToolEffect.NONE,
    )

    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx, args
        return ToolResult(content="evidence:" + "x" * self.size)


class _OneToolCallProvider(ModelProvider):
    name = "one-tool-call"
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests.one-tool-call-provider",
        behavior_version="1",
        implementation_version="1",
    )

    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest):
        self.requests.append(request)
        if len(self.requests) == 1:
            yield ModelStreamEvent.tool_call(id="call-1", name="collect_evidence", arguments={})
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


@pytest.mark.parametrize(
    "size",
    [
        # Over the default inline threshold, so a store-backed call would externalize it.
        DEFAULT_TOOL_RESULT_MAX_INLINE_BYTES + 1,
        # Over the ceiling a real projection may publish.
        MAX_PROJECTED_TOOL_RESULT_CONTENT_BYTES + 1,
        3 * MAX_PROJECTED_TOOL_RESULT_CONTENT_BYTES,
    ],
)
def test_generated_projection_keeps_results_of_an_agent_without_environment(
    project: Path, size: int
) -> None:
    del project
    build_app = importlib.import_module("app").build_app
    provider = _OneToolCallProvider()
    app = build_app(provider=provider, session_store=InMemorySessionStore())
    assert app.describe().runtime.tool_result_projection_policy is not None
    # Like a slice from `cayu generate slice`: registered with no environment,
    # so no artifact store is reachable for its tool calls.
    app.register_agent(
        AgentSpec(
            name="specialist",
            model="fake-model",
            provider_name=provider.name,
            workflow_tool_names=("collect_evidence",),
        ),
        tools=[_EvidenceTool(size)],
        environment_name=NO_ENVIRONMENT,
    )

    async def run() -> list:
        return [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="specialist",
                    session_id="no-store",
                    messages=[Message.text("user", "Collect the evidence.")],
                    max_steps=4,
                )
            )
        ]

    events = asyncio.run(run())

    assert events[-1].type == EventType.SESSION_COMPLETED
    tool_messages = [
        message for message in provider.requests[-1].messages if message.role == "tool"
    ]
    # Exactly what the model gets when no projection policy is configured.
    assert tool_messages[0].content[0].content == "evidence:" + "x" * size
