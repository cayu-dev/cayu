"""Files for the optional convention-project portable evaluation."""

from __future__ import annotations

from cayu.cli._ruff_layout import string_literal, wrap_long_constants


def portable_files(agent: str, tool: str, *, knowledge: bool) -> dict[str, str]:
    scope_import = "from knowledge.retrieval import build_knowledge_scope\n" if knowledge else ""
    scope = "build_knowledge_scope()" if knowledge else "None"
    binding = f'''"""Single-turn evaluation binding. No production entry point imports this module."""

from pathlib import Path

from cayu.evals.portable import PortableAdapter

from agents.registration import register_agents
from configuration import configured_provider
{scope_import}
REQUIRED_TOOL = {string_literal(tool)}


_adapter = PortableAdapter(
    agent_name={string_literal(agent)},
    answer_tool=REQUIRED_TOOL,
    binding=Path(__file__),
    register=lambda app, provider: register_agents(app, provider_override=provider),
    provider_factory=configured_provider,
    knowledge_scope={scope},
)

adapter_revision = _adapter.adapter_revision
recordable_tools = _adapter.recordable_tools
run_portable_question = _adapter.run_portable_question
project_portable_evidence = _adapter.project_portable_evidence
'''
    return {
        "evals/portable.py": wrap_long_constants(binding),
        "tests/test_portable_adapter.py": _TEST,
    }


_TEST = '''"""Exercise the portable answer path without a model or a real submission."""

import asyncio

from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent

from evals import portable


def test_portable_answer():
    name = portable.REQUIRED_TOOL
    assert name in portable.recordable_tools()
    assert portable.adapter_revision().startswith("sha256:")

    def respond(request):
        if len(provider.requests) > 1:
            raise AssertionError("Supply a valid example for the answer tool schema.")
        schema = next(
            tool["input_schema"] for tool in request.tools if tool["name"] == name
        )
        # For structured arguments, replace this example with one valid submission.
        arguments = {key: "example" for key in schema.get("required", ())}
        return [
            ModelStreamEvent.tool_call(name=name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    provider = ScriptedModelProvider(response_factory=respond)

    async def check():
        app, trajectory = await portable.run_portable_question(
            "example-trial", "Give one example.", provider=provider
        )
        try:
            view = portable.project_portable_evidence(app, trajectory)
            assert view.root_status == "completed"
            assert len(provider.requests) == 1
            (call,) = view.tool_calls
            assert call.tool_name == name and call.arguments.state == "available"
        finally:
            await app.aclose()

    asyncio.run(check())
'''
