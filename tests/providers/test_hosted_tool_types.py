"""Provider-hosted tools are typed by the provider that runs them."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

import pytest
from pydantic import Field, ValidationError

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.evals import ScriptedModelProvider
from cayu.providers import (
    HostedTool,
    HostedToolCapabilityError,
    ModelRequest,
    ModelStreamEvent,
    OpenAIProvider,
    OpenAIWebSearch,
)
from cayu.runtime import AppManifest


class ExampleSearch(HostedTool):
    """A hosted tool of a provider Cayu does not ship."""

    type: Literal["example_search"] = "example_search"
    max_uses: int = 3


class ExampleProvider(ScriptedModelProvider):
    """A custom adapter that can send its own hosted tool."""

    def preflight_hosted_tools(
        self, *, model: str, hosted_tools: tuple[HostedTool, ...], options: dict[str, Any]
    ) -> None:
        if any(type(tool) is not ExampleSearch for tool in hosted_tools):
            raise HostedToolCapabilityError("This provider runs only ExampleSearch.")


def _run(provider: ScriptedModelProvider, tool: HostedTool) -> CayuApp:
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="researcher", model="m"), hosted_tools=[tool])

    async def run() -> None:
        request = RunRequest(agent_name="researcher", messages=[Message.text("user", "Hi")])
        async for _ in app.run(request):
            pass

    asyncio.run(run())
    return app


def _answer(request: ModelRequest) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta("ok"),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def test_a_custom_provider_receives_its_own_hosted_tool() -> None:
    provider = ExampleProvider(response_factory=_answer, name="example")
    app = _run(provider, ExampleSearch(max_uses=5))
    [request] = provider.requests
    assert request.hosted_tools == (ExampleSearch(max_uses=5),)
    assert request.model_dump(mode="json")["hosted_tools"] == [
        {"type": "example_search", "max_uses": 5}
    ]
    [manifest] = app.describe().agents[0].hosted_tools
    assert (manifest.type, manifest.settings) == ("example_search", {"max_uses": 5})


@pytest.mark.parametrize("tool", [ExampleSearch(), OpenAIWebSearch()])
def test_a_provider_without_hosted_tools_refuses_every_type(tool: HostedTool) -> None:
    provider = ScriptedModelProvider(response_factory=_answer, name="scripted")
    with pytest.raises(HostedToolCapabilityError, match=tool.type):
        _run(provider, tool)
    assert provider.requests == []


def test_openai_refuses_another_providers_tool() -> None:
    provider = OpenAIProvider(api_key="test-key")
    with pytest.raises(HostedToolCapabilityError, match="only the OpenAIWebSearch"):
        provider.preflight_hosted_tools(
            model="gpt-6-luna", hosted_tools=(ExampleSearch(),), options={}
        )


def test_a_hosted_tool_needs_its_providers_type_and_only_one_fits() -> None:
    messages = [Message.text("user", "Hi")]
    with pytest.raises(TypeError, match="provider's HostedTool type"):
        ModelRequest(
            model="m", messages=messages, hosted_tools=(HostedTool(type="example_search"),)
        )
    with pytest.raises(ValueError, match="only one hosted tool"):
        ModelRequest(
            model="m", messages=messages, hosted_tools=(ExampleSearch(), OpenAIWebSearch())
        )
    with pytest.raises(ValueError, match="lowercase name"):
        HostedTool(type="Example Search")


@pytest.mark.parametrize("schema_version", ["18", "19"])
def test_an_older_manifest_loads_unless_it_lists_a_hosted_tool(schema_version: str) -> None:
    app = CayuApp(enable_logging=False)
    app.register_agent(AgentSpec(name="plain", model="m"))
    recorded = app.describe().model_dump(mode="json")
    assert recorded["schema_version"] == "20"
    older = {**recorded, "schema_version": schema_version}
    assert AppManifest.model_validate(older).schema_version == schema_version

    # How schema 19 listed the tool: its settings beside its type.
    settings = OpenAIWebSearch().model_dump(mode="json")
    [agent] = older["agents"]
    with pytest.raises(ValidationError, match="record it again"):
        AppManifest.model_validate({**older, "agents": [{**agent, "hosted_tools": [settings]}]})


def test_a_hosted_tool_may_name_its_settings_by_alias() -> None:
    class AliasedSearch(HostedTool):
        type: Literal["aliased_search"] = "aliased_search"
        max_uses: int = Field(default=3, alias="maxUses")

    request = ModelRequest(
        model="m",
        messages=[Message.text("user", "Hi")],
        hosted_tools=(AliasedSearch(maxUses=5),),
    )
    [copied] = request.hosted_tools
    assert isinstance(copied, AliasedSearch) and copied.max_uses == 5


def test_a_scripted_provider_records_the_session_and_step_of_each_request() -> None:
    provider = ExampleProvider(response_factory=_answer, name="example")
    _run(provider, ExampleSearch())
    [request] = provider.requests
    assert request.session_key is not None and request.step_key is not None
