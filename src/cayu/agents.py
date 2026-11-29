"""Agent specifications and authoring contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cayu._validation import (
    copy_durable_json_object,
    copy_durable_metadata,
    require_durable_clean_nonblank,
    require_durable_text,
)
from cayu.context.thinking import ThinkingConfig
from cayu.events import Event
from cayu.messages import Message
from cayu.session_metadata import validate_description
from cayu.tools.base import Tool


class AgentAuthoringState(StrEnum):
    """Explicit application-authoring state carried by an agent specification."""

    UNFINISHED_GENERATED_TRACER_BULLET = "unfinished_generated_tracer_bullet"


class AgentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str
    model: str
    # Registered provider this agent should run on. Falls back to the app's
    # default provider when unset; an explicit RunRequest.target overrides both.
    provider_name: str | None = None
    system_prompt: str | None = None
    # Exact registered tool names used by the agent's machine-checkable workflow.
    # Cayu checks these names against this agent's manifest without parsing prose.
    # The check is static: nothing makes the model call them. RequireFinalTool and
    # RequirePlanDone are the runtime checks.
    workflow_tool_names: tuple[str, ...] = ()
    # Advisory authoring state only. It never changes runtime execution.
    authoring_state: AgentAuthoringState | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    provider_options: dict[str, Any] = Field(default_factory=dict)
    thinking: ThinkingConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_registration_kwargs(cls, data: Any) -> Any:
        # tools/tool_policy belong to CayuApp.register_agent, not AgentSpec.
        if isinstance(data, dict):
            if "instructions" in data:
                raise ValueError(
                    "AgentSpec does not accept `instructions`; did you mean `system_prompt`?"
                )
            misplaced = sorted({"tools", "tool_policy"} & set(data))
            if misplaced:
                names = ", ".join(misplaced)
                raise ValueError(
                    f"AgentSpec does not accept {names}; pass it to "
                    f"register_agent(spec, {misplaced[0]}=...), not AgentSpec(...)."
                )
        return data

    @field_validator("metadata", "provider_options", mode="before")
    @classmethod
    def copy_json_mapping(cls, value: dict[str, Any], info) -> dict[str, Any]:
        if info.field_name == "metadata":
            return validate_description(copy_durable_metadata(value, "metadata"))
        return copy_durable_json_object(value, info.field_name)

    @field_validator("name", "model")
    @classmethod
    def validate_nonblank_fields(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("provider_name")
    @classmethod
    def validate_optional_provider_name(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("system_prompt")
    @classmethod
    def validate_optional_system_prompt(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_durable_text(value, info.field_name)

    @field_validator("workflow_tool_names")
    @classmethod
    def validate_workflow_tool_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        validated = tuple(
            require_durable_clean_nonblank(name, f"workflow_tool_names[{index}]")
            for index, name in enumerate(value)
        )
        if len(validated) != len(set(validated)):
            raise ValueError("workflow_tool_names must be unique.")
        return validated


class Agent(ABC):
    """Base contract for agents.

    Concrete implementations will turn messages into an event stream, using
    providers, tools, memory, and runtime services.
    """

    spec: AgentSpec
    tools: list[Tool]

    @abstractmethod
    def run(self, messages: list[Message]) -> AsyncIterator[Event]:
        """Run the agent and return a stream of structured events.

        Declared non-async on purpose: implementations are expected to be
        async generators (``async def run(...): yield ...``), which are plain
        callables returning an ``AsyncIterator``. Keeping the abstract method
        non-async gives every implementation the same calling convention —
        ``async for event in agent.run(messages)`` — instead of some callers
        needing ``await agent.run(...)`` first.
        """


def copy_agent_spec(spec: AgentSpec) -> AgentSpec:
    """Validate and detach one already-constructed agent specification."""

    if type(spec) is not AgentSpec:
        raise TypeError("Agent specification copy requires an AgentSpec.")
    validate_description(copy_durable_metadata(spec.metadata))
    return AgentSpec.model_validate(spec.model_dump(mode="python", warnings=False))
