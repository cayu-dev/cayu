"""What a model step sends beside its conversation, and how far its limits hold it.

A step builds its request here, and so does what asks about a step that isn't started yet
(``_budget_preview``), so both size the same request.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from cayu._validation import copy_json_value
from cayu.context.structured_output import StructuredOutputSpec, structured_output_spec_payload
from cayu.context.thinking import ThinkingConfig, thinking_config_payload
from cayu.providers.base import ModelProvider, ModelRequest
from cayu.runtime._fork_cap_requests import (
    bound_fork_cap_request,
    bound_reserved_output_request,
    reserved_output_tokens,
)

if TYPE_CHECKING:
    from cayu.agents import AgentSpec
    from cayu.budgets.base import BudgetLimit
    from cayu.providers.hosted import HostedTool


def sent_provider_options(spec: AgentSpec, *, answers_only: bool) -> dict[str, Any]:
    """The agent's provider options as a step sends them.

    A step that can only answer owns its remaining output mechanism. A forced ordinary tool
    (or a blanket prohibition) must not survive the withdrawal of the tools.
    """

    options = copy_json_value(spec.provider_options, "provider_options")
    if type(options) is not dict:
        raise AssertionError("Agent provider options copied as a non-object.")
    if answers_only:
        for protocol_options in options.values():
            if type(protocol_options) is dict:
                protocol_options.pop("tool_choice", None)
                protocol_options.pop("function_call", None)
    return options


def step_request_options(
    spec: AgentSpec,
    provider_options: Mapping[str, Any],
    *,
    environment_metadata: Mapping[str, Any],
    step: int,
    structured_output: StructuredOutputSpec | None,
    thinking: ThinkingConfig | None,
) -> dict[str, Any]:
    """The options of a step's request that don't depend on its messages or tools."""

    options: dict[str, Any] = {
        **provider_options,
        "agent_metadata": deepcopy(spec.metadata),
        "environment_metadata": deepcopy(dict(environment_metadata)),
        "step": step,
        "structured_output": (
            None if structured_output is None else structured_output_spec_payload(structured_output)
        ),
    }
    if thinking is not None:
        options["thinking"] = thinking_config_payload(thinking)
    return options


def step_request_without_messages(
    spec: AgentSpec,
    *,
    model: str,
    structured_output: StructuredOutputSpec | None = None,
    thinking: ThinkingConfig | None = None,
    answers_only: bool = False,
    hosted_tools: tuple[HostedTool, ...] = (),
) -> ModelRequest:
    """The least a step of an agent sends, for a question asked before the step is built.

    The messages, the tools and the environment's metadata are left out, so its size is never
    more than the step's. ``thinking`` replaces the agent's own, as it does in a run. The
    agent's ``hosted_tools`` decide how a request is sized, and a step that can only answer
    sends none.
    """

    return ModelRequest(
        model=model,
        messages=[],
        hosted_tools=() if answers_only else hosted_tools,
        options=step_request_options(
            spec,
            sent_provider_options(spec, answers_only=answers_only),
            environment_metadata={},
            step=1,
            structured_output=structured_output,
            thinking=spec.thinking if thinking is None else thinking,
        ),
    )


def held_step_request(
    request: ModelRequest,
    provider: ModelProvider,
    limits: Iterable[BudgetLimit],
    max_output_tokens: int | None = None,
    *,
    counted: tuple[int, int] | None = None,
) -> ModelRequest:
    """``request`` held to what ``limits`` reserve for a step, as it is sent and sized.

    A fork's or session's cap lowers the output and refuses input it may not hold. Then the
    output is held to the fewest tokens any reservation funds, or ``max_output_tokens`` when
    the step's other reservations fund fewer. A request that can't be held raises.
    """

    limits = tuple(limits)
    request = bound_fork_cap_request(request, provider, limits, counted=counted)
    funded = reserved_output_tokens(limit.reservation for limit in limits)
    if max_output_tokens is not None and max_output_tokens > 0:
        funded = max_output_tokens if funded is None else min(funded, max_output_tokens)
    return bound_reserved_output_request(request, provider, funded)
