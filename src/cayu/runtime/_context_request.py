"""The one place the runtime builds a ``ContextRequest``.

Every entrance (model steps, overflow recovery, explicit compaction) passes the
provider that will serve the request, so the policy always sees the output cap
and catalog key that provider reports.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cayu.agents import AgentSpec
from cayu.context.base import ContextRequest
from cayu.context.thinking import thinking_config_payload
from cayu.providers.base import ModelProvider
from cayu.runtime._request_controls import output_token_cap


def agent_request_options(agent: AgentSpec) -> dict[str, Any]:
    """The request options that decide an agent's output cap: its provider options and thinking."""

    options: dict[str, Any] = dict(agent.provider_options)
    if agent.thinking is not None:
        options["thinking"] = thinking_config_payload(agent.thinking)
    return options


def runtime_context_request(
    *,
    provider: ModelProvider | None,
    request_options: Mapping[str, Any],
    agent: AgentSpec,
    **fields: Any,
) -> ContextRequest:
    """Build a context request carrying ``provider``'s cap and catalog key.

    ``request_options`` are the options the provider request will carry; only
    the fields the adapter reads for its output cap matter. ``provider`` is
    ``None`` only where no provider is registered for the session.
    """

    return ContextRequest(
        agent=agent,
        max_output_tokens=(
            None
            if provider is None
            else output_token_cap(provider, model=agent.model, options=dict(request_options))
        ),
        billing_provider_name=None if provider is None else provider.billing_provider_name,
        **fields,
    )
