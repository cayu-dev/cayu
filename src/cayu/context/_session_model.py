"""Fit an agent's registered context policies to the model one session runs on.

An application builds a ``ModelCompactor`` from its agent's own model when it registers
the agent, before any session has resolved the agent's model slot. A slot can give a
session another model, so the runtime asks here for the policies that session uses. Their
summaries, sizes and execution-profile identity then all follow its model.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import TypeVar

from cayu.agents import AgentSpec
from cayu.context.adaptive import AdaptiveCompactionContextPolicy
from cayu.context.base import (
    CheckpointCompactionContextPolicy,
    ContextCompactor,
    ContextPolicy,
    ModelCompactor,
    PromptCacheCompactor,
    UsageTriggeredContextPolicy,
)
from cayu.providers.base import ModelProvider

_Copied = TypeVar("_Copied")


def session_model_context_policy(
    policy: ContextPolicy,
    *,
    agent: AgentSpec,
    request: AgentSpec,
    provider: ModelProvider | None,
    targets: Mapping[str, str],
) -> ContextPolicy:
    """``policy``, registered with ``agent``, as a request on another model uses it.

    ``request`` is the agent on the request's provider and model, ``provider`` that provider,
    and ``targets`` the model the session has on each provider. A ``ModelCompactor`` that
    names the agent's own model summarizes with its provider's model in ``targets`` instead,
    unless it sets ``pin_model``. A policy budgeted for the agent's own model is budgeted for
    the request's, whichever model summarizes. Only Cayu's
    own policies and compactors are followed, by exact type: what an application's class
    does with the ones it holds is its own. Returns ``policy`` itself when nothing changes,
    and otherwise a copy, so changes to a registered policy still show in its identity.
    """

    from cayu.context.plan import PlanContextPolicy
    from cayu.memory.context import AutomaticRecallContextPolicy

    def follow_compactor(compactor: ContextCompactor) -> ContextCompactor:
        if type(compactor) is ModelCompactor:
            model = targets.get(compactor._provider_snapshot.provider_name, agent.model)
            if compactor.pin_model or compactor.model != agent.model or model == agent.model:
                return compactor
            return _copy_with(compactor, model=model)
        if type(compactor) is PromptCacheCompactor:
            fallback = follow_compactor(compactor._fallback)
            if fallback is not compactor._fallback:
                return _copy_with(compactor, _fallback=fallback)
        return compactor

    def follow(policy: ContextPolicy) -> ContextPolicy:
        if type(policy) is AutomaticRecallContextPolicy or type(policy) is PlanContextPolicy:
            base = follow(policy.base_policy)
            return policy if base is policy.base_policy else _copy_with(policy, base_policy=base)
        if type(policy) is UsageTriggeredContextPolicy:
            base, triggered = follow(policy.base_policy), follow(policy.triggered_policy)
            if base is policy.base_policy and triggered is policy.triggered_policy:
                return policy
            return _copy_with(policy, base_policy=base, triggered_policy=triggered)
        if type(policy) is AdaptiveCompactionContextPolicy:
            compactor = follow_compactor(policy.compactor)
            return policy if compactor is policy.compactor else policy._with_compactor(compactor)
        if type(policy) is CheckpointCompactionContextPolicy:
            return policy._for_session_model(
                follow_compactor(policy.compactor), agent=request, provider=provider
            )
        return policy

    return follow(policy)


def _copy_with(value: _Copied, **attributes: object) -> _Copied:
    copied = copy.copy(value)
    for name, attribute in attributes.items():
        setattr(copied, name, attribute)
    return copied


__all__ = ["session_model_context_policy"]
