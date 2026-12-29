"""CayuApp's registration entrances: agents, providers, environments and outside fork controllers.

``CayuApp`` inherits these; they live here so the application module stays within its size
limit.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from cayu._application_registration import _registration_site
from cayu.fork_controllers import fork_controller_access
from cayu.knowledge.scopes import AgentKnowledgeScope, copy_agent_knowledge_scope
from cayu.sessions.memory import InMemorySessionStore
from cayu.tasks import session_wakes as _session_wakes
from cayu.tools.base import Tool
from cayu.tools.policy import ApprovalFloorToolPolicy, ToolPolicy

if TYPE_CHECKING:
    from cayu.agents import AgentSpec
    from cayu.applications import CayuApp
    from cayu.artifacts import ArtifactStore
    from cayu.context.base import ContextPolicy
    from cayu.environments.admission import ExecutionRequirements
    from cayu.environments.base import Environment, EnvironmentSpec, NoEnvironment
    from cayu.environments.factory import EnvironmentFactory
    from cayu.fork_controllers import ForkCapPricing, ForkController, ForkControllerAccess
    from cayu.managed_settings import ManagedSetting
    from cayu.mcp.tools import McpToolset
    from cayu.observability.hooks import RuntimeHook
    from cayu.providers.base import ModelProvider
    from cayu.providers.hosted import HostedTool
    from cayu.runtime import _runtime_records as runtime_records
    from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
    from cayu.runtime.loop_policies import LoopPolicy
    from cayu.runtime.tool_effects import ToolEffectReconciliationRegistration
    from cayu.sessions.child_context import ChildSessionContextContributor
    from cayu.tools.discovery import ToolDiscoveryMode
    from cayu.tools.exposure import ToolExposureMode, ToolExposurePolicy
    from cayu.tools.targeted_projection import TargetedToolMode

logger = logging.getLogger(__name__)


def _warn_undeclared_execution_identities(
    app: CayuApp,
    *,
    registered_agent: runtime_records.RegisteredAgentState | None = None,
    registered_provider: runtime_records.RegisteredProvider | None = None,
    registered_environment: runtime_records.RegisteredEnvironment | None = None,
    runtime_hooks: tuple[runtime_records.RegisteredRuntimeHook, ...] = (),
    loop_policies: tuple[Any, ...] = (),
    loop_policy_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...] = (),
) -> None:
    if isinstance(app.session_store, InMemorySessionStore):
        return
    from cayu.runtime._execution_profile_admission import _undeclared_execution_identity_entries
    from cayu.runtime._execution_profile_continuation import _runtime_version

    entries = _undeclared_execution_identity_entries(
        registered_agent=registered_agent,
        registered_provider=registered_provider,
        registered_environment=registered_environment,
        runtime_hooks=runtime_hooks,
        loop_policies=loop_policies,
        loop_policy_identities=loop_policy_identities,
        runtime_version=_runtime_version(),
        process_identity=app._execution_profile_process_identity,
        redactor=app._secret_redactor,
    )
    if not entries:
        return
    warned = app._warned_undeclared_execution_identities
    for component, _scope, dedup_key in entries:
        if dedup_key in warned:
            continue
        warned.add(dedup_key)
        logger.warning(
            "%s has no stable execution_profile_identity; another process cannot resume, "
            "approve, or recover sessions that use it. Declare execution_profile_identity="
            "ExecutionProfileBehaviorIdentity(name=..., behavior_version=..., "
            "implementation_version=...) on this component.",
            component,
        )


def _require_servable(app: CayuApp, tool: Tool) -> None:
    _session_wakes._require_servable_pause(app, tool)
    # A wait for knowledge review reads reviews only the app's own checks seal.
    checks = getattr(tool, "knowledge_review_checks", None)
    if checks is not None and checks is not app.knowledge_checks:
        raise ValueError(
            f"Tool {tool.spec.name!r} must be built with the application's knowledge_checks."
        )


class RegistrationEntrances:
    """Registering an application's agents and providers."""

    def register_agent(
        self: CayuApp,
        spec: AgentSpec,
        *,
        tools: Iterable[Tool] | None = None,
        proposal_tools: Iterable[Tool] | None = None,
        tool_effect_reconcilers: Mapping[str, ToolEffectReconciliationRegistration] | None = None,
        mcp_toolsets: Iterable[McpToolset] | None = None,
        hosted_tools: Iterable[HostedTool] | None = None,
        context_policy: ContextPolicy | None = None,
        context_overflow_policy: ContextPolicy | None = None,
        child_session_context: ChildSessionContextContributor | None = None,
        tool_exposure_policy: ToolExposurePolicy | None = None,
        tool_exposure_mode: ToolExposureMode | str | None = None,
        targeted_tool_mode: TargetedToolMode | str | None = None,
        tool_discovery_mode: ToolDiscoveryMode | str | None = None,
        tool_policy: ToolPolicy | None = None,
        runtime_hooks: Iterable[RuntimeHook] | None = None,
        loop_policies: Iterable[LoopPolicy] | None = None,
        execution_requirements: ExecutionRequirements | None = None,
        environment_name: str | NoEnvironment | None = None,
        settings: Iterable[ManagedSetting] | None = None,
        model_slot: str | None = None,
        knowledge_scope: AgentKnowledgeScope | None = None,
    ) -> AgentSpec:
        if knowledge_scope is not None:
            knowledge_scope = copy_agent_knowledge_scope(knowledge_scope)
            if self.knowledge_access_scope is not None:
                knowledge_scope.require_within(
                    self.knowledge_access_scope, owner=f"Agent {spec.name!r}"
                )
        spec, declared = self._agent_managed_settings(
            spec, settings, default_thinking=self._config.run.thinking
        )
        tools, proposal_tools, kits = self._toolkit_slots(tools, proposal_tools)
        tool_policy = _with_approval_floor(tool_policy, tools, proposal_tools)
        connections = {*self._connection_slot_declarations, *kits}
        slot, setting_slot = self._agent_model_slot(spec, model_slot, declared, connections)
        registered = self._agent_registry.register_agent(
            spec,
            default_thinking=self._config.run.thinking,
            default_thinking_source=self._config_sources["run.thinking"],
            registration_site=_registration_site(),
            tools=tools,
            proposal_tools=proposal_tools,
            pause_check=partial(_require_servable, self),
            tool_effect_reconcilers=tool_effect_reconcilers,
            mcp_toolsets=mcp_toolsets,
            hosted_tools=hosted_tools,
            context_policy=context_policy,
            context_overflow_policy=context_overflow_policy,
            child_session_context=child_session_context,
            tool_exposure_policy=tool_exposure_policy,
            tool_exposure_mode=tool_exposure_mode,
            targeted_tool_mode=targeted_tool_mode,
            tool_discovery_mode=tool_discovery_mode,
            tool_policy=tool_policy,
            runtime_hooks=runtime_hooks,
            loop_policies=loop_policies,
            execution_requirements=execution_requirements,
            environment_name=environment_name,
            model_slot=slot,
            knowledge_scope=knowledge_scope,
        )
        self._add_managed_settings(declared)
        registered_tools = [*(tools or ()), *(proposal_tools or ())]
        self._add_agent_slots(registered.name, setting_slot, kits, registered_tools)
        _warn_undeclared_execution_identities(
            self,
            registered_agent=self._agent_registry.registrations[registered.name],
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            loop_policy_identities=self._loop_policy_execution_profile_identities,
        )
        return registered

    def enroll_fork_controller(
        self: CayuApp, controller: ForkController, *, cap_pricing: ForkCapPricing | None = None
    ) -> None:
        """Let one outside controller fork the named agents with its own overlay.

        ``cap_pricing`` is optional: an async callable returning the price book
        for the controller's per-fork cap and total, awaited before each model
        step of its forks, such as ``gateway_fork_cap_pricing(...)`` for live
        Cayu Gateway prices. Without it the caps keep their own price book.
        """
        self._agent_registry.enroll_fork_controller(
            controller, budget_ledger=self.budget_ledger, cap_pricing=cap_pricing
        )

    def fork_controller_access(self: CayuApp, subject: str) -> ForkControllerAccess:
        """Return the overlay entrance for a subject the host already authenticated."""
        return fork_controller_access(self, subject, self._agent_registry.fork_controllers)

    def register_provider(
        self: CayuApp,
        provider: ModelProvider,
        *,
        default: bool = False,
        model_patterns: Iterable[str] | None = None,
        settings: Iterable[ManagedSetting] | None = None,
    ) -> ModelProvider:
        declared = self._part_managed_settings(settings, part="provider", name=provider.name)
        registered = self._provider_registry.register(
            provider,
            default=default,
            model_patterns=model_patterns,
            registration_site=_registration_site(),
        )
        self._add_managed_settings(declared)
        _warn_undeclared_execution_identities(
            self,
            registered_provider=self._provider_registry.registrations[registered.name],
        )
        return registered

    def register_environment(
        self: CayuApp,
        environment: Environment,
        *,
        default: bool = False,
    ) -> Environment:
        registered = self._environment_registry.register(
            environment, default=default, registration_site=_registration_site()
        )
        _warn_undeclared_execution_identities(
            self,
            registered_environment=self._environment_registry.registrations[environment.spec.name],
        )
        return registered

    def register_environment_factory(
        self: CayuApp,
        spec: EnvironmentSpec,
        factory: EnvironmentFactory,
        *,
        artifact_store: ArtifactStore | None = None,
        default: bool = False,
        settings: Iterable[ManagedSetting] | None = None,
        allocation_scope: str = "session",
    ) -> EnvironmentFactory:
        declared = self._part_managed_settings(settings, part="environment", name=spec.name)
        registered = self._environment_registry.register_factory(
            spec,
            factory,
            artifact_store=artifact_store,
            default=default,
            registration_site=_registration_site(),
            allocation_scope=allocation_scope,
        )
        self._add_managed_settings(declared)
        _warn_undeclared_execution_identities(
            self,
            registered_environment=self._environment_registry.registrations[spec.name],
        )
        return registered


def _with_approval_floor(
    tool_policy: ToolPolicy | None, *groups: Iterable[Tool] | None
) -> ToolPolicy | None:
    """``tool_policy`` under the approvals the tools ask for themselves (``Tool.approval_reason``),
    as an ``ApprovalFloorToolPolicy``; as given when none asks, or when it isn't a policy, for
    the registry to refuse."""

    reasons: dict[str, str | Callable[[Mapping[str, Any]], str]] = {}
    for group in groups:
        for tool in group if isinstance(group, list) else ():
            reason = getattr(tool, "approval_reason", None) if isinstance(tool, Tool) else None
            if reason is None:
                continue
            if not isinstance(reason, str) and not callable(reason):
                raise TypeError(
                    f"Tool {tool.name!r}'s approval_reason is neither a string nor a function."
                )
            reasons[tool.name] = reason
    if not reasons or not (tool_policy is None or isinstance(tool_policy, ToolPolicy)):
        return tool_policy
    return ApprovalFloorToolPolicy(reasons, tool_policy)
