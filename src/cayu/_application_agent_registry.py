"""Agent registration, lookup and atomic MCP catalogue publication."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import replace
from datetime import datetime
from itertools import islice
from types import MappingProxyType
from typing import TYPE_CHECKING

from cayu._application_environment_registry import ApplicationEnvironmentRegistry
from cayu._application_registration import (
    _copy_registered_tool,
    _registered_tool_descriptor,
    _snapshot_context_behavior_execution_profile_identities,
    _validate_agent_spec,
    _validate_registered_tool,
    _validate_runtime_hooks,
)
from cayu._knowledge_tool_supply import (
    agent_knowledge_supply,
    is_knowledge_tool,
    knowledge_store_unavailable_message,
)
from cayu._request_refusals import missing_here
from cayu._validation import require_clean_nonblank
from cayu.agents import AgentSpec
from cayu.budgets.base import BudgetLedger, InMemoryBudgetLedger, _EffectiveBudgetLimit
from cayu.budgets.pricing import PriceBook
from cayu.configuration import CayuConfigSource
from cayu.context.base import ContextPolicy, DefaultContextPolicy
from cayu.context.thinking import ThinkingConfig
from cayu.environments.admission import ExecutionRequirements
from cayu.environments.base import NO_ENVIRONMENT, NoEnvironment
from cayu.fork_controllers import (
    ForkCapPricing,
    ForkController,
    ForkControllerDenied,
    fork_controller_tool_call_limits,
    fork_lineage_budget_limits,
    priced_fork_controller,
)
from cayu.knowledge.scopes import AgentKnowledgeScope, copy_agent_knowledge_scope
from cayu.mcp.tools import (
    McpToolAdapter,
    McpToolset,
    McpToolsetRefreshBlocked,
    McpToolsetRefreshResult,
    McpToolsetUnavailable,
    mcp_toolset_manifest_diff,
)
from cayu.observability.hooks import RuntimeHook
from cayu.providers.hosted import HostedTool, copy_hosted_tool
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._execution_profile_identity_validation import (
    copy_secret_free_execution_profile_behavior_identity,
)
from cayu.runtime._tool_effect_reconciliation import register_tool_effect_reconciler
from cayu.runtime._workspace_observation_keyring import require_workspace_observation_keyring
from cayu.runtime.application_lifecycle import (
    ApplicationAdmission,
    ApplicationAdmissionsSealed,
    _admitted_entrance,
)
from cayu.runtime.loop_policies import LoopPolicy, validate_loop_policies
from cayu.runtime.mcp_manifest_policy import McpManifestPolicy, McpManifestPolicyAction
from cayu.runtime.tool_effects import ToolEffectReconciliationRegistration
from cayu.sessions.child_context import ChildSessionContextContributor
from cayu.sessions.fork_overlays import (
    FORK_CONTROLLER_AGENT_SEPARATOR,
    carries_fork_overlay,
    fork_controller_agent_name,
    fork_overlay_record_from_metadata,
)
from cayu.sessions.records import Session
from cayu.sessions.store import SessionStore
from cayu.tools._terminal_bounds import (
    UNBOUNDED_TOOL_ADVICE,
    application_tool_declares_no_bound,
)
from cayu.tools.base import Tool, ToolEffect
from cayu.tools.catalogue import ToolExecutionContract, build_tool_catalog_snapshot
from cayu.tools.discovery import (
    TOOL_DISCOVERY_ONLY_PROFILE_ID,
    SearchToolsTool,
    ToolDiscoveryMode,
    copy_tool_discovery_mode,
)
from cayu.tools.exposure import (
    ALL_REGISTERED_TOOLS_PROFILE_ID,
    AllRegisteredToolsExposurePolicy,
    RegisteredToolCapability,
    ResolvedToolExposure,
    StaticToolExposurePolicy,
    ToolExposureMode,
    ToolExposurePolicy,
    copy_tool_exposure_mode,
)
from cayu.tools.policy import AllowAllToolPolicy, ToolPolicy
from cayu.tools.targeted_projection import TargetedToolMode, copy_targeted_tool_mode
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.standing import StandingScope
    from cayu.standing_deployment import StandingDeployment

logger = logging.getLogger(__name__)


def _session_store_survives_restart(store: SessionStore) -> bool:
    """Whether a session store keeps sessions after its process ends.

    The in-memory store and SQLite's ``:memory:`` database do not; every other
    store, including third-party ones, is treated as durable.
    """

    from cayu.sessions.memory import InMemorySessionStore
    from cayu.storage.sqlite import SQLiteSessionStore

    if isinstance(store, InMemorySessionStore):
        return False
    return not (isinstance(store, SQLiteSessionStore) and str(store.path) == ":memory:")


#: Why a controller's own fork may not run: its agent is no longer enrolled for the controller.
_FORK_AGENT_NOT_ENROLLED = (
    "This fork's agent is no longer among its controller's enrolled agents, so the fork "
    "cannot run. Ask the host to enroll the agent for the controller again, then resume "
    "the fork, or leave the fork closed."
)


class ApplicationAgentRegistry:
    """Own admitted agent declarations and atomic publication of MCP catalogues.

    The caller admits toolset use and explicit refreshes through the supplied
    admission gate, then seals it before releasing MCP ownership. Notification
    refreshes use that gate by default; ``notification_refresh`` can route them
    through the caller's admitted entrance instead.
    """

    def __init__(
        self,
        *,
        session_store: SessionStore,
        secret_redactor: SecretRedactor,
        tool_timeout_seconds: float | None,
        mcp_manifest_policy: McpManifestPolicy | None,
        admission: ApplicationAdmission,
        notification_refresh: Callable[[int], Awaitable[None]] | None = None,
        environment_registry: ApplicationEnvironmentRegistry | None = None,
    ) -> None:
        self._admission = admission
        # Workspace tools are checked against environments in both registration
        # orders: this registry checks new agents, the linked one new environments.
        self._environment_registry = environment_registry
        if environment_registry is not None:
            environment_registry.link_agent_registrations(lambda: self._agents)
        self._static_mcp_toolsets: dict[int, McpToolset] = {}
        self._released_mcp_refreshes: set[asyncio.Task[None]] = set()
        self._session_store = session_store
        self._secret_redactor = secret_redactor
        self._tool_timeout_seconds = tool_timeout_seconds
        self._mcp_manifest_policy = mcp_manifest_policy
        self._agents: dict[str, runtime_records.RegisteredAgentState] = {}
        # Raised by every change of the registered agents and their tools.
        self.revision = 0
        self.standing_defaults: dict[tuple[str, StandingScope], StandingDeployment] = {}
        self.standing_registrations: dict[tuple[str, StandingScope], StandingDeployment | None] = {}
        self._agent_thinking_sources: dict[str, CayuConfigSource] = {}
        self._unbounded_tools_reported: set[str] = set()
        self._mcp_refresh_owner = object()
        self._mcp_publication_lock = asyncio.Lock()
        self._refreshable_mcp_toolsets: dict[int, McpToolset] = {}
        self._fork_controllers: dict[str, ForkController] = {}
        # Enrolled controllers whose caps a hook prices, and each one as last
        # priced with the book that priced it.
        self._fork_cap_pricing: dict[str, ForkCapPricing] = {}
        self._priced_fork_controllers: dict[str, tuple[PriceBook, ForkController]] = {}
        # Each controller's allowance for each agent, with the objects it was computed for.
        self._fork_allowances: dict[
            tuple[str, str],
            tuple[ForkController, runtime_records.RegisteredAgentState, frozenset[str]],
        ] = {}
        self._notification_refresh = (
            self._refresh_after_notification
            if notification_refresh is None
            else notification_refresh
        )

    async def release_mcp_toolsets(self, timeout_s: float) -> bool:
        """Hand caller-owned MCP toolsets back so another app can own them.

        Releasing refresh ownership removes this app's notification handler and
        cancels its pending notification refresh; a refresh already running is
        an admitted operation that shutdown waited for.
        """

        # A running operation still relies on this app's list-changed fence;
        # releasing it then would let that operation dispatch stale tools.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while self._admission.in_flight:
            remaining = deadline - loop.time()
            if remaining <= 0 or not await self._admission.wait_idle(remaining):
                return False
        # No await from the check above to the release below.
        for toolset in self._refreshable_mcp_toolsets.values():
            task = toolset._refresh_source.release_refresh_owner(self._mcp_refresh_owner)
            if task is not None:
                self._released_mcp_refreshes.add(task)
                task.add_done_callback(self._released_mcp_refreshes.discard)
        for toolset in self._static_mcp_toolsets.values():
            toolset._refresh_source.release_static_owner(self._mcp_refresh_owner)
        if not self._released_mcp_refreshes:
            return True
        _done, pending = await asyncio.wait(
            set(self._released_mcp_refreshes), timeout=max(0.0, deadline - loop.time())
        )
        return not pending

    @property
    def mcp_refreshes_pending(self) -> bool:
        return bool(self._released_mcp_refreshes)

    @property
    def registrations(self) -> Mapping[str, runtime_records.RegisteredAgentState]:
        """Read the current publication; refresh atomically replaces its map."""
        return MappingProxyType(self._agents)

    def thinking_source(self, agent_name: str) -> CayuConfigSource:
        return self._agent_thinking_sources[agent_name]

    def current_mcp_toolset(self, source_key: int) -> McpToolset | None:
        return self._refreshable_mcp_toolsets.get(source_key)

    def replace_for_replay(
        self, registrations: dict[str, runtime_records.RegisteredAgentState]
    ) -> None:
        """Install isolated replay declarations without claiming live MCP sources."""
        self._agents = registrations
        self.revision += 1

    @_admitted_entrance
    async def _refresh_after_notification(self, source_key: int) -> None:
        if self._admission.sealed:
            raise ApplicationAdmissionsSealed("The application is shutting down.")
        current = self.current_mcp_toolset(source_key)
        if current is not None:
            await self.refresh_mcp_toolset(current)

    def register_agent(
        self,
        spec: AgentSpec,
        *,
        default_thinking: ThinkingConfig | None = None,
        default_thinking_source: CayuConfigSource = "framework",
        registration_site: tuple[str | None, str | None] = (None, None),
        tools: Iterable[Tool] | None = None,
        proposal_tools: Iterable[Tool] | None = None,
        pause_check: Callable[[Tool], None] | None = None,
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
        model_slot: str | None = None,
        knowledge_scope: AgentKnowledgeScope | None = None,
    ) -> AgentSpec:
        if type(spec) is not AgentSpec:
            raise TypeError("Agent registration requires an AgentSpec.")
        stored_spec = _validate_agent_spec(spec)
        if FORK_CONTROLLER_AGENT_SEPARATOR in stored_spec.name:
            # Reserved for fork-controller bodies, which enrollment registers itself.
            raise ValueError(
                f"Agent names cannot contain {FORK_CONTROLLER_AGENT_SEPARATOR!r}; "
                "it is reserved for fork-controller bodies."
            )
        thinking_source: CayuConfigSource = (
            "explicit" if stored_spec.thinking is not None else default_thinking_source
        )
        if stored_spec.thinking is None and default_thinking is not None:
            stored_spec = stored_spec.model_copy(
                update={
                    "thinking": ThinkingConfig.model_validate(
                        default_thinking.model_dump(
                            mode="python",
                            warnings=False,
                        )
                    )
                },
                deep=True,
            )
        if stored_spec.name in self._agents:
            raise ValueError(f"Agent already registered: {stored_spec.name}")
        if context_policy is None:
            stored_context_policy = DefaultContextPolicy()
        elif isinstance(context_policy, ContextPolicy):
            stored_context_policy = context_policy
        else:
            raise TypeError("context_policy must be a ContextPolicy.")
        if context_overflow_policy is None:
            stored_context_overflow_policy = None
        elif isinstance(context_overflow_policy, ContextPolicy):
            stored_context_overflow_policy = context_overflow_policy
        else:
            raise TypeError("context_overflow_policy must be a ContextPolicy.")
        if child_session_context is None:
            stored_child_session_context = None
        elif type(child_session_context) is ChildSessionContextContributor:
            if (
                self._session_store.child_session_notification_version != 1
                or not self._session_store.supports_public_authority_aliases
                or self._session_store.public_authority_alias_codec is None
            ):
                raise RuntimeError(
                    "child_session_context requires a v1 child-notification SessionStore "
                    "with configured public authority aliases."
                )
            stored_child_session_context = child_session_context
        else:
            raise TypeError(
                "child_session_context must be a ChildSessionContextContributor or None."
            )
        stored_tool_discovery_mode = (
            None if tool_discovery_mode is None else copy_tool_discovery_mode(tool_discovery_mode)
        )
        if tool_exposure_policy is None:
            stored_tool_exposure_policy = (
                AllRegisteredToolsExposurePolicy()
                if stored_tool_discovery_mode is None
                else StaticToolExposurePolicy(
                    profile_id=TOOL_DISCOVERY_ONLY_PROFILE_ID,
                    tools=(),
                )
            )
        elif isinstance(tool_exposure_policy, ToolExposurePolicy):
            stored_tool_exposure_policy = tool_exposure_policy
        else:
            raise TypeError("tool_exposure_policy must be a ToolExposurePolicy.")
        stored_targeted_tool_mode = (
            None if targeted_tool_mode is None else copy_targeted_tool_mode(targeted_tool_mode)
        )
        stored_tool_exposure_mode = (
            ToolExposureMode.FILTERED_TOOLS
            if tool_exposure_mode is None
            else copy_tool_exposure_mode(tool_exposure_mode)
        )
        if stored_tool_exposure_mode is ToolExposureMode.STABLE_CATALOGUE and (
            stored_targeted_tool_mode is not None or stored_tool_discovery_mode is not None
        ):
            raise ValueError(
                "tool_exposure_mode='stable_catalogue' cannot be combined with "
                "targeted_tool_mode or tool_discovery_mode."
            )
        if stored_targeted_tool_mode is not None and (
            not self._session_store.supports_targeted_tool_grants
            or not self._session_store.supports_public_authority_aliases
            or self._session_store.public_authority_alias_codec is None
        ):
            raise RuntimeError(
                "targeted_tool_mode requires a SessionStore with durable targeted-grant "
                "state and configured public authority aliases."
            )
        if tool_policy is None:
            stored_tool_policy = AllowAllToolPolicy()
        elif isinstance(tool_policy, ToolPolicy):
            stored_tool_policy = tool_policy
        else:
            raise TypeError("tool_policy must be a ToolPolicy.")
        stored_runtime_hooks = _validate_runtime_hooks(
            runtime_hooks,
            field_name="runtime_hooks",
            redactor=self._secret_redactor,
        )
        stored_loop_policies = validate_loop_policies(
            loop_policies,
            field_name="loop_policies",
        )
        if execution_requirements is None:
            stored_execution_requirements = ExecutionRequirements.trusted()
        elif isinstance(execution_requirements, ExecutionRequirements):
            stored_execution_requirements = ExecutionRequirements.model_validate(
                execution_requirements.model_dump(mode="python", warnings=False)
            )
        else:
            raise TypeError("execution_requirements must be ExecutionRequirements or None.")
        stored_default_environment_name = _agent_default_environment_name(environment_name)

        requested_mcp_toolsets = _copy_refreshable_mcp_toolsets(mcp_toolsets)
        resolved_mcp_toolsets: list[McpToolset] = []
        seen_mcp_sources: set[int] = set()
        seen_mcp_manifest_identities: set[str] = set()
        for index, toolset in enumerate(requested_mcp_toolsets):
            source_key = _mcp_refresh_source_key(toolset)
            if source_key in seen_mcp_sources:
                raise ValueError("mcp_toolsets must contain unique MCP sources.")
            seen_mcp_sources.add(source_key)
            current = self._refreshable_mcp_toolsets.get(source_key)
            resolved = toolset if current is None else current
            if not resolved._refresh_source.registration_authority_is_current(resolved.generation):
                raise ValueError("A refreshable MCP source must be ready during registration.")
            if not resolved.manifest_identity_is_explicit:
                raise ValueError(
                    f"mcp_toolsets[{index}] requires an explicit McpServerSpec.connection_id."
                )
            if resolved.manifest_identity in seen_mcp_manifest_identities:
                raise ValueError("mcp_toolsets must contain unique MCP connection identities.")
            seen_mcp_manifest_identities.add(resolved.manifest_identity)
            if current is None and any(
                registered.manifest_identity == resolved.manifest_identity
                for registered in self._refreshable_mcp_toolsets.values()
            ):
                raise ValueError(
                    "Refreshable MCP sources require unique connection identities "
                    "within one CayuApp."
                )
            if current is None and _agents_contain_mcp_source(self._agents, resolved):
                raise ValueError(
                    "A refreshable MCP source cannot also be registered through static tools."
                )
            resolved_mcp_toolsets.append(resolved)
        stored_mcp_toolsets = tuple(resolved_mcp_toolsets)

        if tools is None:
            agent_tools = []
        else:
            if isinstance(tools, str | bytes):
                raise TypeError("Agent tools must be an iterable of Tool instances.")
            try:
                agent_tools = list(tools)
            except TypeError as exc:
                raise TypeError("Agent tools must be an iterable of Tool instances.") from exc

        proposal_tool_list = _proposal_only_tools(
            proposal_tools,
            targeted_tool_mode=stored_targeted_tool_mode,
            tool_discovery_mode=stored_tool_discovery_mode,
            tool_exposure_mode=stored_tool_exposure_mode,
        )
        agent_tools.extend(proposal_tool_list)

        refreshable_source_keys = {
            _mcp_refresh_source_key(toolset) for toolset in stored_mcp_toolsets
        }
        static_mcp_toolsets: dict[int, McpToolset] = {}
        for tool in agent_tools:
            if isinstance(tool, McpToolAdapter):
                source_key = _mcp_refresh_source_key(tool.toolset)
                if (
                    source_key in refreshable_source_keys
                    or source_key in self._refreshable_mcp_toolsets
                ):
                    raise ValueError(
                        "A refreshable MCP source cannot also be registered through static tools."
                    )
                static_mcp_toolsets.setdefault(source_key, tool.toolset)
        for toolset in stored_mcp_toolsets:
            agent_tools.extend(sorted(toolset.tools, key=lambda tool: tool.name))

        tools_by_name: dict[str, runtime_records.RegisteredTool] = {}
        for tool in agent_tools:
            if not isinstance(tool, Tool):
                raise TypeError("Agent tools must be Tool instances.")
            if pause_check is not None:
                pause_check(tool)
            registered_tool = _validate_registered_tool(
                tool,
                redactor=self._secret_redactor,
                timeout_seconds=self._tool_timeout_seconds,
            )
            if registered_tool.name in tools_by_name:
                raise ValueError(f"Duplicate tool registered for agent: {registered_tool.name}")
            tools_by_name[registered_tool.name] = registered_tool

        if tool_effect_reconcilers is not None and not isinstance(tool_effect_reconcilers, Mapping):
            raise TypeError("tool_effect_reconcilers must map exact tool names to registrations.")
        # Every tool the agent can run, proposal-only ones included, brings its own reconciler
        # (``Tool.tool_effect_reconciler``); an explicit entry for the tool replaces it.
        reconcilers = {
            tool.name: tool.tool_effect_reconciler
            for tool in agent_tools
            if tool.tool_effect_reconciler is not None
        }
        reconcilers.update(tool_effect_reconcilers or {})
        for tool_name, registration in reconcilers.items():
            if type(tool_name) is not str or tool_name not in tools_by_name:
                raise ValueError("Effect reconciler targets an unregistered tool.")
            registered_tool = tools_by_name[tool_name]
            tools_by_name[tool_name] = replace(
                registered_tool,
                effect_reconciler=register_tool_effect_reconciler(
                    registration,
                    effect=registered_tool.effect,
                    redactor=self._secret_redactor,
                ),
            )

        runtime_tools_by_name: dict[str, runtime_records.RegisteredTool] = {}
        if stored_tool_discovery_mode is not None:
            search_tool = _validate_registered_tool(
                SearchToolsTool(),
                redactor=self._secret_redactor,
                framework_owned=True,
                timeout_seconds=self._tool_timeout_seconds,
            )
            runtime_tools_by_name[search_tool.name] = search_tool

        if hosted_tools is None:
            stored_hosted_tools: tuple[HostedTool, ...] = ()
        else:
            if isinstance(hosted_tools, str | bytes):
                raise TypeError("Agent hosted_tools must be an iterable of hosted tool instances.")
            try:
                copied_hosted_tools = tuple(
                    copy_hosted_tool(hosted_tool) for hosted_tool in hosted_tools
                )
            except TypeError as exc:
                raise TypeError(
                    "Agent hosted_tools must be an iterable of hosted tool instances."
                ) from exc
            if len(copied_hosted_tools) > 1:
                raise ValueError("An agent can register only one hosted tool.")
            stored_hosted_tools = copied_hosted_tools

        registration_source, registration_symbol = registration_site
        descriptors_by_name = {
            tool.name: _registered_tool_descriptor(tool) for tool in tools_by_name.values()
        }
        tool_catalogue = build_tool_catalog_snapshot(descriptors_by_name.values())
        tool_capabilities = tuple(
            RegisteredToolCapability(**descriptors_by_name[name].exposure_capability_material())
            for name in tools_by_name
        )
        all_registered_tool_exposure = ResolvedToolExposure(
            profile_id=ALL_REGISTERED_TOOLS_PROFILE_ID,
            catalogue_revision=tool_catalogue.revision,
            tools=tool_capabilities,
            registered_count=len(tool_capabilities),
            ceiling_count=len(tool_capabilities),
        )
        # Keep one frozen exposure graph for registration/profile admission and
        # the expose-all snapshot; the catalogue remains its canonical source.
        tool_capabilities = all_registered_tool_exposure.tools
        registered_agent = runtime_records.RegisteredAgentState(
            spec=stored_spec,
            tools=MappingProxyType(tools_by_name),
            runtime_tools=MappingProxyType(runtime_tools_by_name),
            tool_catalogue=tool_catalogue,
            tool_capabilities=tool_capabilities,
            all_registered_tool_exposure=all_registered_tool_exposure,
            tool_exposure_policy=stored_tool_exposure_policy,
            tool_exposure_policy_execution_profile_identity=(
                copy_secret_free_execution_profile_behavior_identity(
                    stored_tool_exposure_policy.execution_profile_identity,
                    redactor=self._secret_redactor,
                    field_name=("tool_exposure_policy.execution_profile_identity"),
                )
            ),
            targeted_tool_mode=stored_targeted_tool_mode,
            tool_discovery_mode=stored_tool_discovery_mode,
            tool_exposure_mode=stored_tool_exposure_mode,
            hosted_tools=stored_hosted_tools,
            context_policy=stored_context_policy,
            context_policy_execution_profile_identity=(
                copy_secret_free_execution_profile_behavior_identity(
                    stored_context_policy.execution_profile_identity,
                    redactor=self._secret_redactor,
                    field_name="context_policy.execution_profile_identity",
                )
            ),
            context_overflow_policy=stored_context_overflow_policy,
            context_overflow_policy_execution_profile_identity=(
                None
                if stored_context_overflow_policy is None
                else copy_secret_free_execution_profile_behavior_identity(
                    stored_context_overflow_policy.execution_profile_identity,
                    redactor=self._secret_redactor,
                    field_name="context_overflow_policy.execution_profile_identity",
                )
            ),
            tool_policy=stored_tool_policy,
            tool_policy_execution_profile_identity=(
                copy_secret_free_execution_profile_behavior_identity(
                    stored_tool_policy.execution_profile_identity,
                    redactor=self._secret_redactor,
                    field_name="tool_policy.execution_profile_identity",
                )
            ),
            runtime_hooks=stored_runtime_hooks,
            loop_policies=stored_loop_policies,
            loop_policy_execution_profile_identities=tuple(
                copy_secret_free_execution_profile_behavior_identity(
                    policy.execution_profile_identity,
                    redactor=self._secret_redactor,
                    field_name=f"loop_policies[{index}].execution_profile_identity",
                )
                for index, policy in enumerate(stored_loop_policies)
            ),
            execution_requirements=stored_execution_requirements,
            default_environment_name=stored_default_environment_name,
            mcp_toolsets=stored_mcp_toolsets,
            context_behavior_execution_profile_identities=(
                _snapshot_context_behavior_execution_profile_identities(
                    stored_context_policy,
                    stored_context_overflow_policy,
                    redactor=self._secret_redactor,
                )
            ),
            registration_source=registration_source,
            registration_symbol=registration_symbol,
            child_session_context_contributor=stored_child_session_context,
            model_slot=model_slot,
            proposal_tool_names=frozenset(tool.name for tool in proposal_tool_list),
            knowledge_scope=(
                None if knowledge_scope is None else copy_agent_knowledge_scope(knowledge_scope)
            ),
        )
        if self._environment_registry is not None:
            # Runs before any MCP ownership is claimed or anything is published.
            require_workspace_observation_keyring(
                agents={registered_agent.spec.name: registered_agent},
                environments=self._environment_registry.registrations,
                alias_codec_configured=self._session_store.public_authority_alias_codec is not None,
            )
        if (static_mcp_toolsets or stored_mcp_toolsets) and self._admission.sealed:
            # Shutdown hands MCP toolsets back to their caller; a closing app
            # must not take them again.
            raise ApplicationAdmissionsSealed(
                "A closing application cannot take ownership of MCP toolsets."
            )
        newly_claimed_static: list[McpToolset] = []
        newly_claimed_refreshable: list[McpToolset] = []
        try:
            for toolset in static_mcp_toolsets.values():
                if toolset._refresh_source.claim_static_owner(self._mcp_refresh_owner):
                    newly_claimed_static.append(toolset)
            for toolset in stored_mcp_toolsets:
                source_key = _mcp_refresh_source_key(toolset)
                if source_key in self._refreshable_mcp_toolsets:
                    continue
                toolset._refresh_source.claim_refresh_owner(
                    self._mcp_refresh_owner,
                    notification_refresh=(
                        lambda source_key=source_key: self._notification_refresh(source_key)
                    ),
                )
                newly_claimed_refreshable.append(toolset)
        except BaseException:
            for toolset in newly_claimed_refreshable:
                toolset._refresh_source.release_refresh_owner(self._mcp_refresh_owner)
            for toolset in newly_claimed_static:
                toolset._refresh_source.release_static_owner(self._mcp_refresh_owner)
            raise
        self._agents[stored_spec.name] = registered_agent
        self.revision += 1
        self._agent_thinking_sources[stored_spec.name] = thinking_source
        for toolset in stored_mcp_toolsets:
            self._refreshable_mcp_toolsets[_mcp_refresh_source_key(toolset)] = toolset
        for toolset in newly_claimed_static:
            self._static_mcp_toolsets[_mcp_refresh_source_key(toolset)] = toolset
        for registered_tool in tools_by_name.values():
            self._report_unbounded_tool(registered_tool)
        self._report_knowledge_tools_without_store(
            stored_spec.name, tools_by_name, stored_default_environment_name
        )
        return spec

    def _report_knowledge_tools_without_store(
        self,
        agent_name: str,
        tools_by_name: Mapping[str, runtime_records.RegisteredTool],
        default_environment_name: str | NoEnvironment | None,
    ) -> None:
        """Warn when the agent's knowledge tools will find no knowledge store."""

        knowledge_tools = tuple(
            name for name, tool in sorted(tools_by_name.items()) if is_knowledge_tool(tool.tool)
        )
        if not knowledge_tools or self._environment_registry is None:
            return
        supply = agent_knowledge_supply(
            default_environment_name,
            environments=self._environment_registry.registrations,
            app_default_environment=self._environment_registry.default_name,
            complete=False,
        )
        if supply == "missing":
            logger.warning(knowledge_store_unavailable_message(agent_name, knowledge_tools))

    def _report_unbounded_tool(self, registered_tool: runtime_records.RegisteredTool) -> None:
        """Warn once per tool name about a tool that declares no terminal bound."""

        if registered_tool.name in self._unbounded_tools_reported:
            return
        bound = ToolExecutionContract.model_validate(
            registered_tool.execution_contract
        ).max_terminal_payload_bytes
        if not application_tool_declares_no_bound(registered_tool.tool, bound):
            return
        self._unbounded_tools_reported.add(registered_tool.name)
        logger.warning(
            "Tool %s declares no max_terminal_payload_bytes, so every call reserves the "
            "largest terminal result Cayu can store from the terminal "
            "publication capacity shared by every session in this process. Declare "
            "ToolSpec(max_terminal_payload_bytes=...) as the largest result the tool "
            "returns. " + UNBOUNDED_TOOL_ADVICE,
            registered_tool.name,
        )

    async def refresh_mcp_toolset(
        self,
        toolset: McpToolset,
    ) -> McpToolsetRefreshResult:
        """Re-list and atomically publish one explicitly registered MCP source."""

        if not isinstance(toolset, McpToolset):
            raise TypeError("toolset must be a McpToolset.")
        source_key = _mcp_refresh_source_key(toolset)
        current = self._refreshable_mcp_toolsets.get(source_key)
        if current is None:
            raise ValueError("MCP toolset refresh requires explicit mcp_toolsets= registration.")
        source = current._refresh_source
        previous_generation = current.generation
        refresh_started = False
        refresh_dirty_epoch = 0
        discovery = None
        try:
            refresh_dirty_epoch = await source.begin_refresh(
                owner=self._mcp_refresh_owner,
                expected_generation=previous_generation,
            )
            refresh_started = True
            candidate, discovery = await current._prepare_refresh()
            staged_discovery = discovery
            diff = mcp_toolset_manifest_diff(current, candidate)
            decision = None
            if self._mcp_manifest_policy is not None:
                decision = self._mcp_manifest_policy.decide(
                    status="changed" if diff.changed else "unchanged",
                    diff=diff.policy_input(),
                )
                if decision.action is McpManifestPolicyAction.BLOCK:
                    source.quarantine_refresh(
                        owner=self._mcp_refresh_owner,
                        expected_generation=previous_generation,
                        expected_dirty_epoch=refresh_dirty_epoch,
                    )
                    raise McpToolsetRefreshBlocked(decision.reason)
            if not diff.changed:

                def require_unchanged_refresh_current() -> None:
                    source.require_refresh_current(
                        owner=self._mcp_refresh_owner,
                        expected_generation=previous_generation,
                        expected_dirty_epoch=refresh_dirty_epoch,
                    )

                await source.finish_unchanged(
                    owner=self._mcp_refresh_owner,
                    expected_generation=previous_generation,
                    expected_dirty_epoch=refresh_dirty_epoch,
                    publish=lambda: staged_discovery.commit(
                        validate=require_unchanged_refresh_current
                    ),
                )
                discovery = None
                return McpToolsetRefreshResult(
                    toolset=current,
                    status="unchanged",
                    previous_generation=previous_generation,
                    generation=previous_generation,
                    previous_manifest_hash=current.manifest_hash,
                    manifest_hash=current.manifest_hash,
                    diff=diff,
                    policy_action=(None if decision is None else decision.action.value),
                )

            async def publish() -> None:
                async with self._mcp_publication_lock:
                    published_current = self._refreshable_mcp_toolsets.get(source_key)
                    if (
                        published_current is None
                        or published_current._refresh_source is not source
                        or published_current.generation != previous_generation
                    ):
                        raise McpToolsetUnavailable(
                            "MCP application publication authority changed during refresh."
                        )
                    replacements = {
                        name: _registered_agent_after_mcp_refresh(
                            registered_agent,
                            source=source,
                            candidate=candidate,
                            redactor=self._secret_redactor,
                            timeout_seconds=self._tool_timeout_seconds,
                        )
                        for name, registered_agent in self._agents.items()
                        if _registered_agent_contains_mcp_source(registered_agent, source)
                    }
                    if not replacements:
                        raise RuntimeError("Refreshable MCP source lost its agent registrations.")
                    await staged_discovery.commit(
                        validate=lambda: source.require_refresh_current(
                            owner=self._mcp_refresh_owner,
                            expected_generation=previous_generation,
                            expected_dirty_epoch=refresh_dirty_epoch,
                        )
                    )
                    # Synchronous registration can complete while discovery commits.
                    # Merge the current maps without yielding again before publication.
                    next_agents = {**self._agents, **replacements}
                    next_toolsets = dict(self._refreshable_mcp_toolsets)
                    next_toolsets[source_key] = candidate
                    self._agents = next_agents
                    self.revision += 1
                    self._refreshable_mcp_toolsets = next_toolsets

            await source.publish_refresh(
                owner=self._mcp_refresh_owner,
                expected_generation=previous_generation,
                generation=candidate.generation,
                expected_dirty_epoch=refresh_dirty_epoch,
                publish=publish,
            )
            discovery = None
            return McpToolsetRefreshResult(
                toolset=candidate,
                status="accepted",
                previous_generation=previous_generation,
                generation=candidate.generation,
                previous_manifest_hash=current.manifest_hash,
                manifest_hash=candidate.manifest_hash,
                diff=diff,
                policy_action=(None if decision is None else decision.action.value),
            )
        except BaseException:
            if discovery is not None:
                discovery.discard()
            if refresh_started:
                source.quarantine_refresh(
                    owner=self._mcp_refresh_owner,
                    expected_generation=previous_generation,
                    expected_dirty_epoch=refresh_dirty_epoch,
                )
            raise

    @property
    def fork_controllers(self) -> tuple[ForkController, ...]:
        return tuple(self._fork_controllers.values())

    def fork_controller(self, name: str) -> ForkController:
        try:
            return self._fork_controllers[name]
        except KeyError:
            raise KeyError(f"Fork controller not enrolled: {name}") from None

    def priced_fork_controller(self, name: str) -> ForkController:
        """The enrolled controller with its caps as last priced, or as enrolled."""
        priced = self._priced_fork_controllers.get(name)
        return self.fork_controller(name) if priced is None else priced[1]

    def require_fork_lineage_tools(self, owner: str, session: Session) -> None:
        """Refuse one of ``owner``'s forks that holds a tool its allowance no longer does.

        Read from the current enrollment and the session agent's current
        registration, for a fork the controller made (it carries the overlay
        record), as the controller's own resume checks it. A session the host
        or a subagent tool created under the fork is not refused here; each of
        its calls is checked instead (``fork_lineage_holds_tool``).
        """
        from cayu.fork_controllers import require_fork_controller_session_tools

        if not carries_fork_overlay(session.metadata):
            return
        controller = self._fork_controllers.get(owner)
        if controller is None:
            from cayu.fork_controllers import FORK_CONTROLLER_NOT_ENROLLED

            raise ForkControllerDenied(FORK_CONTROLLER_NOT_ENROLLED)
        try:
            registered_agent = self._get_registered_agent(session.agent_name)
        except KeyError:
            raise ForkControllerDenied(
                self.unregistered_fork_refusal(session)
                or "The session is not an agent this controller may fork."
            ) from None
        if registered_agent.policy_agent_name not in controller.agents:
            # Checked as the controller's own resume checks it, whatever continues the fork.
            raise ForkControllerDenied(_FORK_AGENT_NOT_ENROLLED)
        require_fork_controller_session_tools(controller, session, registered_agent)

    def unregistered_fork_refusal(self, session: Session) -> str | None:
        """Why a controller's own fork can't continue because its agent isn't registered.

        A fork that holds a controller's served tools runs as the controller's
        body agent, which is registered only while the controller enrolls the
        fork's agent. ``None`` when the session is not such a fork, or its agent
        is registered (then the ordinary gates decide).
        """
        if not carries_fork_overlay(session.metadata):
            return None
        try:
            self._get_registered_agent(session.agent_name)
        except KeyError:
            pass
        else:
            return None
        from cayu.fork_controllers import FORK_CONTROLLER_NOT_ENROLLED

        try:
            record = fork_overlay_record_from_metadata(session.metadata)
        except ValueError:
            record = None
        controller = (
            None if record is None else self._fork_controllers.get(record.overlay.controller)
        )
        if controller is None:
            return FORK_CONTROLLER_NOT_ENROLLED
        base_agent = session.agent_name.partition(FORK_CONTROLLER_AGENT_SEPARATOR)[0]
        if base_agent not in controller.agents:
            return _FORK_AGENT_NOT_ENROLLED
        return "This fork's agent is not registered on this host, so the fork cannot run."

    def fork_lineage_holds_tool(
        self,
        owner: str,
        registered_agent: runtime_records.RegisteredAgentState,
        tool_name: str,
        *,
        own_fork: bool,
        simulated: frozenset[str] = frozenset(),
    ) -> bool:
        """Whether a session of ``owner``'s lineage may run ``tool_name`` for real now.

        No session of a lineage whose controller is no longer enrolled, or no
        longer allowed to run models, runs anything: each is refused at its next
        step already, and this stops the calls left in a round too. A fork the
        controller made (``own_fork``) is also held to the allowance for its
        agent. A session created under a fork keeps its own agent's ceiling.
        A tool that fork simulates (``simulated``, from its record) is held: it
        runs nothing, and its call is answered as simulated. It stays so once
        simulation is turned off, which revokes the fork at its next step, so
        a call left in a round is answered as recovery answers it.
        """
        controller = self._fork_controllers.get(owner)
        if (
            controller is None
            or not controller.allow_model_runs
            # A fork the controller made runs nothing once its agent is no
            # longer among the controller's agents.
            or (own_fork and registered_agent.policy_agent_name not in controller.agents)
        ):
            return False
        if not own_fork or tool_name not in registered_agent.tools or tool_name in simulated:
            return True
        return tool_name in self._fork_allowance(controller, registered_agent)

    def _fork_allowance(
        self,
        controller: ForkController,
        registered_agent: runtime_records.RegisteredAgentState,
    ) -> frozenset[str]:
        """The allowance for one controller and agent, computed once per pair of objects.

        Both are immutable; enrolling a controller again or registering the
        agent again makes new objects, which miss the cache. The entry holds
        the objects it was computed for, so identity is never reused.
        """
        from cayu.fork_controllers import fork_controller_host_tool_allowance

        key = (controller.name, registered_agent.spec.name)
        cached = self._fork_allowances.get(key)
        if cached is not None and cached[0] is controller and cached[1] is registered_agent:
            return cached[2]
        allowed = fork_controller_host_tool_allowance(controller, registered_agent)
        self._fork_allowances[key] = (controller, registered_agent, allowed)
        return allowed

    def fork_lineage_budget_limits(
        self, owner: str | None, session_id: str, instance_id: str, *, clock: Callable[[], datetime]
    ) -> tuple[_EffectiveBudgetLimit, ...]:
        """Gate and cap model steps of a session whose fork lineage ``owner`` owns.

        A controller enrolled with ``cap_pricing`` is capped as last priced by
        ``price_fork_controller_caps``.
        """
        controllers = self._fork_controllers
        if owner in self._priced_fork_controllers:
            controllers = {**controllers, owner: self._priced_fork_controllers[owner][1]}
        return fork_lineage_budget_limits(owner, session_id, instance_id, controllers, clock=clock)

    @property
    def fork_tool_call_limits(self) -> dict[str, int]:
        """Each enrolled controller's ``max_tool_calls_per_fork``, by name, where one is set."""
        return fork_controller_tool_call_limits(self._fork_controllers.values())

    async def price_fork_controller_caps(self, name: str) -> None:
        """Price the caps of a controller enrolled with ``cap_pricing`` from its hook.

        Nothing happens for any other controller. A book the hook returned
        before is not priced again. A hook that fails refuses the step that
        asked, so caps are never priced from a book the hook would not return;
        the last priced caps stay for synchronous readers, which never refuse.
        """
        pricing = self._fork_cap_pricing.get(name)
        if pricing is None:
            return
        try:
            book = await pricing()
            last = self._priced_fork_controllers.get(name)
            if last is not None and last[0] is book:
                return
            priced = priced_fork_controller(self._fork_controllers[name], book)
        except Exception as exc:
            raise ForkControllerDenied(
                "The prices for the controller's caps cannot be read, so its forks cannot "
                "run until they can."
            ) from exc
        self._priced_fork_controllers[name] = (book, priced)

    def enroll_fork_controller(
        self,
        controller: ForkController,
        *,
        budget_ledger: BudgetLedger | None = None,
        cap_pricing: ForkCapPricing | None = None,
    ) -> None:
        """Enroll one outside controller and register its tool-carrying bodies.

        Each named host agent must already be registered. When the controller
        serves tools, one additional body per agent combines the host agent's
        exact registration with those tools. Host sessions never see that body;
        only an overlay fork from this controller selects it. ``cap_pricing``
        optionally prices the controller's caps before each model step of its
        forks, in place of the caps' own price book.
        """

        if type(controller) is not ForkController:
            raise TypeError("controller must be a ForkController.")
        capped = (
            controller.fork_budget_limit is not None or controller.total_budget_limit is not None
        )
        if cap_pricing is not None:
            if not callable(cap_pricing):
                raise TypeError("cap_pricing must be an async callable returning a PriceBook.")
            if not capped:
                raise ValueError(
                    "cap_pricing needs fork_budget_limit or total_budget_limit, a cap it prices."
                )
        if (
            controller.allow_model_runs
            and capped
            and type(budget_ledger) is InMemoryBudgetLedger
            and _session_store_survives_restart(self._session_store)
        ):
            # Each cap reserves through the ledger; an uncapped controller reserves
            # nothing, so it needs no durable ledger. Sessions that outlive
            # a process with reservations that do not would fail on their next
            # step after a restart, so refuse the configuration up front.
            raise ValueError(
                "A fork controller with allow_model_runs=True needs a durable budget ledger "
                "for its caps: pass CayuApp(budget_ledger=SQLiteBudgetLedger(...)) "
                "or PostgresBudgetLedger(...) alongside a durable session store."
            )
        if (
            controller.max_forks is not None
            and not self._session_store.supports_controller_fork_limit
        ):
            raise ValueError(
                "max_forks needs a session store that supports controller fork limits."
            )
        if controller.name in self._fork_controllers:
            raise ValueError(f"Fork controller already enrolled: {controller.name}")
        enrolled_subjects = {
            subject for enrolled in self._fork_controllers.values() for subject in enrolled.subjects
        }
        if enrolled_subjects.intersection(controller.subjects):
            raise ValueError("A subject can act for only one enrolled fork controller.")
        adapters: list[McpToolAdapter] = []
        for toolset in controller.mcp_toolsets:
            if _mcp_refresh_source_key(toolset) in self._refreshable_mcp_toolsets:
                raise ValueError(
                    "A refreshable host MCP source cannot also serve a fork controller."
                )
            adapters.extend(sorted(toolset.tools, key=lambda tool: tool.name))
        enrolled_bases = tuple(
            self._get_registered_agent(agent_name) for agent_name in controller.agents
        )
        if any(base.fork_controller_name is not None for base in enrolled_bases):
            raise ValueError("A fork-controller body cannot be enrolled again.")
        hosted_types = {tool.type for base in enrolled_bases for tool in base.hosted_tools}
        enrolled_host_tools = {
            name for base in enrolled_bases for name in base.tools
        } | hosted_types
        unknown_host_tools = [
            name for name in controller.host_tools if name not in enrolled_host_tools
        ]
        if unknown_host_tools:
            raise ValueError(
                "host_tools names tools that no enrolled agent registers: "
                + ", ".join(unknown_host_tools)
            )
        if controller.stand_in_tools:
            # A stand-in runs on a thread nothing can stop, so it needs the limit a
            # real call has; enrollment is the earliest place to say so.
            if self._tool_timeout_seconds is None:
                raise ValueError(
                    "stand_in_tools needs a tool timeout, the limit a stand-in runs under: "
                    "set tool_execution.tool_timeout_seconds, for example "
                    "CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=30))."
                )
            from cayu.tools.base import Tool

            with_stand_ins = {
                name
                for base in enrolled_bases
                for name, registered in base.tools.items()
                if type(registered.tool).stand_in is not Tool.stand_in
            }
            unknown_stand_ins = [
                name for name in controller.stand_in_tools if name not in with_stand_ins
            ]
            if unknown_stand_ins:
                raise ValueError(
                    "stand_in_tools names tools that no enrolled agent registers with a "
                    "stand_in: "
                    + ", ".join(unknown_stand_ins)
                    + ". Remove them from the controller's stand_in_tools "
                    "(CAYU_FORK_CONTROLLER_STAND_IN_TOOLS), or give each tool its stand_in "
                    "method back."
                )
        if (
            controller.allow_model_runs
            and capped
            and hosted_types.intersection(controller.host_tools)
        ):
            # A cap is a strict budget, and provider-hosted tools have no hard
            # per-response ceiling, so such a fork could never run. An uncapped
            # controller has no cap for them to pass.
            raise ValueError(
                "A controller allowed to run models under a cap cannot be allowed "
                "provider-hosted tools; the cap cannot bound their spend."
            )
        bodies: dict[str, runtime_records.RegisteredAgentState] = {}
        for agent_name, base in zip(controller.agents, enrolled_bases, strict=True):
            if not adapters:
                continue
            body_name = fork_controller_agent_name(agent_name, controller.name)
            if body_name in self._agents:
                raise ValueError(f"Agent already registered: {body_name}")
            bodies[body_name] = _registered_agent_with_fork_controller_tools(
                base,
                body_name=body_name,
                controller_name=controller.name,
                adapters=adapters,
                redactor=self._secret_redactor,
                timeout_seconds=self._tool_timeout_seconds,
            )
        if adapters and self._admission.sealed:
            raise ApplicationAdmissionsSealed(
                "A closing application cannot take ownership of MCP toolsets."
            )
        claimed: list[McpToolset] = []
        try:
            for toolset in controller.mcp_toolsets:
                if toolset._refresh_source.claim_static_owner(self._mcp_refresh_owner):
                    claimed.append(toolset)
        except BaseException:
            for toolset in claimed:
                toolset._refresh_source.release_static_owner(self._mcp_refresh_owner)
            raise
        for body_name, body in bodies.items():
            self._agents[body_name] = body
            self.revision += 1
            base_name = body.policy_agent_name
            self._agent_thinking_sources[body_name] = self._agent_thinking_sources[base_name]
        for toolset in claimed:
            self._static_mcp_toolsets[_mcp_refresh_source_key(toolset)] = toolset
        self._fork_controllers[controller.name] = controller
        if cap_pricing is not None:
            self._fork_cap_pricing[controller.name] = cap_pricing

    def get_agent(self, name: str) -> runtime_records.RegisteredAgent:
        agent_name = require_clean_nonblank(name, "agent.name")
        registered_agent = self._get_registered_agent(agent_name)
        return runtime_records.RegisteredAgent(
            spec=registered_agent.spec.model_copy(deep=True),
            tools={
                name: _copy_registered_tool(tool) for name, tool in registered_agent.tools.items()
            },
            hosted_tools=tuple(copy_hosted_tool(tool) for tool in registered_agent.hosted_tools),
        )

    def list_agents(self) -> tuple[str, ...]:
        """Return the names of all registered specialists, sorted."""
        return tuple(sorted(self._agents))

    def _get_registered_agent(self, name: str) -> runtime_records.RegisteredAgentState:
        agent_name = require_clean_nonblank(name, "agent.name")
        try:
            return self._agents[agent_name]
        except KeyError as exc:
            raise missing_here(KeyError(f"Agent not registered: {agent_name}")) from exc


def _agent_default_environment_name(
    environment_name: object,
) -> str | NoEnvironment | None:
    """Validate an agent's default environment: a name, ``NO_ENVIRONMENT`` or unset."""

    if environment_name is None or environment_name is NO_ENVIRONMENT:
        return environment_name
    if type(environment_name) is not str:
        raise TypeError("Agent environment_name must be a string, NO_ENVIRONMENT, or None.")
    return require_clean_nonblank(environment_name, "environment_name")


def _copy_refreshable_mcp_toolsets(
    value: Iterable[McpToolset] | None,
) -> tuple[McpToolset, ...]:
    if value is None:
        return ()
    if isinstance(value, str | bytes | bytearray | Mapping):
        raise TypeError("mcp_toolsets must be an iterable of McpToolset instances.")
    try:
        iterator = iter(value)
    except TypeError as exc:
        raise TypeError("mcp_toolsets must be an iterable of McpToolset instances.") from exc
    copied = tuple(islice(iterator, 10_001))
    if len(copied) > 10_000:
        raise ValueError("mcp_toolsets cannot contain more than 10,000 sources.")
    for index, toolset in enumerate(copied):
        if not isinstance(toolset, McpToolset):
            raise TypeError(f"mcp_toolsets[{index}] must be a McpToolset.")
    return copied


def _mcp_refresh_source_key(toolset: McpToolset) -> int:
    if not isinstance(toolset, McpToolset):
        raise TypeError("toolset must be a McpToolset.")
    return id(toolset._refresh_source)


def _registered_agent_contains_mcp_source(
    registered_agent: runtime_records.RegisteredAgentState,
    source: object,
) -> bool:
    return any(toolset._refresh_source is source for toolset in registered_agent.mcp_toolsets)


def _agents_contain_mcp_source(
    agents: Mapping[str, runtime_records.RegisteredAgentState],
    toolset: McpToolset,
) -> bool:
    source = toolset._refresh_source
    return any(
        isinstance(registered.tool, McpToolAdapter)
        and registered.tool.toolset._refresh_source is source
        for agent in agents.values()
        for registered in agent.tools.values()
    )


def _proposal_only_tools(
    proposal_tools: Iterable[Tool] | None,
    *,
    targeted_tool_mode: object,
    tool_discovery_mode: object,
    tool_exposure_mode: ToolExposureMode,
) -> list[Tool]:
    """Validate the tools only application code may propose; the model never sees them.

    Targeted grants, tool discovery and the stable catalogue each make tools
    addressable or visible to the model outside the exposure snapshot, so an
    agent with proposal-only tools uses none of them.
    """

    if proposal_tools is None:
        return []
    if isinstance(proposal_tools, str | bytes):
        raise TypeError("Agent proposal_tools must be an iterable of Tool instances.")
    try:
        listed = list(proposal_tools)
    except TypeError as exc:
        raise TypeError("Agent proposal_tools must be an iterable of Tool instances.") from exc
    if not listed:
        return []
    for tool in listed:
        if not isinstance(tool, Tool):
            raise TypeError("Agent proposal_tools must be Tool instances.")
        if isinstance(tool, McpToolAdapter):
            raise ValueError("An MCP tool cannot be registered as proposal-only.")
    if (
        targeted_tool_mode is not None
        or tool_discovery_mode is not None
        or tool_exposure_mode is ToolExposureMode.STABLE_CATALOGUE
    ):
        raise ValueError(
            "proposal_tools cannot be combined with targeted_tool_mode, tool_discovery_mode "
            "or tool_exposure_mode='stable_catalogue': each can show a tool to the model."
        )
    return listed


def _refuse_unregistered_reconciler(tool: Tool) -> None:
    """Refuse a tool that carries its own reconciler where only ``register_agent`` registers
    one, so it is never dropped unseen."""

    if tool.tool_effect_reconciler is not None:
        raise ValueError(
            f"Tool {tool.name!r} carries an effect reconciler, which only register_agent "
            "registers; register the tool with the agent."
        )


def _registered_agent_with_fork_controller_tools(
    base: runtime_records.RegisteredAgentState,
    *,
    body_name: str,
    controller_name: str,
    adapters: list[McpToolAdapter],
    redactor: SecretRedactor,
    timeout_seconds: float | None,
) -> runtime_records.RegisteredAgentState:
    """Compose a host agent's exact registration with controller-served tools."""

    tools_by_name = dict(base.tools)
    controller_tool_names: list[str] = []
    for adapter in adapters:
        _refuse_unregistered_reconciler(adapter)
        registered = _validate_registered_tool(
            adapter,
            redactor=redactor,
            timeout_seconds=timeout_seconds,
        )
        if registered.name in tools_by_name or registered.name in base.runtime_tools:
            raise ValueError(f"Fork-controller tool collides with a host tool: {registered.name}")
        tools_by_name[registered.name] = registered
        controller_tool_names.append(registered.name)
    descriptors_by_name = {
        tool.name: _registered_tool_descriptor(tool) for tool in tools_by_name.values()
    }
    tool_catalogue = build_tool_catalog_snapshot(descriptors_by_name.values())
    tool_capabilities = tuple(
        RegisteredToolCapability(**descriptors_by_name[name].exposure_capability_material())
        for name in tools_by_name
    )
    all_registered_tool_exposure = ResolvedToolExposure(
        profile_id=ALL_REGISTERED_TOOLS_PROFILE_ID,
        catalogue_revision=tool_catalogue.revision,
        tools=tool_capabilities,
        registered_count=len(tool_capabilities),
        ceiling_count=len(tool_capabilities),
    )
    exposure_policy = base.tool_exposure_policy
    if type(exposure_policy) is StaticToolExposurePolicy:
        # Granted controller tools are directly callable. A custom exposure
        # policy keeps deciding for itself.
        exposure_policy = StaticToolExposurePolicy(
            profile_id=exposure_policy.profile_id,
            tools=(*exposure_policy.tools, *controller_tool_names),
        )
    return replace(
        base,
        spec=base.spec.model_copy(update={"name": body_name}, deep=True),
        tools=MappingProxyType(tools_by_name),
        tool_catalogue=tool_catalogue,
        tool_capabilities=all_registered_tool_exposure.tools,
        all_registered_tool_exposure=all_registered_tool_exposure,
        tool_exposure_policy=exposure_policy,
        fork_controller_name=controller_name,
        fork_controller_base_agent=base.spec.name,
        fork_controller_tool_names=frozenset(controller_tool_names),
    )


def _registered_agent_after_mcp_refresh(
    registered_agent: runtime_records.RegisteredAgentState,
    *,
    source: object,
    candidate: McpToolset,
    redactor: SecretRedactor,
    timeout_seconds: float | None,
) -> runtime_records.RegisteredAgentState:
    if not _registered_agent_contains_mcp_source(registered_agent, source):
        raise ValueError("Registered specialist does not contain the refreshed MCP source.")
    refreshed_toolsets = tuple(
        candidate if toolset._refresh_source is source else toolset
        for toolset in registered_agent.mcp_toolsets
    )
    dynamic_sources = {_mcp_refresh_source_key(toolset) for toolset in refreshed_toolsets}
    tools_by_name: dict[str, runtime_records.RegisteredTool] = {}
    for name, registered in registered_agent.tools.items():
        tool = registered.tool
        if (
            isinstance(tool, McpToolAdapter)
            and _mcp_refresh_source_key(tool.toolset) in dynamic_sources
        ):
            continue
        tools_by_name[name] = registered
    for toolset in refreshed_toolsets:
        for adapter in sorted(toolset.tools, key=lambda tool: tool.name):
            _refuse_unregistered_reconciler(adapter)
            registered = _validate_registered_tool(
                adapter,
                redactor=redactor,
                timeout_seconds=timeout_seconds,
            )
            if registered.name in tools_by_name:
                raise ValueError(
                    f"Refreshed MCP tool collides with registered tool: {registered.name}"
                )
            previous = registered_agent.tools.get(registered.name)
            if previous is not None and previous.effect_reconciler is not None:
                if (
                    not isinstance(previous.tool, McpToolAdapter)
                    or previous.tool.toolset._refresh_source is not toolset._refresh_source
                    or registered.effect is not ToolEffect.EXTERNAL
                ):
                    raise ValueError("MCP refresh conflicts with a registered effect reconciler.")
                registered = replace(registered, effect_reconciler=previous.effect_reconciler)
            tools_by_name[registered.name] = registered

    if any(
        previous.effect_reconciler is not None and name not in tools_by_name
        for name, previous in registered_agent.tools.items()
    ):
        raise ValueError("MCP refresh removed a tool with a registered effect reconciler.")

    executable_names = frozenset((*tools_by_name, *registered_agent.runtime_tools))
    missing_workflow_tools = tuple(
        name for name in registered_agent.spec.workflow_tool_names if name not in executable_names
    )
    if missing_workflow_tools:
        raise ValueError("MCP refresh removed a configured workflow tool.")
    exposure_policy = registered_agent.tool_exposure_policy
    if isinstance(exposure_policy, StaticToolExposurePolicy) and any(
        name not in tools_by_name for name in exposure_policy.tools
    ):
        raise ValueError("MCP refresh removed a statically exposed tool.")

    descriptors_by_name = {
        tool.name: _registered_tool_descriptor(tool) for tool in tools_by_name.values()
    }
    tool_catalogue = build_tool_catalog_snapshot(descriptors_by_name.values())
    tool_capabilities = tuple(
        RegisteredToolCapability(**descriptors_by_name[name].exposure_capability_material())
        for name in tools_by_name
    )
    all_registered_tool_exposure = ResolvedToolExposure(
        profile_id=ALL_REGISTERED_TOOLS_PROFILE_ID,
        catalogue_revision=tool_catalogue.revision,
        tools=tool_capabilities,
        registered_count=len(tool_capabilities),
        ceiling_count=len(tool_capabilities),
    )
    return replace(
        registered_agent,
        tools=MappingProxyType(tools_by_name),
        tool_catalogue=tool_catalogue,
        tool_capabilities=all_registered_tool_exposure.tools,
        all_registered_tool_exposure=all_registered_tool_exposure,
        mcp_toolsets=refreshed_toolsets,
    )
