"""Deep execution-profile admission rules shared by resume and recovery."""

from __future__ import annotations

import hmac
import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from hashlib import sha256
from threading import Lock
from typing import Any, Literal, cast
from uuid import uuid4
from weakref import ReferenceType, ref

from cayu._request_refusals import missing_here, never_starts
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_value,
    revalidate_model_input,
)
from cayu.approvals.user_input import (
    _user_input_lifecycle_authority_from_owned_checkpoint,
    pause_belongs_to_invocation,
)
from cayu.artifacts._store_identity import local_artifact_store_profile_identity
from cayu.artifacts.local import LocalArtifactStore
from cayu.budgets.run_limits import RunLimits
from cayu.egress.authority import EgressAuthorityIdentity, _copy_egress_authority_identity
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileComponentIdentity,
    ExecutionProfileIdentity,
    ExecutionProfileIdentityAvailability,
    ExecutionProfileIdentityStrength,
    ModelFailoverCandidateProfile,
    ModelFailoverProfileBinding,
    _execution_profile_with_simulated_tools,
    changed_execution_profile_components,
    execution_profile_provider_target_component,
    execution_profile_with_component,
    execution_profile_with_model_failover,
)
from cayu.providers.base import ModelProvider
from cayu.providers.operations import ProviderOperationMode
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._runtime_replay_profile import runtime_replay_profile_source
from cayu.runtime.build_provenance import RuntimeBuildProvenance
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import (
    build_execution_profile_identity,
    execution_profile_provider_adapter_component,
)
from cayu.runtime.tool_completion import ToolCompletionPolicy, copy_tool_completion_policy
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_matches_session_epoch,
)
from cayu.sessions._fork_simulation import fork_simulated_tools, fork_stand_in_tools
from cayu.sessions._model_failover import (
    ModelFailoverCandidate,
    ModelFailoverPlan,
    ModelFailoverPolicy,
    ModelTarget,
    copy_model_failover_policy,
)
from cayu.sessions.records import PendingActionSession, Session
from cayu.tools.discovery import (
    ToolDiscoveryProjectionKind,
    resolve_tool_discovery_projection,
    tool_discovery_execution_profile_material,
)
from cayu.tools.exposure import ToolExposureMode
from cayu.tools.gateway import call_tool_gateway_execution_profile_material
from cayu.tools.structured_commands import retains_command_arguments_by_default
from cayu.tools.targeted_projection import (
    TargetedToolProjectionKind,
    resolve_targeted_tool_projection,
)
from cayu.vaults.redaction import SecretRedactor

_MODEL_FINALIZATION_MATERIAL_KIND = "cayu:model-finalization:v2"
_MODEL_COMPACTOR_MATERIAL_VERSION = 4
_PROMPT_CACHE_COMPACTOR_MATERIAL_VERSION = 4
_EGRESS_AUTHORITY_SCHEMA_KEYS = frozenset(
    {
        "allowed_destinations",
        "authority_scope",
        "authority_source",
        "bindings",
        "comparison_available",
        "credential_authority_fingerprint",
        "credential_kind",
        "cutover_strategy",
        "denied_path_prefixes",
        "destination",
        "fingerprint",
        "generation",
        "kind",
        "match",
        "method",
        "name",
        "operations",
        "path",
        "policies",
        "policy_name",
        "policy_version",
        "record_type",
        "runner_kind",
        "schema_version",
    }
)


def _egress_authority_application_text_values(
    identity: EgressAuthorityIdentity,
) -> tuple[str, ...]:
    """Return only configurable text, excluding validated protocol controls."""

    values = [
        identity.authority_source,
        identity.authority_scope,
        identity.policy_version,
        identity.runner_kind,
    ]
    for policy in identity.policies:
        values.extend((policy.name, *policy.allowed_destinations))
        for operation in policy.operations:
            values.extend((operation.method, operation.path))
        values.extend(policy.denied_path_prefixes)
    for binding in identity.bindings:
        values.extend(
            (
                binding.destination,
                binding.policy_name,
                binding.credential_kind,
            )
        )
    return tuple(values)


@dataclass(frozen=True)
class ExecutionProfileContinuationPlan:
    """A reconstructed continuation and any component drift it exposes."""

    snapshot: ActiveInvocationExecutionProfile
    candidate_profile: ExecutionProfileIdentity
    changed_component_classes: tuple[ExecutionProfileComponentClass, ...]
    model_failover: ModelFailoverProfileResolution | None = None
    tool_completion: ToolCompletionPolicy | None = None


def model_finalization_material(
    *,
    max_steps: int | None,
    limits: RunLimits,
    retry_policy: RetryPolicy,
    tool_completion: ToolCompletionPolicy | None = None,
) -> dict[str, Any]:
    """Return the versioned structural identity for model-loop finalization."""

    if max_steps is not None and type(max_steps) is not int:
        raise TypeError("max_steps must be an integer or None.")
    if type(limits) is not RunLimits:
        raise TypeError("limits must be a RunLimits instance.")
    if type(retry_policy) is not RetryPolicy:
        raise TypeError("retry_policy must be a RetryPolicy instance.")
    material = {
        "kind": _MODEL_FINALIZATION_MATERIAL_KIND,
        "max_steps": max_steps,
        "limits": limits.model_dump(mode="json"),
        "retry_policy": retry_policy.model_dump(mode="json"),
    }

    policy = copy_tool_completion_policy(tool_completion)
    if policy is not None:
        material["tool_completion"] = policy.model_dump(mode="json")
    return material


class ProcessLocalBehaviorIdentityRegistry:
    """Assign opaque identities to exact live behavior objects without retaining them."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._identities: dict[int, tuple[ReferenceType[object], str]] = {}

    def identity_for(self, value: object) -> str:
        """Return one stable token for ``value`` while that exact object remains live."""

        object_id = id(value)
        with self._lock:
            existing = self._identities.get(object_id)
            if existing is not None and existing[0]() is value:
                return existing[1]

            identity = uuid4().hex

            def discard(reference: ReferenceType[object]) -> None:
                with self._lock:
                    current = self._identities.get(object_id)
                    if current is not None and current[0] is reference:
                        self._identities.pop(object_id, None)

            try:
                reference = ref(value, discard)
            except TypeError as exc:  # pragma: no cover - LoopPolicy supports weak references
                raise TypeError(
                    "Process-local behavior identity requires a weak-referenceable object."
                ) from exc
            self._identities[object_id] = (reference, identity)
            return identity


def _process_scope_identity(process_identity: str) -> str:
    """Return a public commitment without exposing the private process HMAC key."""

    return sha256(process_identity.encode("utf-8")).hexdigest()


def resolve_execution_profile_identity(
    *,
    registered_agent: runtime_records.RegisteredAgentState,
    provider_name: str,
    model: str,
    durable_system_prompt: str | None,
    runtime_name: str,
    runtime_version: str | None,
    redactor: SecretRedactor,
    runtime_build_provenance: RuntimeBuildProvenance | None = None,
    process_identity: str = "standalone-profile-builder",
    registered_environment: runtime_records.RegisteredEnvironment | None = None,
    runtime_hooks: tuple[runtime_records.RegisteredRuntimeHook, ...] = (),
    loop_policies: tuple[Any, ...] = (),
    loop_policy_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...] = (),
    invocation_loop_policies: tuple[Any, ...] = (),
    invocation_loop_policy_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...] = (),
    invocation_loop_policy_instance_identities: tuple[str | None, ...] = (),
    registered_provider: runtime_records.RegisteredProvider | None = None,
    provider_options: Mapping[str, Any] | None = None,
    provider_options_process_local: bool = False,
    thinking: Mapping[str, Any] | None = None,
    app_budget_limit_ids: tuple[str, ...] = (),
    request_budget_limit_ids: tuple[str, ...] = (),
    structured_output: Mapping[str, Any] | None = None,
    finalization: Mapping[str, Any],
    tool_capability_ceiling: tuple[str, ...] | None = None,
) -> ExecutionProfileIdentity:
    """Resolve one registered runtime body into its durable profile identity."""

    if not isinstance(redactor, SecretRedactor):
        raise TypeError("Execution-profile resolution requires a SecretRedactor.")

    descriptors_by_name = {
        descriptor.name: descriptor for descriptor in registered_agent.tool_catalogue.descriptors
    }
    if set(descriptors_by_name) != set(registered_agent.tools):
        raise RuntimeError("Registered tool catalogue conflicts with admitted agent tools.")
    direct_tools = [
        descriptors_by_name[name].execution_profile_material() for name in registered_agent.tools
    ]
    registered_tool_names = tuple(registered_agent.tools)
    if tool_capability_ceiling is None:
        effective_tool_capability_ceiling = registered_tool_names
    else:
        if type(tool_capability_ceiling) is not tuple:
            raise TypeError("tool_capability_ceiling must be a tuple or None.")
        if len(tool_capability_ceiling) != len(set(tool_capability_ceiling)):
            raise ValueError("tool_capability_ceiling must contain unique tool names.")
        ceiling_set = frozenset(tool_capability_ceiling)
        if any(name not in registered_tool_names for name in tool_capability_ceiling):
            raise ValueError("tool_capability_ceiling contains an unregistered tool.")
        effective_tool_capability_ceiling = tuple(
            name for name in registered_tool_names if name in ceiling_set
        )
        if effective_tool_capability_ceiling != tool_capability_ceiling:
            raise ValueError("tool_capability_ceiling must preserve registration order.")
    tool_implementations = []
    tool_implementations_process_local = False
    tool_implementations_application_versioned = False
    for index, tool in enumerate(registered_agent.tools.values()):
        entry, process_local = tool_execution_behavior_material(
            tool,
            index=index,
            runtime_version=runtime_version,
            process_identity=process_identity,
            redactor=redactor,
        )
        implementation_material = {"implementation": entry}
        if tool.effect_reconciler is not None:
            implementation_material["effect_reconciler"] = tool.effect_reconciler.material()
        tool_implementations.append(implementation_material)
        tool_implementations_process_local |= process_local
        tool_implementations_application_versioned |= (
            tool.execution_profile_identity is not None or tool.effect_reconciler is not None
        )

    command_policy_material = []
    execution_policies_process_local = False
    execution_policies_application_versioned = False
    for tool in registered_agent.tools.values():
        command_policy = getattr(
            runtime_replay_profile_source(tool.tool),
            "command_policy",
            None,
        )
        if command_policy is None:
            continue
        entry, process_local = _behavior_identity_material(
            identity=tool.command_policy_execution_profile_identity,
            value=command_policy,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=f"command-policy:{tool.name}",
            cayu_owned_material=_secret_safe_cayu_owned_material(
                _cayu_policy_material(command_policy),
                redactor=redactor,
            ),
        )
        command_policy_material.append({"tool": tool.name, "policy": entry})
        execution_policies_process_local |= process_local
        execution_policies_application_versioned |= (
            tool.command_policy_execution_profile_identity is not None
        )

    tool_policy_entry, tool_policy_process_local = _behavior_identity_material(
        identity=registered_agent.tool_policy_execution_profile_identity,
        value=registered_agent.tool_policy,
        runtime_version=runtime_version,
        process_identity=process_identity,
        slot="tool-policy",
        cayu_owned_material=_secret_safe_cayu_owned_material(
            _cayu_policy_material(registered_agent.tool_policy),
            redactor=redactor,
        ),
    )
    execution_policies_process_local |= tool_policy_process_local
    execution_policies_application_versioned |= (
        registered_agent.tool_policy_execution_profile_identity is not None
    )

    # Preserve the historical expose-all profile byte-for-byte. Any other
    # exposure policy changes provider-visible behavior and therefore belongs
    # in the existing execution-policies identity component.
    from cayu.tools.exposure import AllRegisteredToolsExposurePolicy

    tool_exposure_policy_entry: dict[str, Any] | None = None
    if type(registered_agent.tool_exposure_policy) is not AllRegisteredToolsExposurePolicy:
        tool_exposure_policy_entry, exposure_policy_process_local = _behavior_identity_material(
            identity=(registered_agent.tool_exposure_policy_execution_profile_identity),
            value=registered_agent.tool_exposure_policy,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot="tool-exposure-policy",
            cayu_owned_material=_secret_safe_cayu_owned_material(
                _cayu_policy_material(registered_agent.tool_exposure_policy),
                redactor=redactor,
            ),
        )
        execution_policies_process_local |= exposure_policy_process_local
        execution_policies_application_versioned |= (
            registered_agent.tool_exposure_policy_execution_profile_identity is not None
        )

    combined_loop_policies = (*loop_policies, *registered_agent.loop_policies)
    combined_loop_identities = (
        *loop_policy_identities,
        *registered_agent.loop_policy_execution_profile_identities,
    )
    if len(combined_loop_policies) != len(combined_loop_identities):
        raise RuntimeError("Loop-policy execution-profile identities are inconsistent.")
    loop_policy_material = []
    for index, (policy, identity) in enumerate(
        zip(combined_loop_policies, combined_loop_identities, strict=True)
    ):
        entry, process_local = _behavior_identity_material(
            identity=identity,
            value=policy,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=f"loop-policy:{index}",
        )
        loop_policy_material.append(entry)
        execution_policies_process_local |= process_local
        execution_policies_application_versioned |= identity is not None

    if len(invocation_loop_policies) != len(invocation_loop_policy_identities):
        raise RuntimeError("Invocation loop-policy execution-profile identities are inconsistent.")
    invocation_policy_material = []
    invocation_policies_process_local = False
    invocation_policies_application_versioned = False
    if not invocation_loop_policy_instance_identities:
        invocation_loop_policy_instance_identities = (None,) * len(invocation_loop_policies)
    if len(invocation_loop_policies) != len(invocation_loop_policy_instance_identities):
        raise RuntimeError("Invocation loop-policy instance identities are inconsistent.")
    for index, (policy, identity, instance_identity) in enumerate(
        zip(
            invocation_loop_policies,
            invocation_loop_policy_identities,
            invocation_loop_policy_instance_identities,
            strict=True,
        )
    ):
        if identity is None and instance_identity is None:
            raise RuntimeError(
                "Opaque invocation loop policy is missing its process-local instance identity."
            )
        entry, process_local = _behavior_identity_material(
            identity=identity,
            value=policy,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=f"invocation-loop-policy:{index}",
            process_local_instance_identity=instance_identity,
        )
        invocation_policy_material.append(entry)
        invocation_policies_process_local |= process_local
        invocation_policies_application_versioned |= identity is not None

    combined_hooks = (*runtime_hooks, *registered_agent.runtime_hooks)
    runtime_hook_material = []
    runtime_hooks_process_local = False
    runtime_hooks_application_versioned = False
    for index, hook in enumerate(combined_hooks):
        entry, process_local = _behavior_identity_material(
            identity=hook.execution_profile_identity,
            value=hook.hook,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=f"runtime-hook:{index}:{hook.name}",
        )
        runtime_hook_material.append({"name": hook.name, "behavior": entry})
        runtime_hooks_process_local |= process_local
        runtime_hooks_application_versioned |= hook.execution_profile_identity is not None

    (
        environment_material,
        environment_process_local,
        environment_application_versioned,
    ) = _environment_identity_material(
        registered_environment=registered_environment,
        execution_requirements=registered_agent.execution_requirements.model_dump(mode="json"),
        runtime_version=runtime_version,
        process_identity=process_identity,
        redactor=redactor,
    )
    environment = None if registered_environment is None else registered_environment.environment
    egress_authority: EgressAuthorityIdentity | None = None
    if registered_environment is not None and registered_environment.factory is not None:
        proposed_egress_authority = registered_environment.factory.egress_authority_identity
        if proposed_egress_authority is not None:
            if type(proposed_egress_authority) is not EgressAuthorityIdentity:
                raise TypeError(
                    "Environment factory egress_authority_identity must be an "
                    "EgressAuthorityIdentity or None."
                )
            egress_authority = _copy_egress_authority_identity(proposed_egress_authority)
            egress_authority_material = egress_authority.model_dump(mode="json")
            redactor.require_no_secret_keys(
                egress_authority_material,
                field_name="environment factory egress authority identity",
                preserve_keys=_EGRESS_AUTHORITY_SCHEMA_KEYS,
                match_short_substrings=True,
            )
            if any(
                redactor.redact_text(value) != value
                for value in _egress_authority_application_text_values(egress_authority)
            ):
                raise ValueError(
                    "Environment factory egress authority identity contains a workload "
                    "secret and cannot be used as durable execution authority."
                )
    credential_authority = (
        "factory_managed"
        if registered_environment is not None and registered_environment.factory_backed
        else (
            "none"
            if environment is None or (environment.vault is None and environment.proxy is None)
            else (
                "brokered"
                if environment.proxy is not None and environment.vault is None
                else ("direct_and_brokered" if environment.proxy is not None else "direct")
            )
        )
    )
    runner_authority = (
        "factory_managed"
        if registered_environment is not None and registered_environment.factory_backed
        else ("present" if environment is not None and environment.runner is not None else "none")
    )
    context_components = _context_component_materials(
        registered_agent=registered_agent,
        request_model=_RequestModel(
            provider_name=provider_name,
            billing_provider_name=(
                None
                if registered_provider is None
                else registered_provider.provider.billing_provider_name
            ),
            model=model,
        ),
        provider=None if registered_provider is None else registered_provider.provider,
        runtime_version=runtime_version,
        process_identity=process_identity,
        redactor=redactor,
    )
    provider_entry, provider_process_local, provider_application_versioned = (
        _provider_adapter_material(
            registered_provider=registered_provider,
            provider_name=provider_name,
            runtime_version=runtime_version,
            process_identity=process_identity,
            redactor=redactor,
        )
    )
    provider_request_process_local = provider_options_process_local
    if provider_options_process_local:
        safe_provider_options = _validated_private_provider_options_material(
            provider_options,
            redactor=redactor,
        )
    else:
        safe_provider_options = _secret_safe_cayu_owned_material(
            {} if provider_options is None else dict(provider_options),
            redactor=redactor,
        )
    if safe_provider_options is None:
        provider_request_process_local = True
        safe_provider_options = _process_local_private_material(
            {} if provider_options is None else dict(provider_options),
            value=registered_agent.spec,
            process_identity=process_identity,
            slot="provider-options",
        )
    safe_thinking = _secret_safe_cayu_owned_material(
        {} if thinking is None else dict(thinking),
        redactor=redactor,
    )
    if safe_thinking is None:
        provider_request_process_local = True
        safe_thinking = _process_local_private_material(
            {} if thinking is None else dict(thinking),
            value=registered_agent.spec,
            process_identity=process_identity,
            slot="thinking",
        )
    targeted_tool_projection = (
        None
        if registered_agent.targeted_tool_mode is None or registered_provider is None
        else resolve_targeted_tool_projection(
            registered_agent.targeted_tool_mode,
            provider=registered_provider.provider,
            model=model,
        )
    )
    tool_discovery_projection = (
        None
        if registered_agent.tool_discovery_mode is None or registered_provider is None
        else resolve_tool_discovery_projection(
            registered_agent.tool_discovery_mode,
            provider=registered_provider.provider,
            model=model,
            catalogue=registered_agent.tool_catalogue,
        )
    )
    targeted_tool_delivery_material = (
        None
        if registered_agent.targeted_tool_mode is None
        else {
            "kind": "cayu:targeted-tool-delivery",
            "schema_version": 2,
            "configured_mode": registered_agent.targeted_tool_mode.value,
            "resolved_projection": (
                None if targeted_tool_projection is None else targeted_tool_projection.value
            ),
            **(
                {
                    "call_tool_core": {
                        **call_tool_gateway_execution_profile_material(),
                        "callable": (
                            targeted_tool_projection is TargetedToolProjectionKind.CALL_TOOL
                            or tool_discovery_projection is ToolDiscoveryProjectionKind.SEARCH_TOOLS
                        ),
                    }
                }
                if targeted_tool_projection is not None
                else {}
            ),
        }
    )
    tool_discovery_material = (
        None
        if registered_agent.tool_discovery_mode is None
        else {
            **tool_discovery_execution_profile_material(),
            "configured_mode": registered_agent.tool_discovery_mode.value,
            "resolved_projection": (
                None if tool_discovery_projection is None else tool_discovery_projection.value
            ),
            "call_tool_core": {
                **call_tool_gateway_execution_profile_material(),
                "callable": (tool_discovery_projection is ToolDiscoveryProjectionKind.SEARCH_TOOLS),
                **(
                    {"reference_rejection_behavior_version": 1}
                    if tool_discovery_projection is ToolDiscoveryProjectionKind.SEARCH_TOOLS
                    else {}
                ),
            },
        }
    )
    mcp_tool_source_material = (
        None
        if not registered_agent.mcp_toolsets
        else {
            "kind": "cayu:mcp-tool-sources",
            "schema_version": 1,
            "sources": [
                {
                    "manifest_identity": toolset.manifest_identity,
                    "registration_mode": "complete",
                }
                for toolset in sorted(
                    registered_agent.mcp_toolsets,
                    key=lambda item: item.manifest_identity,
                )
            ],
        }
    )
    return build_execution_profile_identity(
        runtime_name=runtime_name,
        runtime_version=runtime_version,
        runtime_build_provenance=runtime_build_provenance,
        provider_name=provider_name,
        model=model,
        durable_system_prompt=durable_system_prompt,
        direct_tools=direct_tools,
        tool_catalogue_revision=registered_agent.tool_catalogue.revision,
        tool_implementations=tool_implementations,
        tool_implementations_process_local=tool_implementations_process_local,
        tool_implementations_application_versioned=(tool_implementations_application_versioned),
        tool_view_grants={
            "view_kind": "direct",
            "generation": 1,
            "grant_baseline": list(effective_tool_capability_ceiling),
        },
        execution_policies={
            "tool_policy": tool_policy_entry,
            "command_policies": command_policy_material,
            "loop_policies": loop_policy_material,
            **(
                {}
                if targeted_tool_delivery_material is None
                else {"targeted_tool_delivery": targeted_tool_delivery_material}
            ),
            **(
                {}
                if tool_discovery_material is None
                else {"tool_discovery": tool_discovery_material}
            ),
            **(
                {}
                if mcp_tool_source_material is None
                else {"mcp_tool_sources": mcp_tool_source_material}
            ),
            **(
                {}
                if tool_exposure_policy_entry is None
                else {"tool_exposure_policy": tool_exposure_policy_entry}
            ),
            # Absent without proposal-only tools so existing profiles keep their identity.
            **(
                {}
                if not registered_agent.proposal_tool_names
                else {
                    "proposal_only_tools": {
                        "kind": "cayu:proposal-only-tools",
                        "schema_version": 1,
                        "tools": sorted(registered_agent.proposal_tool_names),
                    }
                }
            ),
            # Absent in the default mode so existing profiles keep their identity.
            **(
                {}
                if registered_agent.tool_exposure_mode is ToolExposureMode.FILTERED_TOOLS
                else {
                    "tool_exposure_delivery": {
                        "kind": "cayu:tool-exposure-delivery",
                        "schema_version": 1,
                        "mode": registered_agent.tool_exposure_mode.value,
                    }
                }
            ),
        },
        execution_policies_process_local=execution_policies_process_local,
        execution_policies_application_versioned=execution_policies_application_versioned,
        invocation_policies=invocation_policy_material,
        invocation_policies_process_local=invocation_policies_process_local,
        invocation_policies_application_versioned=invocation_policies_application_versioned,
        runtime_hooks=runtime_hook_material,
        runtime_hooks_process_local=runtime_hooks_process_local,
        runtime_hooks_application_versioned=runtime_hooks_application_versioned,
        execution_environment=environment_material,
        execution_environment_process_local=environment_process_local,
        execution_environment_application_versioned=environment_application_versioned,
        effect_authority={
            "tool_effects": [
                {
                    "name": tool.name,
                    "effect": tool.effect.value,
                    "workspace_mutation": tool.workspace_mutation,
                    "publishes_arguments": tool.publish_arguments,
                    # A release that lacked run_command's default recorded False. The
                    # runtime component covers the default, so sessions stay resumable.
                    "retains_arguments_for_model": (
                        tool.retain_arguments_for_model
                        and not retains_command_arguments_by_default(tool.tool)
                    ),
                }
                for tool in registered_agent.tools.values()
            ],
            "provider_hosted_tools": [
                tool.model_dump(mode="json") for tool in registered_agent.hosted_tools
            ],
            "credential_authority": credential_authority,
            "egress_authority": registered_agent.execution_requirements.network_access,
            "real_secret_visibility": (
                registered_agent.execution_requirements.real_secret_visibility
            ),
            "runner_authority": runner_authority,
        },
        egress_authority=egress_authority,
        context_selection=context_components.selection,
        context_selection_process_local=context_components.selection_process_local,
        context_selection_application_versioned=(
            context_components.selection_application_versioned
        ),
        automatic_recall=context_components.recall,
        automatic_recall_process_local=context_components.recall_process_local,
        automatic_recall_application_versioned=(context_components.recall_application_versioned),
        context_compaction=context_components.compaction,
        context_compaction_process_local=context_components.compaction_process_local,
        context_compaction_application_versioned=(
            context_components.compaction_application_versioned
        ),
        live_state_projection={"kind": "none", "version": 1},
        provider_adapter=provider_entry,
        provider_adapter_process_local=provider_process_local,
        provider_adapter_application_versioned=provider_application_versioned,
        provider_request_policy={
            "provider_options": safe_provider_options,
            "thinking": safe_thinking,
        },
        provider_request_policy_process_local=provider_request_process_local,
        application_budget_policy={"limit_ids": list(app_budget_limit_ids)},
        invocation_budget_policy={"limit_ids": list(request_budget_limit_ids)},
        structured_output=(
            {"kind": "none", "version": 1} if structured_output is None else structured_output
        ),
        finalization=finalization,
    )


def require_matching_recovery_failover_policy(
    *,
    profile: ExecutionProfileIdentity,
    requested_policy: ModelFailoverPolicy | None,
) -> None:
    """An explicit continuation request must agree with its recorded plan."""

    if requested_policy is None:
        return
    requested_policy = copy_model_failover_policy(requested_policy)
    binding = profile.model_failover
    if (
        binding is None
        or requested_policy.max_total_attempts != binding.plan.max_total_attempts
        or requested_policy.fallbacks
        != tuple(
            ModelTarget(provider_name=target.provider_name, model=target.model)
            for target in binding.plan.candidates[1:]
        )
    ):
        raise never_starts(
            RuntimeError("A failover policy cannot change while model or tool recovery is pending.")
        )


def candidate_execution_profile_for_session(
    *,
    session: Session | PendingActionSession,
    expected_profile: ExecutionProfileIdentity,
    registered_agent: runtime_records.RegisteredAgentState,
    registered_provider: runtime_records.RegisteredProvider,
    runtime_version: str | None,
    redactor: SecretRedactor,
    runtime_build_provenance: RuntimeBuildProvenance | None = None,
    process_identity: str = "standalone-profile-builder",
    registered_environment: runtime_records.RegisteredEnvironment | None = None,
    runtime_hooks: tuple[runtime_records.RegisteredRuntimeHook, ...] = (),
    loop_policies: tuple[Any, ...] = (),
    loop_policy_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...] = (),
    invocation_loop_policies: tuple[Any, ...] | None = None,
    invocation_loop_policy_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...] = (),
    invocation_loop_policy_instance_identities: tuple[str | None, ...] = (),
    provider_options: Mapping[str, Any] | None = None,
    provider_options_process_local: bool = False,
    thinking: Mapping[str, Any] | None = None,
    app_budget_limit_ids: tuple[str, ...] = (),
    request_budget_limit_ids: tuple[str, ...] = (),
    structured_output: Mapping[str, Any] | None = None,
    finalization: Mapping[str, Any] | None = None,
    invocation_semantics_available: bool = False,
    tool_capability_ceiling: tuple[str, ...] | None = None,
    resolve_provider: Callable[[str], runtime_records.RegisteredProvider] | None = None,
    resolve_candidate_provider_options: Callable[
        [runtime_records.RegisteredProvider, str], tuple[Mapping[str, Any] | None, bool]
    ]
    | None = None,
    resolve_identity: Callable[..., ExecutionProfileIdentity] = resolve_execution_profile_identity,
) -> tuple[ExecutionProfileIdentity, ModelFailoverProfileResolution | None]:
    """Build the current in-memory candidate profile for a session's stored profile."""

    def candidate_profile(
        provider: runtime_records.RegisteredProvider,
        model: str,
        expected: ExecutionProfileIdentity,
    ) -> ExecutionProfileIdentity:
        options, options_process_local = (
            (provider_options, provider_options_process_local)
            if resolve_candidate_provider_options is None
            else resolve_candidate_provider_options(provider, model)
        )
        candidate = resolve_identity(
            registered_agent=registered_agent,
            provider_name=provider.name,
            model=model,
            durable_system_prompt=None,
            runtime_name="cayu",
            runtime_version=runtime_version,
            runtime_build_provenance=runtime_build_provenance,
            redactor=redactor,
            process_identity=process_identity,
            registered_environment=registered_environment,
            runtime_hooks=runtime_hooks,
            loop_policies=loop_policies,
            loop_policy_identities=loop_policy_identities,
            invocation_loop_policies=(
                () if invocation_loop_policies is None else invocation_loop_policies
            ),
            invocation_loop_policy_identities=invocation_loop_policy_identities,
            invocation_loop_policy_instance_identities=(invocation_loop_policy_instance_identities),
            registered_provider=provider,
            provider_options=options,
            provider_options_process_local=options_process_local,
            thinking=thinking,
            app_budget_limit_ids=app_budget_limit_ids,
            request_budget_limit_ids=request_budget_limit_ids,
            structured_output=structured_output,
            # When only authenticating a stored invocation, its authoritative
            # components replace these temporary construction inputs below.
            finalization={} if finalization is None else finalization,
            # A tool a later release dropped is profile drift, not a malformed
            # ceiling: leaving it out yields a candidate that differs from the
            # stored profile, so recovery refuses with a profile mismatch and a
            # session stranded by it can still be closed.
            tool_capability_ceiling=(
                None
                if tool_capability_ceiling is None
                # In the current registration's order, so reordered tools read as a
                # changed profile too.
                else tuple(
                    name for name in registered_agent.tools if name in tool_capability_ceiling
                )
            ),
        )
        # A simulating fork's tools have their effects taken away, as when it ran.
        session_metadata = (
            session.metadata if isinstance(session, Session) else session.profile_metadata
        )
        candidate = _execution_profile_with_simulated_tools(
            candidate,
            sorted(fork_simulated_tools(session_metadata)),
            stand_ins=sorted(fork_stand_in_tools(session_metadata)),
        )
        if invocation_loop_policies is None and expected.schema_version >= 2:
            candidate = execution_profile_with_component(
                candidate,
                expected.component(ExecutionProfileComponentClass.INVOCATION_POLICIES),
            )
        candidate = execution_profile_with_component(
            candidate,
            expected.component(ExecutionProfileComponentClass.DURABLE_SYSTEM_PROJECTION),
        )
        if expected.schema_version >= 4 and not invocation_semantics_available:
            for component_class in (
                ExecutionProfileComponentClass.PROVIDER_REQUEST_POLICY,
                ExecutionProfileComponentClass.INVOCATION_BUDGET_POLICY,
                ExecutionProfileComponentClass.STRUCTURED_OUTPUT,
                ExecutionProfileComponentClass.FINALIZATION,
            ):
                candidate = execution_profile_with_component(
                    candidate,
                    expected.component(component_class),
                )
        return candidate

    if expected_profile.model_failover is not None:
        binding = expected_profile.model_failover
        if resolve_provider is None or resolve_candidate_provider_options is None:
            raise ValueError(
                "Failover continuation requires every candidate configuration resolver."
            )
        expected_profiles = {
            (target.provider_name, target.model): stored.as_profile()
            for target, stored in zip(
                binding.plan.candidates, binding.candidate_profiles, strict=True
            )
        }
        model_failover = resolve_model_failover_execution_profile(
            policy=ModelFailoverPolicy(
                fallbacks=tuple(
                    ModelTarget(provider_name=target.provider_name, model=target.model)
                    for target in binding.plan.candidates[1:]
                ),
                max_total_attempts=binding.plan.max_total_attempts,
            ),
            primary=ModelTarget(provider_name=registered_provider.name, model=session.model),
            registered_primary=registered_provider,
            resolve_provider=resolve_provider,
            resolve_candidate_profile=lambda provider, model: candidate_profile(
                provider, model, expected_profiles[(provider.name, model)]
            ),
            redactor=redactor,
        )
        return model_failover.profile, model_failover
    return candidate_profile(registered_provider, session.model, expected_profile), None


def prepare_execution_profile_continuation(
    *,
    session: Session,
    checkpoint: dict[str, Any] | None,
    registered_agent: runtime_records.RegisteredAgentState,
    registered_provider: runtime_records.RegisteredProvider,
    runtime_version: str | None,
    redactor: SecretRedactor,
    request_failover: ModelFailoverPolicy | None = None,
    runtime_build_provenance: RuntimeBuildProvenance | None = None,
    process_identity: str = "standalone-profile-builder",
    registered_environment: runtime_records.RegisteredEnvironment | None = None,
    runtime_hooks: tuple[runtime_records.RegisteredRuntimeHook, ...] = (),
    loop_policies: tuple[Any, ...] = (),
    loop_policy_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...] = (),
    invocation_loop_policies: tuple[Any, ...] | None = None,
    invocation_loop_policy_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...] = (),
    invocation_loop_policy_instance_identities: tuple[str | None, ...] = (),
    additional_profile_fingerprints: Iterable[str | None] = (),
    frozen_candidate_profile: ExecutionProfileIdentity | None = None,
    provider_options: Mapping[str, Any] | None = None,
    provider_options_process_local: bool = False,
    thinking: Mapping[str, Any] | None = None,
    app_budget_limit_ids: tuple[str, ...] = (),
    request_budget_limit_ids: tuple[str, ...] = (),
    structured_output: Mapping[str, Any] | None = None,
    finalization: Mapping[str, Any] | None = None,
    invocation_semantics_available: bool = False,
    tool_capability_ceiling: tuple[str, ...] | None = None,
    resolve_provider: Callable[[str], runtime_records.RegisteredProvider] | None = None,
    resolve_candidate_provider_options: Callable[
        [runtime_records.RegisteredProvider, str], tuple[Mapping[str, Any] | None, bool]
    ]
    | None = None,
) -> ExecutionProfileContinuationPlan:
    """Reconstruct a pending invocation and fail closed on invalid authority."""

    if invocation_semantics_available and finalization is None:
        raise ValueError("Recovery requires recorded invocation finalization.")
    if invocation_loop_policies is None and (
        invocation_loop_policy_identities or invocation_loop_policy_instance_identities
    ):
        raise ValueError(
            "Invocation loop-policy identities require invocation loop-policy objects."
        )
    snapshot = active_invocation_execution_profile_from_checkpoint(checkpoint)
    if snapshot is None:
        raise RuntimeError(
            "Pending recovery state has no durable active invocation execution profile."
        )
    require_matching_recovery_failover_policy(
        profile=snapshot.profile, requested_policy=request_failover
    )
    if snapshot.profile.schema_version < 4:
        raise ValueError("Recovery requires a profile with recorded invocation semantics.")
    if not active_invocation_execution_profile_matches_session_epoch(
        snapshot,
        session_id=session.id,
        run_epoch=session.run_epoch,
    ):
        raise RuntimeError(
            "Active invocation execution profile does not match the session run epoch: "
            f"snapshot={snapshot.run_epoch}, session={session.run_epoch}."
        )
    copied_checkpoint = (
        None if checkpoint is None else copy_durable_json_value(checkpoint, "checkpoint")
    )
    try:
        pending_user_input, _resolution_intent = (
            _user_input_lifecycle_authority_from_owned_checkpoint(
                checkpoint,
                copied_checkpoint,
                redactor=redactor,
                consume_on_rejection=True,
                current_run_epoch=session.run_epoch,
                runtime_session=session,
            )
        )
        pending_round = (
            None
            if copied_checkpoint is None
            else pending_round_reader._pending_tool_round_from_owned_checkpoint(
                checkpoint,
                copied_checkpoint,
                redactor=redactor,
                consume_on_rejection=True,
                runtime_session=session,
            )
        )
        pending_approval = (
            None
            if copied_checkpoint is None
            else pending_approval_reader._pending_approval_from_owned_checkpoint(
                checkpoint,
                copied_checkpoint,
                redactor=redactor,
                consume_on_rejection=True,
            )
        )
    finally:
        copied_checkpoint = None
    pending_profile_fingerprints = {
        pending.execution_profile_fingerprint
        for pending in (
            pending_round,
            pending_approval,
            # A question or wake keeps the profile it opened under when its
            # invocation adopts another; the approval and the round move with it.
            None
            if pending_user_input is not None
            and pause_belongs_to_invocation(pending_user_input, snapshot)
            else pending_user_input,
        )
        if pending is not None
    }
    pending_profile_fingerprints.update(additional_profile_fingerprints)
    if pending_profile_fingerprints and pending_profile_fingerprints != {
        snapshot.profile.fingerprint
    }:
        raise RuntimeError(
            "Pending recovery state does not reference the active invocation execution profile."
        )

    def candidate_profile(**kwargs: Any) -> ExecutionProfileIdentity:
        return resolve_execution_profile_identity(**kwargs)

    model_failover = None
    if frozen_candidate_profile is not None:
        if type(frozen_candidate_profile) is not ExecutionProfileIdentity:
            raise TypeError("frozen_candidate_profile must be an ExecutionProfileIdentity or None.")
        candidate = frozen_candidate_profile
    else:
        candidate, model_failover = candidate_execution_profile_for_session(
            session=session,
            expected_profile=snapshot.profile,
            registered_agent=registered_agent,
            registered_provider=registered_provider,
            runtime_version=runtime_version,
            redactor=redactor,
            runtime_build_provenance=runtime_build_provenance,
            process_identity=process_identity,
            registered_environment=registered_environment,
            runtime_hooks=runtime_hooks,
            loop_policies=loop_policies,
            loop_policy_identities=loop_policy_identities,
            invocation_loop_policies=invocation_loop_policies,
            invocation_loop_policy_identities=invocation_loop_policy_identities,
            invocation_loop_policy_instance_identities=invocation_loop_policy_instance_identities,
            provider_options=provider_options,
            provider_options_process_local=provider_options_process_local,
            thinking=thinking,
            app_budget_limit_ids=app_budget_limit_ids,
            request_budget_limit_ids=request_budget_limit_ids,
            structured_output=structured_output,
            finalization=finalization,
            invocation_semantics_available=invocation_semantics_available,
            tool_capability_ceiling=tool_capability_ceiling,
            resolve_provider=resolve_provider,
            resolve_candidate_provider_options=resolve_candidate_provider_options,
            resolve_identity=candidate_profile,
        )
    return ExecutionProfileContinuationPlan(
        snapshot=snapshot,
        candidate_profile=candidate,
        changed_component_classes=changed_execution_profile_components(
            snapshot.profile,
            candidate,
        ),
        model_failover=model_failover,
    )


def tool_execution_behavior_material(
    tool: runtime_records.RegisteredTool,
    *,
    index: int,
    runtime_version: str | None,
    process_identity: str,
    redactor: SecretRedactor,
) -> tuple[dict[str, Any], bool]:
    """Single runtime classification used by admission and read-only diagnostics."""
    profile_tool = runtime_replay_profile_source(tool.tool)
    entry, process_local = _behavior_identity_material(
        identity=tool.execution_profile_identity,
        value=profile_tool,
        runtime_version=runtime_version,
        process_identity=process_identity,
        slot=f"tool:{index}:{tool.name}",
        cayu_owned_material=_secret_safe_cayu_owned_material(
            _cayu_tool_material(profile_tool),
            redactor=redactor,
        ),
    )
    if not tool.runs_tools:
        return entry, process_local
    # A tool this one runs in another place changes what a call can do as much as its own
    # code does, so its declaration, code and command policy join this tool's identity.
    from cayu._application_registration import _registered_tool_descriptor

    inner_tools = []
    for position, inner in enumerate(tool.runs_tools):
        slot = f"{index}:{tool.name}:runs_tools:{position}"
        material, inner_local = tool_execution_behavior_material(
            replace(inner, name=f"{tool.name}/{inner.name}"),
            index=index,
            runtime_version=runtime_version,
            process_identity=process_identity,
            redactor=redactor,
        )
        policy = getattr(inner.tool, "command_policy", None)
        policy_material = None
        if policy is not None:
            policy_material, policy_local = _behavior_identity_material(
                identity=inner.command_policy_execution_profile_identity,
                value=policy,
                runtime_version=runtime_version,
                process_identity=process_identity,
                slot=f"command-policy:{slot}",
                cayu_owned_material=_secret_safe_cayu_owned_material(
                    _cayu_policy_material(policy), redactor=redactor
                ),
            )
            inner_local |= policy_local
        inner_tools.append(
            {
                "tool": _registered_tool_descriptor(inner).execution_profile_material(),
                "implementation": material,
                "command_policy": policy_material,
            }
        )
        process_local |= inner_local
    return {**entry, "runs_tools": inner_tools}, process_local


_CONTEXT_PROCESS_LOCAL_SLOT_PREFIXES: Mapping[str, str] = {
    "context-policy": "context_policy",
    "context-policy:compaction": "context_compactor",
    "context-overflow-policy": "context_overflow_policy",
    "context-overflow-policy:compaction": "context_compactor",
    "context-window-keep": "context_window_keep",
    "context-compactor": "context_compactor",
    "prompt-cache-fallback": "context_compactor",
    "model-compactor-provider": "context_compactor_provider",
    "prompt-cache-compactor-provider": "context_compactor_provider",
}


def _short_component_class_name(qualified_name: str) -> str:
    return qualified_name.rsplit(":", 1)[-1].rsplit(".", 1)[-1]


def _callable_identity_parts(value: object) -> tuple[str, str]:
    """Return `(short_name, dedup_discriminator)` for a callable or custom behavior object."""
    if isinstance(value, partial):
        inner_short, inner_key = _callable_identity_parts(value.func)
        return inner_short, f"partial:{inner_key}"
    if inspect.ismethod(value):
        func_name = str(getattr(value.__func__, "__name__", type(value.__func__).__name__))
        owner = _qualified_type_name(value.__self__)
        return f"{type(value.__self__).__name__}.{func_name}", f"{owner}.{func_name}"
    if inspect.isfunction(value):
        module = str(getattr(value, "__module__", "") or "")
        qualname = str(getattr(value, "__qualname__", "") or "")
        name = str(getattr(value, "__name__", "") or "")
        short = "lambda" if not name or name == "<lambda>" else name
        code = value.__code__
        pos = next(iter(code.co_positions()), None)
        col = pos[2] if pos is not None and pos[2] is not None else 0
        return short, f"{module}:{qualname}@L{code.co_firstlineno}:C{col}"
    if inspect.isbuiltin(value):
        module = str(getattr(value, "__module__", "") or "")
        name = str(getattr(value, "__name__", "") or type(value).__name__)
        qualname = str(getattr(value, "__qualname__", "") or name)
        return name, f"{module}:{qualname}"
    return type(value).__name__, _qualified_type_name(value)


def _append_undeclared_tool_policy_entries(
    entries: list[tuple[str, dict[str, Any], tuple[str, ...]]],
    *,
    policy: object,
    agent_name: str,
    material: dict[str, Any],
) -> None:
    """Unwrap built-in policy wrappers so warnings name and key on undeclared inner parts."""
    if material.get("kind") != "process_local_unverifiable":
        return

    from cayu.approvals.authorization_grant_policy import ToolAuthorizationGrantPolicy
    from cayu.approvals.tool_call_preauthorizations import PreauthorizedToolCallPolicy
    from cayu.runtime.execution_identity import copy_execution_profile_behavior_identity
    from cayu.tools.policy import ApprovalFloorToolPolicy, GuardedToolPolicy, RequiredArguments
    from cayu.tools.policy_router import ToolPolicyRouter

    before = len(entries)
    seen: set[int] = set()

    def walk(node: object, *, is_root: bool) -> None:
        node_id = id(node)
        if node_id in seen:
            return
        seen.add(node_id)
        if (
            not is_root
            and copy_execution_profile_behavior_identity(
                getattr(node, "execution_profile_identity", None)
            )
            is not None
        ):
            return
        node_type = type(node)
        if node_type is ApprovalFloorToolPolicy:
            floor_policy = cast("ApprovalFloorToolPolicy", node)
            for _tool_name, reason in sorted(floor_policy.reasons.items()):
                if isinstance(reason, str):
                    continue
                if (
                    copy_execution_profile_behavior_identity(
                        getattr(reason, "execution_profile_identity", None)
                    )
                    is None
                ):
                    short_name, discriminator = _callable_identity_parts(reason)
                    entries.append(
                        (
                            f"tool_policy:{agent_name}/{short_name}",
                            material,
                            ("tool_policy", discriminator),
                        )
                    )
            walk(floor_policy.inner, is_root=False)
            return
        if node_type is ToolPolicyRouter:
            router = cast("ToolPolicyRouter", node)
            for _route_name, route in sorted(router.routes.items()):
                walk(route, is_root=False)
            walk(router.default, is_root=False)
            return
        if node_type is GuardedToolPolicy:
            guarded = cast("GuardedToolPolicy", node)
            if type(guarded.then) is not RequiredArguments:
                walk(guarded.then, is_root=False)
            for guard in guarded.guards:
                if type(guard) is not RequiredArguments:
                    walk(guard, is_root=False)
            return
        if node_type is ToolAuthorizationGrantPolicy or node_type is PreauthorizedToolCallPolicy:
            then_policy = getattr(node, "then", None)
            if then_policy is not None:
                walk(then_policy, is_root=False)
            return
        if _cayu_policy_material(node) is None:
            short_name, discriminator = _callable_identity_parts(node)
            entries.append(
                (
                    f"tool_policy:{agent_name}/{short_name}",
                    material,
                    ("tool_policy", discriminator),
                )
            )

    walk(policy, is_root=True)
    if len(entries) == before:
        # Preserve a genuine process-local policy when no leaf was unclassified
        # (for example, missing runtime_version or redacted built-in config).
        short_name, discriminator = _callable_identity_parts(policy)
        entries.append(
            (
                f"tool_policy:{agent_name}/{short_name}",
                material,
                ("tool_policy", discriminator),
            )
        )


def _collect_undeclared_window_keeps(
    policy: object,
    *,
    behavior_identities: Mapping[int, ExecutionProfileBehaviorIdentity | None],
    out: list[object],
    _seen: set[int] | None = None,
) -> None:
    from cayu.context.base import MessageWindowContextPolicy, UsageTriggeredContextPolicy
    from cayu.context.plan import PlanContextPolicy
    from cayu.memory.context import AutomaticRecallContextPolicy

    seen = set() if _seen is None else _seen
    policy_id = id(policy)
    if policy_id in seen or behavior_identities.get(policy_id) is not None:
        return
    seen.add(policy_id)
    policy_type = type(policy)
    if policy_type is MessageWindowContextPolicy:
        window = cast("MessageWindowContextPolicy", policy)
        if window.keep is not None and behavior_identities.get(id(window.keep)) is None:
            out.append(window.keep)
        return
    if policy_type is AutomaticRecallContextPolicy or policy_type is PlanContextPolicy:
        wrapped = cast("AutomaticRecallContextPolicy | PlanContextPolicy", policy)
        _collect_undeclared_window_keeps(
            wrapped.base_policy,
            behavior_identities=behavior_identities,
            out=out,
            _seen=seen,
        )
        return
    if policy_type is UsageTriggeredContextPolicy:
        usage_policy = cast("UsageTriggeredContextPolicy", policy)
        _collect_undeclared_window_keeps(
            usage_policy.base_policy,
            behavior_identities=behavior_identities,
            out=out,
            _seen=seen,
        )
        _collect_undeclared_window_keeps(
            usage_policy.triggered_policy,
            behavior_identities=behavior_identities,
            out=out,
            _seen=seen,
        )


def _collect_undeclared_context_policy_leaves(
    policy: object,
    *,
    behavior_identities: Mapping[int, ExecutionProfileBehaviorIdentity | None],
    out: list[object],
    _seen: set[int] | None = None,
) -> None:
    from cayu.context.adaptive import AdaptiveCompactionContextPolicy
    from cayu.context.base import (
        CheckpointCompactionContextPolicy,
        DefaultContextPolicy,
        MessageWindowContextPolicy,
        RecentTurnsContextPolicy,
        UsageTriggeredContextPolicy,
    )
    from cayu.context.plan import PlanContextPolicy
    from cayu.memory.context import AutomaticRecallContextPolicy

    seen = set() if _seen is None else _seen
    policy_id = id(policy)
    if policy_id in seen or behavior_identities.get(policy_id) is not None:
        return
    seen.add(policy_id)
    policy_type = type(policy)
    if policy_type is AutomaticRecallContextPolicy or policy_type is PlanContextPolicy:
        wrapped = cast("AutomaticRecallContextPolicy | PlanContextPolicy", policy)
        _collect_undeclared_context_policy_leaves(
            wrapped.base_policy,
            behavior_identities=behavior_identities,
            out=out,
            _seen=seen,
        )
        return
    if policy_type is UsageTriggeredContextPolicy:
        usage_policy = cast("UsageTriggeredContextPolicy", policy)
        _collect_undeclared_context_policy_leaves(
            usage_policy.base_policy,
            behavior_identities=behavior_identities,
            out=out,
            _seen=seen,
        )
        _collect_undeclared_context_policy_leaves(
            usage_policy.triggered_policy,
            behavior_identities=behavior_identities,
            out=out,
            _seen=seen,
        )
        return
    if policy_type in {
        DefaultContextPolicy,
        MessageWindowContextPolicy,
        RecentTurnsContextPolicy,
        AdaptiveCompactionContextPolicy,
        CheckpointCompactionContextPolicy,
    }:
        return
    out.append(policy)


def _collect_process_local_materials(value: object, out: list[dict[str, Any]]) -> None:
    if type(value) is dict:
        material = cast("dict[str, Any]", value)
        if material.get("kind") == "process_local_unverifiable":
            out.append(material)
            return
        for item in material.values():
            _collect_process_local_materials(item, out)
    elif type(value) is list:
        for item in value:
            _collect_process_local_materials(item, out)


def _append_tool_undeclared_entries(
    entries: list[tuple[str, dict[str, Any], tuple[str, ...]]],
    *,
    agent_name: str,
    prefix: str,
    tool: runtime_records.RegisteredTool,
    material: dict[str, Any],
) -> None:
    profile_tool = runtime_replay_profile_source(tool.tool)
    entries.append(
        (
            f"tool:{agent_name}/{prefix}",
            material,
            ("tool", tool.name, _qualified_type_name(profile_tool)),
        )
    )
    for inner, part in zip(tool.runs_tools, material.get("runs_tools", ()), strict=True):
        inner_prefix = f"{prefix}/{inner.name}"
        _append_tool_undeclared_entries(
            entries,
            agent_name=agent_name,
            prefix=inner_prefix,
            tool=inner,
            material=part["implementation"],
        )
        command_policy = getattr(inner.tool, "command_policy", None)
        policy_material = part.get("command_policy")
        if command_policy is not None and isinstance(policy_material, dict):
            entries.append(
                (
                    f"command_policy:{agent_name}/{inner_prefix}",
                    policy_material,
                    ("command_policy", _qualified_type_name(command_policy)),
                )
            )


def _undeclared_execution_identity_entries(
    *,
    registered_agent: runtime_records.RegisteredAgentState | None = None,
    registered_provider: runtime_records.RegisteredProvider | None = None,
    registered_environment: runtime_records.RegisteredEnvironment | None = None,
    runtime_hooks: tuple[runtime_records.RegisteredRuntimeHook, ...] = (),
    loop_policies: tuple[Any, ...] = (),
    loop_policy_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...] = (),
    runtime_version: str | None,
    process_identity: str,
    redactor: SecretRedactor,
) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    """Return `(component_name, process_scope, dedup_key)` for undeclared components."""
    entries: list[tuple[str, dict[str, Any], tuple[str, ...]]] = []
    if registered_agent is not None:
        agent_name = registered_agent.spec.name
        for index, tool in enumerate(registered_agent.tools.values()):
            material, _ = tool_execution_behavior_material(
                tool,
                index=index,
                runtime_version=runtime_version,
                process_identity=process_identity,
                redactor=redactor,
            )
            _append_tool_undeclared_entries(
                entries,
                agent_name=agent_name,
                prefix=tool.name,
                tool=tool,
                material=material,
            )
            command_policy = getattr(
                runtime_replay_profile_source(tool.tool),
                "command_policy",
                None,
            )
            if command_policy is not None:
                command_material, _ = _behavior_identity_material(
                    identity=tool.command_policy_execution_profile_identity,
                    value=command_policy,
                    runtime_version=runtime_version,
                    process_identity=process_identity,
                    slot=f"command-policy:{tool.name}",
                    cayu_owned_material=_secret_safe_cayu_owned_material(
                        _cayu_policy_material(command_policy),
                        redactor=redactor,
                    ),
                )
                entries.append(
                    (
                        f"command_policy:{agent_name}/{tool.name}",
                        command_material,
                        ("command_policy", _qualified_type_name(command_policy)),
                    )
                )

        tool_policy = registered_agent.tool_policy
        tool_policy_material, _ = _behavior_identity_material(
            identity=registered_agent.tool_policy_execution_profile_identity,
            value=tool_policy,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot="tool-policy",
            cayu_owned_material=_secret_safe_cayu_owned_material(
                _cayu_policy_material(tool_policy),
                redactor=redactor,
            ),
        )
        _append_undeclared_tool_policy_entries(
            entries,
            policy=tool_policy,
            agent_name=agent_name,
            material=tool_policy_material,
        )

        from cayu.tools.exposure import AllRegisteredToolsExposurePolicy

        exposure_policy = registered_agent.tool_exposure_policy
        if type(exposure_policy) is not AllRegisteredToolsExposurePolicy:
            exposure_material, _ = _behavior_identity_material(
                identity=registered_agent.tool_exposure_policy_execution_profile_identity,
                value=exposure_policy,
                runtime_version=runtime_version,
                process_identity=process_identity,
                slot="tool-exposure-policy",
                cayu_owned_material=_secret_safe_cayu_owned_material(
                    _cayu_policy_material(exposure_policy),
                    redactor=redactor,
                ),
            )
            entries.append(
                (
                    f"tool_exposure_policy:{agent_name}/{type(exposure_policy).__name__}",
                    exposure_material,
                    ("tool_exposure_policy", _qualified_type_name(exposure_policy)),
                )
            )

        if len(registered_agent.loop_policies) != len(
            registered_agent.loop_policy_execution_profile_identities
        ):
            raise RuntimeError("Loop-policy execution-profile identities are inconsistent.")
        for index, (policy, identity) in enumerate(
            zip(
                registered_agent.loop_policies,
                registered_agent.loop_policy_execution_profile_identities,
                strict=True,
            )
        ):
            loop_material, _ = _behavior_identity_material(
                identity=identity,
                value=policy,
                runtime_version=runtime_version,
                process_identity=process_identity,
                slot=f"loop-policy:{index}",
            )
            entries.append(
                (
                    f"loop_policy:{agent_name}/{type(policy).__name__}",
                    loop_material,
                    ("loop_policy", _qualified_type_name(policy)),
                )
            )

        for index, hook in enumerate(registered_agent.runtime_hooks):
            hook_material, _ = _behavior_identity_material(
                identity=hook.execution_profile_identity,
                value=hook.hook,
                runtime_version=runtime_version,
                process_identity=process_identity,
                slot=f"runtime-hook:{index}:{hook.name}",
            )
            entries.append(
                (
                    f"runtime_hook:{agent_name}/{hook.name}",
                    hook_material,
                    ("runtime_hook", hook.name, _qualified_type_name(hook.hook)),
                )
            )

        request_model = _RequestModel(
            provider_name=(
                registered_provider.name
                if registered_provider is not None
                else (registered_agent.spec.provider_name or "")
            ),
            billing_provider_name=(
                None
                if registered_provider is None
                else registered_provider.provider.billing_provider_name
            ),
            model=registered_agent.spec.model,
        )
        context_slots: list[tuple[object, ExecutionProfileBehaviorIdentity | None, str]] = [
            (
                registered_agent.context_policy,
                registered_agent.context_policy_execution_profile_identity,
                "context-policy",
            )
        ]
        if registered_agent.context_overflow_policy is not None:
            context_slots.append(
                (
                    registered_agent.context_overflow_policy,
                    registered_agent.context_overflow_policy_execution_profile_identity,
                    "context-overflow-policy",
                )
            )
        for policy_obj, policy_identity, slot in context_slots:
            projected = _project_context_policy(
                policy_obj,
                identity=policy_identity,
                behavior_identities=registered_agent.context_behavior_execution_profile_identities,
                request_model=request_model,
                runtime_version=runtime_version,
                process_identity=process_identity,
                slot=slot,
                redactor=redactor,
            )
            found: list[dict[str, Any]] = []
            for section in (projected.selection, projected.recall, projected.compaction):
                _collect_process_local_materials(section, found)
            keeps: list[object] = []
            _collect_undeclared_window_keeps(
                policy_obj,
                behavior_identities=registered_agent.context_behavior_execution_profile_identities,
                out=keeps,
            )
            keep_iter = iter(keeps)
            context_leaves: list[object] = []
            _collect_undeclared_context_policy_leaves(
                policy_obj,
                behavior_identities=registered_agent.context_behavior_execution_profile_identities,
                out=context_leaves,
            )
            for item in found:
                item_slot = str(item.get("slot", ""))
                prefix = _CONTEXT_PROCESS_LOCAL_SLOT_PREFIXES.get(
                    item_slot,
                    "context_policy",
                )
                if item_slot == "context-window-keep":
                    keep_fn = next(keep_iter, None)
                    if keep_fn is not None:
                        short_name, discriminator = _callable_identity_parts(keep_fn)
                        entries.append(
                            (
                                f"{prefix}:{agent_name}/{short_name}",
                                item,
                                (prefix, discriminator),
                            )
                        )
                        continue
                if item_slot in {"context-policy", "context-overflow-policy"} and context_leaves:
                    for leaf in context_leaves:
                        short_name, discriminator = _callable_identity_parts(leaf)
                        entries.append(
                            (
                                f"{prefix}:{agent_name}/{short_name}",
                                item,
                                (prefix, discriminator),
                            )
                        )
                    continue
                qualified = str(item.get("component", ""))
                class_name = _short_component_class_name(qualified)
                entries.append(
                    (
                        f"{prefix}:{agent_name}/{class_name}",
                        item,
                        (prefix, qualified),
                    )
                )

    if len(loop_policies) != len(loop_policy_identities):
        raise RuntimeError("Loop-policy execution-profile identities are inconsistent.")
    for index, (policy, identity) in enumerate(
        zip(loop_policies, loop_policy_identities, strict=True)
    ):
        loop_material, _ = _behavior_identity_material(
            identity=identity,
            value=policy,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=f"loop-policy:{index}",
        )
        entries.append(
            (
                f"loop_policy:{type(policy).__name__}",
                loop_material,
                ("loop_policy", _qualified_type_name(policy)),
            )
        )

    for index, hook in enumerate(runtime_hooks):
        hook_material, _ = _behavior_identity_material(
            identity=hook.execution_profile_identity,
            value=hook.hook,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=f"runtime-hook:{index}:{hook.name}",
        )
        entries.append(
            (
                f"runtime_hook:{hook.name}",
                hook_material,
                ("runtime_hook", hook.name, _qualified_type_name(hook.hook)),
            )
        )

    if registered_provider is not None:
        material, _, _ = _provider_adapter_material(
            registered_provider=registered_provider,
            provider_name=registered_provider.name,
            runtime_version=runtime_version,
            process_identity=process_identity,
            redactor=redactor,
        )
        profile_provider = runtime_replay_profile_source(registered_provider.provider)
        entries.append(
            (
                f"provider:{registered_provider.name}",
                material,
                ("provider", _qualified_type_name(profile_provider)),
            )
        )

    if registered_environment is not None:
        env_material, _, _ = _environment_identity_material(
            registered_environment=registered_environment,
            execution_requirements={},
            runtime_version=runtime_version,
            process_identity=process_identity,
            redactor=redactor,
        )
        env_data = env_material["environment"]
        env_name = registered_environment.spec.name
        entries.append(
            (
                f"environment:{env_name}",
                env_data["behavior"],
                ("environment", env_name),
            )
        )
        runner_entry = env_data["runner"]
        if isinstance(runner_entry, dict) and registered_environment.environment.runner is not None:
            runner = registered_environment.environment.runner
            entries.append(
                (
                    f"runner:{env_name}/{type(runner).__name__}",
                    runner_entry,
                    ("runner", _qualified_type_name(runner)),
                )
            )
        factory_entry = env_data["factory"]
        if isinstance(factory_entry, dict) and registered_environment.factory_backed:
            factory = registered_environment.factory or registered_environment.environment
            entries.append(
                (
                    f"environment_factory:{env_name}/{type(factory).__name__}",
                    factory_entry,
                    ("environment_factory", _qualified_type_name(factory)),
                )
            )

    deduped: dict[tuple[str, str], tuple[str, ...]] = {}
    for name, material, dedup_key in entries:
        if (
            material.get("kind") == "process_local_unverifiable"
            and redactor.redact_text(name) == name
        ):
            deduped.setdefault((name, material["process_scope"]), dedup_key)
    return tuple((name, scope, deduped[(name, scope)]) for name, scope in sorted(deduped))


def undeclared_execution_identity_components(
    *,
    registered_agent: runtime_records.RegisteredAgentState | None = None,
    registered_provider: runtime_records.RegisteredProvider | None = None,
    registered_environment: runtime_records.RegisteredEnvironment | None = None,
    runtime_hooks: tuple[runtime_records.RegisteredRuntimeHook, ...] = (),
    loop_policies: tuple[Any, ...] = (),
    loop_policy_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...] = (),
    runtime_version: str | None,
    process_identity: str,
    redactor: SecretRedactor,
) -> tuple[tuple[str, str], ...]:
    """Public registration names and scope commitments, never implementation material.

    Only positive `process_local_unverifiable` evidence qualifies. Private built-in
    configuration is a different cause and must not be called a missing declaration.
    """
    return tuple(
        (name, scope)
        for name, scope, _ in _undeclared_execution_identity_entries(
            registered_agent=registered_agent,
            registered_provider=registered_provider,
            registered_environment=registered_environment,
            runtime_hooks=runtime_hooks,
            loop_policies=loop_policies,
            loop_policy_identities=loop_policy_identities,
            runtime_version=runtime_version,
            process_identity=process_identity,
            redactor=redactor,
        )
    )


def _behavior_identity_material(
    *,
    identity: ExecutionProfileBehaviorIdentity | None,
    value: object,
    runtime_version: str | None,
    process_identity: str,
    slot: str,
    cayu_owned_material: dict[str, Any] | None = None,
    process_local_instance_identity: str | None = None,
) -> tuple[dict[str, Any], bool]:
    if identity is not None:
        return {"kind": "application_versioned", **identity.model_dump(mode="json")}, False
    if cayu_owned_material is not None and runtime_version is not None:
        return (
            {
                "kind": "cayu_versioned",
                "component": _qualified_type_name(value),
                "behavior_version": "1",
                "implementation_version": "1",
                "configuration": cayu_owned_material,
            },
            False,
        )
    return (
        {
            "kind": "process_local_unverifiable",
            "component": _qualified_type_name(value),
            "process_scope": (
                _process_scope_identity(process_identity)
                if process_local_instance_identity is None
                else "exact_live_object"
            ),
            "slot": slot,
            **(
                {"instance_identity": process_local_instance_identity}
                if process_local_instance_identity is not None
                else {}
            ),
        },
        True,
    )


def _secret_safe_cayu_owned_material(
    material: dict[str, Any] | None,
    *,
    redactor: SecretRedactor,
) -> dict[str, Any] | None:
    """Keep inspectable material only when it is outside the workload-secret boundary."""

    if material is None:
        return None
    if redactor.redact_json(material) != material:
        # Hashing a redacted replacement would collapse distinct authority into
        # one identity. Fall back to exact app-local behavior identity instead.
        return None
    return material


def _validated_private_provider_options_material(
    material: Mapping[str, Any] | None,
    *,
    redactor: SecretRedactor,
) -> dict[str, Any]:
    """Detach the internal opaque-options commitment without trusting raw values."""

    if material is None or set(material) != {
        "public_projection",
        "private_configuration_hmac_sha256",
        "process_scope",
    }:
        raise ValueError("Private provider-options material is malformed.")
    public_projection = material["public_projection"]
    private_commitment = material["private_configuration_hmac_sha256"]
    process_scope = material["process_scope"]
    if type(public_projection) is not dict:
        raise TypeError("Private provider-options public projection must be a dictionary.")
    if not _is_lower_sha256(private_commitment) or not _is_lower_sha256(process_scope):
        raise ValueError("Private provider-options commitments are malformed.")
    safe_public_projection = _secret_safe_cayu_owned_material(
        public_projection,
        redactor=redactor,
    )
    return {
        **({} if safe_public_projection is None else {"public_projection": safe_public_projection}),
        "private_configuration_hmac_sha256": private_commitment,
        "process_scope": process_scope,
    }


def _is_lower_sha256(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _qualified_type_name(value: object) -> str:
    value_type = type(value)
    return f"{value_type.__module__}:{value_type.__qualname__}"


_ExecutionProfileMaterial = dict[str, Any] | None
_ExecutionProfileMaterialExtractor = Callable[[Any], _ExecutionProfileMaterial]


def _material_from_exact_type(
    value: object,
    extractors: dict[type[object], _ExecutionProfileMaterialExtractor],
) -> _ExecutionProfileMaterial:
    """Invoke only an extractor registered for the value's exact built-in type."""

    extractor = extractors.get(type(value))
    if extractor is None:
        return None
    return extractor(value)


@lru_cache(maxsize=1)
def _cayu_tool_material_extractors() -> dict[type[object], _ExecutionProfileMaterialExtractor]:
    # Imports stay lazy so this deep runtime module does not participate in the
    # public tool modules' import graph. Each unbound extractor is owned by the
    # component it describes; exact-type lookup prevents subclasses from
    # inheriting Cayu-versioned trust.
    from cayu.mcp.tools import McpToolAdapter
    from cayu.tools.browser import ScreenshotPageTool
    from cayu.tools.browser_session import BrowserSessionTool
    from cayu.tools.clock import CurrentTimeTool
    from cayu.tools.commands import ExecCommandTool
    from cayu.tools.files import (
        DeleteFileTool,
        EditFileTool,
        ListArtifactsTool,
        ListFilesTool,
        ReadFileTool,
        WriteFileTool,
    )
    from cayu.tools.git import GitChangesTool
    from cayu.tools.knowledge import (
        ListKnowledgeTool,
        ReadKnowledgeTool,
        RememberKnowledgeTool,
        SearchKnowledgeTool,
    )
    from cayu.tools.knowledge_lookup import FindKnowledgeTool
    from cayu.tools.knowledge_review_wait import KnowledgeReviewWaitTool
    from cayu.tools.named_checks import RunCheckTool
    from cayu.tools.patches import ApplyPatchTool
    from cayu.tools.plan import PlanTool
    from cayu.tools.search import SearchTextTool
    from cayu.tools.sleep_until import SleepUntilTool
    from cayu.tools.structured_commands import RunCommandTool
    from cayu.tools.user_input import UserInputTool
    from cayu.tools.web import WebFetchTool
    from cayu.tools.web_access import WebAccessRoutingTool

    tool_types = (
        ExecCommandTool,
        RunCheckTool,
        ApplyPatchTool,
        RunCommandTool,
        DeleteFileTool,
        EditFileTool,
        ListArtifactsTool,
        ListFilesTool,
        ReadFileTool,
        WriteFileTool,
        GitChangesTool,
        FindKnowledgeTool,
        ListKnowledgeTool,
        ReadKnowledgeTool,
        RememberKnowledgeTool,
        SearchKnowledgeTool,
        SearchTextTool,
        BrowserSessionTool,
        ScreenshotPageTool,
        UserInputTool,
        SleepUntilTool,
        CurrentTimeTool,
        KnowledgeReviewWaitTool,
        PlanTool,
        WebFetchTool,
        WebAccessRoutingTool,
        McpToolAdapter,
    )
    return {tool_type: tool_type._execution_profile_material for tool_type in tool_types}


def _cayu_tool_material(tool: object) -> dict[str, Any] | None:
    """Return bounded built-in behavior material, failing closed on opaque code."""

    # Subagent tools and any future built-in wrappers may embed application
    # runtimes, stores, or other executable collaborators. They remain
    # process-local until the application supplies a ToolSpec identity or a
    # bounded extractor is deliberately registered here and owned there.
    return _material_from_exact_type(tool, _cayu_tool_material_extractors())


@lru_cache(maxsize=1)
def _cayu_runner_material_extractors() -> dict[type[object], _ExecutionProfileMaterialExtractor]:
    from cayu.runners.docker import DockerRunner
    from cayu.runners.local import LocalRunner

    return {
        LocalRunner: LocalRunner._execution_profile_material,
        DockerRunner: DockerRunner._execution_profile_material,
    }


def _cayu_runner_material(runner: object) -> dict[str, Any] | None:
    """Return bounded adapter configuration for runners Cayu can identify safely."""

    # Remote SDK runners wrap opaque clients, transports, or provider modules.
    # Their application identity property remains the explicit portability seam.
    return _material_from_exact_type(runner, _cayu_runner_material_extractors())


@lru_cache(maxsize=1)
def _cayu_policy_material_extractors() -> dict[type[object], _ExecutionProfileMaterialExtractor]:
    from cayu.tools.command_policy import ProcessCommandPolicy
    from cayu.tools.exposure import (
        AllRegisteredToolsExposurePolicy,
        StaticToolExposurePolicy,
    )
    from cayu.tools.git_command_policy import GitCommandPolicy
    from cayu.tools.policy import (
        AllowAllToolPolicy,
        AlwaysRequireApprovalToolPolicy,
        EnvironmentScopedToolPolicy,
        ParameterConstrainedToolPolicy,
        StaticToolPolicy,
        TaintAwareToolPolicy,
    )
    from cayu.tools.setting_policy import SettingToolPolicy
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    policy_types = (
        SettingToolPolicy,
        AllowAllToolPolicy,
        AlwaysRequireApprovalToolPolicy,
        EnvironmentScopedToolPolicy,
        ParameterConstrainedToolPolicy,
        StaticToolPolicy,
        TaintAwareToolPolicy,
        ProcessCommandPolicy,
        GitCommandPolicy,
        StructuredCommandToolPolicy,
        AllRegisteredToolsExposurePolicy,
        StaticToolExposurePolicy,
    )
    return {policy_type: policy_type._execution_profile_material for policy_type in policy_types}


def _cayu_policy_material(
    policy: object, *, _seen: frozenset[int] = frozenset()
) -> dict[str, Any] | None:
    policy_id = id(policy)
    if policy_id in _seen:
        return None
    seen = _seen | {policy_id}

    from cayu.runtime.execution_identity import copy_execution_profile_behavior_identity
    from cayu.tools.policy import ApprovalFloorToolPolicy, GuardedToolPolicy, RequiredArguments
    from cayu.tools.policy_router import ToolPolicyRouter

    if type(policy) is ApprovalFloorToolPolicy:
        # The floor's reasons (a text, or a reason function's declared identity) and the inner
        # policy's own material or identity; a reason function without one stays process-local.
        floor: dict[str, Any] = {}
        for name, reason in sorted(policy.reasons.items()):
            if isinstance(reason, str):
                floor[name] = {"reason": reason}
                continue
            identity = copy_execution_profile_behavior_identity(
                getattr(reason, "execution_profile_identity", None)
            )
            if identity is None:
                return None
            floor[name] = {"identity": identity.model_dump(mode="json")}
        inner = _policy_component(policy.inner, _seen=seen)
        return None if inner is None else {"floor": floor, "inner": inner}

    if type(policy) is ToolPolicyRouter:
        # A route's own material or declared identity; the router adds only the routing.
        routed = {
            name: _policy_component(route, _seen=seen)
            for name, route in sorted(policy.routes.items())
        }
        default = _policy_component(policy.default, _seen=seen)
        if default is None or any(component is None for component in routed.values()):
            return None
        return {"routes": routed, "default": default}
    if type(policy) is GuardedToolPolicy:

        def component(value: object) -> dict[str, Any] | None:
            if type(value) is RequiredArguments:
                return {
                    "component": f"{type(value).__module__}:{type(value).__qualname__}",
                    "material": RequiredArguments._execution_profile_material(value),
                }
            return _policy_component(value, _seen=seen)

        downstream = component(policy.then)
        guards = [component(guard) for guard in policy.guards]
        if downstream is None or any(guard is None for guard in guards):
            return None
        return {"then": downstream, "guards": guards}
    from cayu.approvals.authorization_grant_policy import ToolAuthorizationGrantPolicy
    from cayu.approvals.tool_call_preauthorizations import PreauthorizedToolCallPolicy

    if type(policy) is ToolAuthorizationGrantPolicy or type(policy) is PreauthorizedToolCallPolicy:
        # Grant records are durable data, so only the policy's own configuration
        # and its downstream decision participate in the profile.
        material: dict[str, Any] = policy._execution_profile_material()
        if policy.then is None:
            return {**material, "then": None}
        then = _policy_component(policy.then, _seen=seen)
        return None if then is None else {**material, "then": then}
    return _material_from_exact_type(policy, _cayu_policy_material_extractors())


def _policy_component(
    value: object, *, _seen: frozenset[int] = frozenset()
) -> dict[str, Any] | None:
    from cayu.runtime.execution_identity import copy_execution_profile_behavior_identity

    material = _cayu_policy_material(value, _seen=_seen)
    if material is not None:
        return {
            "component": f"{type(value).__module__}:{type(value).__qualname__}",
            "material": material,
        }
    identity = copy_execution_profile_behavior_identity(
        getattr(value, "execution_profile_identity", None)
    )
    return None if identity is None else {"identity": identity.model_dump(mode="json")}


@dataclass(frozen=True)
class _ContextComponentMaterials:
    selection: dict[str, Any]
    recall: dict[str, Any]
    compaction: dict[str, Any]
    selection_process_local: bool = False
    recall_process_local: bool = False
    compaction_process_local: bool = False
    selection_application_versioned: bool = False
    recall_application_versioned: bool = False
    compaction_application_versioned: bool = False


@dataclass(frozen=True)
class _RequestModel:
    """The model a profile's requests go to, as a context policy looks it up."""

    provider_name: str
    billing_provider_name: str | None
    model: str


def _context_component_materials(
    *,
    registered_agent: runtime_records.RegisteredAgentState,
    request_model: _RequestModel,
    provider: ModelProvider | None,
    runtime_version: str | None,
    process_identity: str,
    redactor: SecretRedactor,
) -> _ContextComponentMaterials:
    context_policy, overflow_policy = registered_agent.session_context_policies(
        provider_name=request_model.provider_name,
        provider=provider,
        model=request_model.model,
    )
    primary = _project_context_policy(
        context_policy,
        identity=registered_agent.context_policy_execution_profile_identity,
        behavior_identities=(registered_agent.context_behavior_execution_profile_identities),
        request_model=request_model,
        runtime_version=runtime_version,
        process_identity=process_identity,
        slot="context-policy",
        redactor=redactor,
    )
    if overflow_policy is None:
        overflow = _ContextComponentMaterials(
            selection={"kind": "none", "version": 1},
            recall={"kind": "none", "version": 1},
            compaction={"kind": "none", "version": 1},
        )
    else:
        overflow = _project_context_policy(
            overflow_policy,
            identity=registered_agent.context_overflow_policy_execution_profile_identity,
            behavior_identities=(registered_agent.context_behavior_execution_profile_identities),
            request_model=request_model,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot="context-overflow-policy",
            redactor=redactor,
        )
    selection = {
        "primary": primary.selection,
        "overflow": overflow.selection,
    }
    child_session_context = registered_agent.child_session_context_contributor
    if child_session_context is not None:
        selection["child_session_context"] = child_session_context.configuration_material()
    return _ContextComponentMaterials(
        selection=selection,
        recall={"primary": primary.recall, "overflow": overflow.recall},
        compaction={"primary": primary.compaction, "overflow": overflow.compaction},
        selection_process_local=(
            primary.selection_process_local or overflow.selection_process_local
        ),
        recall_process_local=(primary.recall_process_local or overflow.recall_process_local),
        compaction_process_local=(
            primary.compaction_process_local or overflow.compaction_process_local
        ),
        selection_application_versioned=(
            primary.selection_application_versioned or overflow.selection_application_versioned
        ),
        recall_application_versioned=(
            primary.recall_application_versioned or overflow.recall_application_versioned
        ),
        compaction_application_versioned=(
            primary.compaction_application_versioned or overflow.compaction_application_versioned
        ),
    )


def _project_context_policy(
    policy: object,
    *,
    identity: ExecutionProfileBehaviorIdentity | None,
    behavior_identities: Mapping[int, ExecutionProfileBehaviorIdentity | None],
    request_model: _RequestModel,
    runtime_version: str | None,
    process_identity: str,
    slot: str,
    redactor: SecretRedactor,
) -> _ContextComponentMaterials:
    if identity is not None:
        entry, _ = _behavior_identity_material(
            identity=identity,
            value=policy,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=slot,
        )
        material = {"behavior": entry}
        return _ContextComponentMaterials(
            selection=material,
            recall=material,
            compaction=material,
            selection_application_versioned=True,
            recall_application_versioned=True,
            compaction_application_versioned=True,
        )

    projected = _cayu_context_policy_material(
        policy,
        behavior_identities=behavior_identities,
        request_model=request_model,
        process_identity=process_identity,
    )
    if projected is None:
        entry, _ = _behavior_identity_material(
            identity=None,
            value=policy,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=slot,
        )
        material = {"behavior": entry}
        return _ContextComponentMaterials(
            selection=material,
            recall=material,
            compaction=material,
            selection_process_local=True,
            recall_process_local=True,
            compaction_process_local=True,
        )

    selection_material = dict(projected.selection)
    recall_material = dict(projected.recall)
    compaction_material = dict(projected.compaction)
    if projected.selection_process_local:
        selection_material["process_scope"] = _process_scope_identity(process_identity)
        selection_material["slot"] = f"{slot}:selection"
    if projected.recall_process_local:
        recall_material["process_scope"] = _process_scope_identity(process_identity)
        recall_material["slot"] = f"{slot}:recall"
    if projected.compaction_process_local:
        compaction_material["process_scope"] = _process_scope_identity(process_identity)
        compaction_material["slot"] = f"{slot}:compaction"
    safe_selection = _secret_safe_cayu_owned_material(selection_material, redactor=redactor)
    safe_recall = _secret_safe_cayu_owned_material(recall_material, redactor=redactor)
    safe_compaction = _secret_safe_cayu_owned_material(compaction_material, redactor=redactor)
    private_selection = _process_local_private_material(
        selection_material,
        value=policy,
        process_identity=process_identity,
        slot=f"{slot}:selection",
    )
    private_recall = _process_local_private_material(
        recall_material,
        value=policy,
        process_identity=process_identity,
        slot=f"{slot}:recall",
    )
    private_compaction = _process_local_private_material(
        compaction_material,
        value=policy,
        process_identity=process_identity,
        slot=f"{slot}:compaction",
    )
    return _ContextComponentMaterials(
        selection=(private_selection if safe_selection is None else safe_selection),
        recall=(private_recall if safe_recall is None else safe_recall),
        compaction=(private_compaction if safe_compaction is None else safe_compaction),
        selection_process_local=(projected.selection_process_local or safe_selection is None),
        recall_process_local=(projected.recall_process_local or safe_recall is None),
        compaction_process_local=(projected.compaction_process_local or safe_compaction is None),
        selection_application_versioned=projected.selection_application_versioned,
        recall_application_versioned=projected.recall_application_versioned,
        compaction_application_versioned=projected.compaction_application_versioned,
    )


def _cayu_context_policy_material(
    policy: object,
    *,
    behavior_identities: Mapping[int, ExecutionProfileBehaviorIdentity | None],
    request_model: _RequestModel,
    process_identity: str,
) -> _ContextComponentMaterials | None:
    from cayu.context.adaptive import AdaptiveCompactionContextPolicy
    from cayu.context.base import (
        _DEFAULT_CHECKPOINT_COMPACTION_SUMMARY_PREFIX,
        CheckpointCompactionContextPolicy,
        DefaultContextPolicy,
        MessageWindowContextPolicy,
        RecentTurnsContextPolicy,
        UsageTriggeredContextPolicy,
    )
    from cayu.context.plan import PlanContextPolicy
    from cayu.memory.context import AutomaticRecallContextPolicy

    declared_identity = behavior_identities.get(id(policy))
    if declared_identity is not None:
        material = {
            "behavior": {
                "kind": "application_versioned",
                **declared_identity.model_dump(mode="json"),
            }
        }
        return _ContextComponentMaterials(
            selection=material,
            recall=material,
            compaction=material,
            selection_application_versioned=True,
            recall_application_versioned=True,
            compaction_application_versioned=True,
        )

    if type(policy) is DefaultContextPolicy:
        return _ContextComponentMaterials(
            selection={
                "kind": "default",
                "version": 1,
                "max_attachment_results": policy.max_attachment_results,
            },
            recall={"kind": "none", "version": 1},
            compaction={"kind": "none", "version": 1},
        )
    if type(policy) is MessageWindowContextPolicy:
        window_selection: dict[str, Any] = {
            "kind": "message_window",
            "version": 1,
            "max_messages": policy.max_messages,
            "preserve_system": policy.preserve_system,
            "max_attachment_results": policy.max_attachment_results,
            # Named only when set, so windows without it keep their profile identity.
            **({"keep_first_user_message": True} if policy.keep_first_user_message else {}),
        }
        keep_process_local = False
        keep_application_versioned = False
        if policy.keep is not None:
            # Named only when set, like keep_first_user_message.
            keep_identity = behavior_identities.get(id(policy.keep))
            window_selection["keep"], keep_process_local = _behavior_identity_material(
                identity=keep_identity,
                value=policy.keep,
                runtime_version=None,
                process_identity=process_identity,
                slot="context-window-keep",
            )
            keep_application_versioned = keep_identity is not None
        return _ContextComponentMaterials(
            selection=window_selection,
            recall={"kind": "none", "version": 1},
            compaction={"kind": "none", "version": 1},
            selection_process_local=keep_process_local,
            selection_application_versioned=keep_application_versioned,
        )
    if type(policy) is RecentTurnsContextPolicy:
        return _ContextComponentMaterials(
            selection={
                "kind": "recent_turns",
                "version": 1,
                "max_user_turns": policy.max_user_turns,
                "preserve_system": policy.preserve_system,
                "max_attachment_results": policy.max_attachment_results,
            },
            recall={"kind": "none", "version": 1},
            compaction={"kind": "none", "version": 1},
        )
    if type(policy) is AutomaticRecallContextPolicy:
        base = _cayu_context_policy_material(
            policy.base_policy,
            behavior_identities=behavior_identities,
            request_model=request_model,
            process_identity=process_identity,
        )
        if base is None:
            return None
        return _ContextComponentMaterials(
            selection=base.selection,
            recall={"base": base.recall, "automatic": policy.configuration_material()},
            compaction=base.compaction,
            selection_process_local=base.selection_process_local,
            recall_process_local=base.recall_process_local,
            compaction_process_local=base.compaction_process_local,
            selection_application_versioned=base.selection_application_versioned,
            recall_application_versioned=base.recall_application_versioned,
            compaction_application_versioned=base.compaction_application_versioned,
        )
    if type(policy) is PlanContextPolicy:
        base = _cayu_context_policy_material(
            policy.base_policy,
            behavior_identities=behavior_identities,
            request_model=request_model,
            process_identity=process_identity,
        )
        if base is None:
            return None
        return replace(base, selection={**policy.configuration_material(), "base": base.selection})
    if type(policy) is UsageTriggeredContextPolicy:
        base = _cayu_context_policy_material(
            policy.base_policy,
            behavior_identities=behavior_identities,
            request_model=request_model,
            process_identity=process_identity,
        )
        triggered = _cayu_context_policy_material(
            policy.triggered_policy,
            behavior_identities=behavior_identities,
            request_model=request_model,
            process_identity=process_identity,
        )
        if base is None or triggered is None:
            return None
        selection = {
            "kind": "usage_triggered",
            "version": 1,
            "base": base.selection,
            "triggered": triggered.selection,
            "min_input_tokens": policy.min_input_tokens,
            "trigger_estimated_context_tokens": policy.trigger_estimated_context_tokens,
            "reserved_output_tokens": policy.reserved_output_tokens,
            "verify_estimate_with_provider_count": policy.verify_estimate_with_provider_count,
            "provider_count_threshold_ratio": policy.provider_count_threshold_ratio,
            "provider_count_min_delta_tokens": policy.provider_count_min_delta_tokens,
            "min_total_tokens": policy.min_total_tokens,
            "sticky": policy.sticky,
        }
        return _ContextComponentMaterials(
            selection=selection,
            recall={"base": base.recall, "triggered": triggered.recall},
            compaction={"base": base.compaction, "triggered": triggered.compaction},
            selection_process_local=(
                base.selection_process_local or triggered.selection_process_local
            ),
            recall_process_local=(base.recall_process_local or triggered.recall_process_local),
            compaction_process_local=(
                base.compaction_process_local or triggered.compaction_process_local
            ),
            selection_application_versioned=(
                base.selection_application_versioned or triggered.selection_application_versioned
            ),
            recall_application_versioned=(
                base.recall_application_versioned or triggered.recall_application_versioned
            ),
            compaction_application_versioned=(
                base.compaction_application_versioned or triggered.compaction_application_versioned
            ),
        )
    if type(policy) is AdaptiveCompactionContextPolicy:
        compaction, compaction_process_local, compaction_application_versioned = (
            _checkpoint_compactor_material(
                policy.compactor,
                behavior_identities=behavior_identities,
                process_identity=process_identity,
            )
        )
        adaptive_selection = policy.configuration_material()
        model_limits = policy.bundled_model_limits(
            provider_name=request_model.provider_name,
            billing_provider_name=request_model.billing_provider_name,
            model=request_model.model,
        )
        if model_limits is not None:
            adaptive_selection["model_limits"] = model_limits
        return _ContextComponentMaterials(
            selection=adaptive_selection,
            recall={"kind": "none", "version": 1},
            compaction=compaction,
            compaction_process_local=compaction_process_local,
            compaction_application_versioned=compaction_application_versioned,
        )
    if type(policy) is CheckpointCompactionContextPolicy:
        private_summary_prefix = (
            policy.summary_prefix != _DEFAULT_CHECKPOINT_COMPACTION_SUMMARY_PREFIX
        )
        compaction, compaction_process_local, compaction_application_versioned = (
            _checkpoint_compactor_material(
                policy.compactor,
                behavior_identities=behavior_identities,
                process_identity=process_identity,
            )
        )
        selection: dict[str, Any] = {
            "kind": "checkpoint_compaction",
            "version": 2,
            "max_user_turns": policy.max_user_turns,
            "compact_after_messages": policy.compact_after_messages,
            "compact_after_estimated_context_tokens": (
                policy.compact_after_estimated_context_tokens
            ),
            "max_recent_context_tokens": policy.max_recent_context_tokens,
            "reserved_output_tokens": policy.reserved_output_tokens,
            "summary_prefix": (
                {
                    "kind": "process_local_private_configuration",
                    "configuration_hmac_sha256": (
                        _process_local_configuration_commitment(
                            {"summary_prefix": policy.summary_prefix},
                            process_identity=process_identity,
                            field_name="checkpoint_summary_prefix_private_configuration",
                        )
                    ),
                }
                if private_summary_prefix
                else {"kind": "cayu_default", "version": 1}
            ),
            "max_attachment_results": policy.max_attachment_results,
        }
        if policy.reserved_summary_tokens:
            # Preserve the existing fingerprint when the opt-in headroom is zero.
            selection["reserved_summary_tokens"] = policy.reserved_summary_tokens
        if not policy.enforce_recent_context_target:
            # The opt-in is an execution-semantic change; strict defaults retain
            # their historical selection identity.
            selection["enforce_recent_context_target"] = False
            # Version 2 continues an unfinished prefix toward the best-effort
            # target, so a session paused under version 1 resumes only by
            # explicit profile adoption, not silently with more compactor calls.
            selection["best_effort_target_version"] = 2
        if policy.compact_after_estimated_context_tokens is not None:
            selection["max_compaction_passes"] = policy.max_compaction_passes
        return _ContextComponentMaterials(
            selection=selection,
            recall={"kind": "none", "version": 1},
            compaction=compaction,
            selection_process_local=private_summary_prefix,
            compaction_process_local=compaction_process_local,
            compaction_application_versioned=compaction_application_versioned,
        )
    return None


def _checkpoint_compactor_material(
    compactor: object,
    *,
    behavior_identities: Mapping[int, ExecutionProfileBehaviorIdentity | None],
    process_identity: str,
) -> tuple[dict[str, Any], bool, bool]:
    """A checkpoint compactor's material, and whether it is process-local or app-versioned."""

    from cayu.context.base import TranscriptDigestCompactor

    compactor_identity = behavior_identities.get(id(compactor))
    if type(compactor) is TranscriptDigestCompactor:
        compaction: dict[str, Any] = {
            "kind": "transcript_digest",
            "version": 2,
            "max_summary_chars": compactor.max_summary_chars,
        }
        compaction_process_local = False
    elif (
        built_in_compactor := _cayu_compactor_material(
            compactor,
            behavior_identities=behavior_identities,
            process_identity=process_identity,
        )
    ) is not None:
        compaction = built_in_compactor
        compaction_process_local = _material_contains_process_local_identity(compaction)
    elif compactor_identity is None:
        compaction, _ = _behavior_identity_material(
            identity=None,
            value=compactor,
            runtime_version=None,
            process_identity=process_identity,
            slot="context-compactor",
        )
        compaction_process_local = True
    else:
        compaction = {
            "kind": "application_versioned",
            **compactor_identity.model_dump(mode="json"),
        }
        compaction_process_local = False
    return (
        compaction,
        compaction_process_local,
        compactor_identity is not None or _material_contains_application_identity(compaction),
    )


def _material_contains_application_identity(value: object) -> bool:
    if type(value) is dict:
        material = cast("dict[object, object]", value)
        if material.get("kind") == "application_versioned":
            return True
        return any(_material_contains_application_identity(item) for item in material.values())
    if type(value) is list:
        return any(_material_contains_application_identity(item) for item in value)
    return False


def _material_contains_process_local_identity(value: object) -> bool:
    if type(value) is dict:
        material = cast("dict[object, object]", value)
        if material.get("kind") in {
            "process_local_private_configuration",
            "process_local_unverifiable",
        }:
            return True
        return any(_material_contains_process_local_identity(item) for item in material.values())
    if type(value) is list:
        return any(_material_contains_process_local_identity(item) for item in value)
    return False


def _process_local_configuration_commitment(
    value: object,
    *,
    process_identity: str,
    field_name: str,
) -> str:
    return hmac.new(
        process_identity.encode("utf-8"),
        canonical_durable_json_bytes(value, field_name),
        sha256,
    ).hexdigest()


def _process_local_private_material(
    material: object,
    *,
    value: object,
    process_identity: str,
    slot: str,
) -> dict[str, Any]:
    """Bind private configuration exactly without retaining its raw representation."""

    return {
        "kind": "process_local_private_configuration",
        "component": _qualified_type_name(value),
        "process_scope": _process_scope_identity(process_identity),
        "slot": slot,
        "configuration_hmac_sha256": _process_local_configuration_commitment(
            material,
            process_identity=process_identity,
            field_name=f"{slot}_private_configuration",
        ),
    }


def _process_local_object_material(
    value: object,
    *,
    process_identity: str,
    slot: str,
) -> dict[str, Any]:
    return {
        "kind": "process_local_unverifiable",
        "component": _qualified_type_name(value),
        "process_scope": _process_scope_identity(process_identity),
        "slot": slot,
        "instance_hmac_sha256": _process_local_configuration_commitment(
            {"object_id": str(id(value))},
            process_identity=process_identity,
            field_name=f"{slot}_instance",
        ),
    }


def _cayu_compactor_material(
    compactor: object,
    *,
    behavior_identities: Mapping[int, ExecutionProfileBehaviorIdentity | None],
    process_identity: str,
) -> dict[str, Any] | None:
    """Identify transparent built-in compactors without retaining prompt content.

    The retry policy and the provider's timeouts decide how often and how long a
    summary call runs, not what it summarizes, so they stay out.
    """

    from cayu.context.base import (
        ModelCompactor,
        PromptCacheCompactor,
        TranscriptDigestCompactor,
    )

    if type(compactor) is TranscriptDigestCompactor:
        return {
            "kind": "transcript_digest",
            "version": 2,
            "max_summary_chars": compactor.max_summary_chars,
        }
    if type(compactor) is ModelCompactor:
        default_prompt = (
            "You summarize prior agent session context for a future model call. "
            "Return only the compact summary. Do not call tools."
        )
        provider = _nested_provider_material(
            compactor.provider,
            behavior_identities=behavior_identities,
            process_identity=process_identity,
            slot="model-compactor-provider",
        )
        material = {
            "kind": "model_compactor",
            "version": _MODEL_COMPACTOR_MATERIAL_VERSION,
            "provider": provider,
            "provider_name": compactor._provider_snapshot.provider_name,
            "pricing_provider_name": compactor._provider_snapshot.pricing_provider_name,
            "usage_dialect": compactor._provider_snapshot.usage_dialect.value,
            "model": compactor.model,
            "max_input_chars": compactor.max_input_chars,
            "max_hierarchy_calls": compactor.max_hierarchy_calls,
        }
        if compactor.retry_empty_summaries:
            material["retry_empty_summaries"] = True
        if compactor.system_prompt != default_prompt or compactor.options:
            material["private_configuration"] = {
                "kind": "process_local_private_configuration",
                "configuration_hmac_sha256": _process_local_configuration_commitment(
                    {
                        "system_prompt": compactor.system_prompt,
                        "options": compactor.options,
                    },
                    process_identity=process_identity,
                    field_name="model_compactor_private_configuration",
                ),
            }
        return material
    if type(compactor) is PromptCacheCompactor:
        default_instruction = (
            "Summarize the conversation above so a future agent step can continue "
            "with the important context. Preserve concrete user requests, decisions, "
            "files or resources mentioned, tool results, errors, and pending work. "
            "Do not invent facts. Keep the summary concise but specific. "
            "Do not call tools. Return only the summary text."
        )
        provider = _nested_provider_material(
            compactor.provider,
            behavior_identities=behavior_identities,
            process_identity=process_identity,
            slot="prompt-cache-compactor-provider",
        )
        fallback_identity = behavior_identities.get(id(compactor._fallback))
        fallback = (
            {
                "kind": "application_versioned",
                **fallback_identity.model_dump(mode="json"),
            }
            if fallback_identity is not None
            else _cayu_compactor_material(
                compactor._fallback,
                behavior_identities=behavior_identities,
                process_identity=process_identity,
            )
        )
        if fallback is None:
            fallback = _process_local_object_material(
                compactor._fallback,
                process_identity=process_identity,
                slot="prompt-cache-fallback",
            )
        material = {
            "kind": "prompt_cache_compactor",
            "version": _PROMPT_CACHE_COMPACTOR_MATERIAL_VERSION,
            "provider": provider,
            "provider_name": compactor._provider_snapshot.provider_name,
            "pricing_provider_name": compactor._provider_snapshot.pricing_provider_name,
            "usage_dialect": compactor._provider_snapshot.usage_dialect.value,
            "fallback": fallback,
        }
        if (
            compactor.options
            or compactor.model is not None
            or compactor.compaction_instruction != default_instruction
        ):
            material["private_configuration"] = {
                "kind": "process_local_private_configuration",
                "configuration_hmac_sha256": _process_local_configuration_commitment(
                    {
                        "options": compactor.options,
                        "model": compactor.model,
                        "compaction_instruction": compactor.compaction_instruction,
                    },
                    process_identity=process_identity,
                    field_name="prompt_cache_compactor_private_configuration",
                ),
            }
        return material
    return None


def _provider_adapter_material(
    *,
    registered_provider: runtime_records.RegisteredProvider | None,
    provider_name: str,
    runtime_version: str | None,
    process_identity: str,
    redactor: SecretRedactor,
) -> tuple[dict[str, Any], bool, bool]:
    if registered_provider is None:
        return {"kind": "structural_target_only", "provider_name": provider_name}, False, False
    profile_provider = runtime_replay_profile_source(registered_provider.provider)
    provider_material = _cayu_provider_material(profile_provider)
    safe_provider_material = _secret_safe_cayu_owned_material(provider_material, redactor=redactor)
    if provider_material is not None and safe_provider_material is None:
        entry = _process_local_private_material(
            provider_material,
            value=profile_provider,
            process_identity=process_identity,
            slot=f"model-provider:{registered_provider.name}",
        )
        process_local = True
    else:
        entry, process_local = _behavior_identity_material(
            identity=registered_provider.execution_profile_identity,
            value=profile_provider,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=f"model-provider:{registered_provider.name}",
            cayu_owned_material=safe_provider_material,
        )
    return entry, process_local, registered_provider.execution_profile_identity is not None


def _failover_execution_mode(
    registered: runtime_records.RegisteredProvider,
) -> Literal["synchronous", "background"]:
    mode = registered.provider.provider_operation_mode
    if type(mode) is not ProviderOperationMode or mode not in {
        ProviderOperationMode.SYNCHRONOUS,
        ProviderOperationMode.BACKGROUND,
    }:
        raise ValueError("Failover requires a supported typed execution mode.")
    return "synchronous" if mode is ProviderOperationMode.SYNCHRONOUS else "background"


@dataclass(frozen=True, slots=True, repr=False)
class ModelFailoverProfileResolution:
    """Frozen candidate configuration, not authority to dispatch any candidate.

    Registered collaborators are deliberately retained by identity like those
    in InvocationContext. Value profiles are detached. The stage owner still
    requires the admitted root context and exact durable predecessor.
    """

    plan: ModelFailoverPlan
    candidate_profiles: tuple[ExecutionProfileIdentity, ...]
    registered_providers: tuple[runtime_records.RegisteredProvider, ...]

    def __post_init__(self) -> None:
        plan = ModelFailoverPlan.model_validate(self.plan)
        profiles = _copy_failover_candidate_profiles(self.candidate_profiles)
        if type(self.registered_providers) is not tuple or len(self.registered_providers) != len(
            plan.candidates
        ):
            raise ValueError("Failover requires one registered collaborator per candidate.")
        for target, registered in zip(plan.candidates, self.registered_providers, strict=True):
            if type(registered) is not runtime_records.RegisteredProvider:
                raise TypeError("Failover requires exact registered provider snapshots.")
            if registered.name != target.provider_name:
                raise ValueError("Failover provider registration conflicts with its target.")
            if _failover_execution_mode(registered) != target.execution_mode:
                raise ValueError("Failover provider execution mode changed after admission.")
        bind_model_failover_execution_profile(plan=plan, candidate_profiles=profiles)
        object.__setattr__(self, "plan", plan)
        object.__setattr__(self, "candidate_profiles", profiles)

    @property
    def profile(self) -> ExecutionProfileIdentity:
        return bind_model_failover_execution_profile(
            plan=self.plan, candidate_profiles=self.candidate_profiles
        )

    def __repr__(self) -> str:
        return "ModelFailoverProfileResolution(<resolved>)"


def resolve_model_failover_execution_profile(
    *,
    policy: ModelFailoverPolicy,
    primary: ModelTarget,
    registered_primary: runtime_records.RegisteredProvider,
    resolve_provider: Callable[[str], runtime_records.RegisteredProvider],
    resolve_candidate_profile: Callable[
        [runtime_records.RegisteredProvider, str], ExecutionProfileIdentity
    ],
    redactor: SecretRedactor,
) -> ModelFailoverProfileResolution:
    """Resolve the ordered configuration through the ordinary profile builder.

    Resolve all registrations before invoking adapter/profile callbacks, so a
    callback cannot replace a later candidate's registered collaborator. This
    does not replace full request preflight or the final per-attempt dispatch
    fence, and does not probe providers or change the configured root target.
    """

    policy = copy_model_failover_policy(policy)
    targets = policy.resolve_targets(primary)
    for target in targets:
        for value in (target.provider_name, target.model):
            if redactor.redact_text(value) != value:
                raise never_starts(
                    ValueError("Failover target identity contains a workload secret.")
                )
    providers = (
        registered_primary,
        *(resolve_provider(item.provider_name) for item in targets[1:]),
    )
    for target, registered in zip(targets, providers, strict=True):
        if type(registered) is not runtime_records.RegisteredProvider:
            raise TypeError("Failover requires exact registered provider snapshots.")
        if registered.name != target.provider_name:
            raise missing_here(
                ValueError("Failover provider registration conflicts with its target.")
            )
    modes = tuple(_failover_execution_mode(registered) for registered in providers)
    if len(set(modes)) != 1:
        raise missing_here(
            ValueError("Failover candidates must preserve the primary execution mode.")
        )
    profiles = _copy_failover_candidate_profiles(
        tuple(
            resolve_candidate_profile(registered, target.model)
            for target, registered in zip(targets, providers, strict=True)
        )
    )
    plan = ModelFailoverPlan(
        candidates=tuple(
            ModelFailoverCandidate(
                provider_name=target.provider_name,
                model=target.model,
                execution_profile_fingerprint=profile.fingerprint,
                execution_mode=mode,
            )
            for target, profile, mode in zip(targets, profiles, modes, strict=True)
        ),
        max_total_attempts=policy.max_total_attempts,
    )
    return ModelFailoverProfileResolution(
        plan=plan, candidate_profiles=profiles, registered_providers=providers
    )


def reconstruct_model_failover_execution_profile(
    *,
    expected_profile: ExecutionProfileIdentity,
    resolve_provider: Callable[[str], runtime_records.RegisteredProvider],
    resolve_candidate_profile: Callable[
        [runtime_records.RegisteredProvider, str], ExecutionProfileIdentity
    ],
    redactor: SecretRedactor,
) -> ModelFailoverProfileResolution:
    """Rebuild live candidates from the admitted plan, never current default routing.

    The caller owns the stored profile's provenance and continuation admission.
    This function checks configuration equality only, and grants no dispatch.
    Candidate callbacks use the ordinary continuation profile owner, including
    its recorded prompt/finalization material and live registration comparisons.
    """

    if type(expected_profile) is not ExecutionProfileIdentity:
        raise TypeError("Failover reconstruction requires an exact execution profile.")
    expected = cast(
        "ExecutionProfileIdentity",
        revalidate_model_input(expected_profile, ExecutionProfileIdentity),
    )
    binding = expected.model_failover
    if binding is None:
        raise ValueError("Execution profile has no admitted failover plan.")
    targets = tuple(
        ModelTarget(provider_name=item.provider_name, model=item.model)
        for item in binding.plan.candidates
    )
    for target in targets:
        if any(
            redactor.redact_text(value) != value for value in (target.provider_name, target.model)
        ):
            raise ValueError("Failover target identity contains a workload secret.")
    resolution = resolve_model_failover_execution_profile(
        policy=ModelFailoverPolicy(
            fallbacks=targets[1:], max_total_attempts=binding.plan.max_total_attempts
        ),
        primary=targets[0],
        registered_primary=resolve_provider(targets[0].provider_name),
        resolve_provider=resolve_provider,
        resolve_candidate_profile=resolve_candidate_profile,
        redactor=redactor,
    )
    if resolution.profile != expected:
        raise ValueError(
            "Reconstructed failover configuration conflicts with the admitted profile."
        )
    return resolution


def _copy_failover_candidate_profiles(
    profiles: tuple[ExecutionProfileIdentity, ...],
) -> tuple[ExecutionProfileIdentity, ...]:
    if type(profiles) is not tuple or not 2 <= len(profiles) <= 8:
        raise ValueError("Failover requires two to eight resolved profiles.")
    if any(type(profile) is not ExecutionProfileIdentity for profile in profiles):
        raise TypeError("Failover requires resolved execution profiles.")
    return tuple(
        cast("ExecutionProfileIdentity", revalidate_model_input(profile, ExecutionProfileIdentity))
        for profile in profiles
    )


def bind_model_failover_execution_profile(
    *,
    plan: ModelFailoverPlan,
    candidate_profiles: tuple[ExecutionProfileIdentity, ...],
) -> ExecutionProfileIdentity:
    """Bind an ordered resolved plan without changing root tool/environment authority.

    Candidate profiles are resolved by the ordinary admission owner *without*
    failover applied. Binding after resolution avoids circular fingerprints and
    preserves every candidate's adapter/options/capability identity, including
    process-local strength. This is preparation, not a live profile replacement.
    """

    plan = ModelFailoverPlan.model_validate(plan)
    candidate_profiles = _copy_failover_candidate_profiles(candidate_profiles)
    if len(candidate_profiles) != len(plan.candidates):
        raise ValueError("Failover requires one resolved profile per candidate.")
    strengths = set()
    validated_profiles = []
    for candidate, profile in zip(plan.candidates, candidate_profiles, strict=True):
        validated_profiles.append(profile)
        if profile.fingerprint != candidate.execution_profile_fingerprint or profile.component(
            ExecutionProfileComponentClass.PROVIDER_TARGET
        ) != execution_profile_provider_target_component(candidate.provider_name, candidate.model):
            raise ValueError("Failover candidate conflicts with its resolved execution profile.")
        for component in profile.components:
            if component.availability is not ExecutionProfileIdentityAvailability.AVAILABLE:
                raise ValueError("Failover cannot freeze an unavailable execution profile.")
            strengths.add(component.strength)
    primary = validated_profiles[0]
    component_class = ExecutionProfileComponentClass.PROVIDER_REQUEST_POLICY
    strength = (
        ExecutionProfileIdentityStrength.PROCESS_LOCAL
        if ExecutionProfileIdentityStrength.PROCESS_LOCAL in strengths
        else (
            ExecutionProfileIdentityStrength.APPLICATION_VERSIONED
            if ExecutionProfileIdentityStrength.APPLICATION_VERSIONED in strengths
            else ExecutionProfileIdentityStrength.STRUCTURAL
        )
    )
    return execution_profile_with_model_failover(
        primary,
        ModelFailoverProfileBinding(
            plan=plan,
            candidate_profiles=tuple(
                ModelFailoverCandidateProfile.model_validate(profile.model_dump(mode="json"))
                for profile in validated_profiles
            ),
            primary_request_policy=primary.component(component_class),
            strength=strength,
        ),
    )


def resolve_provider_adapter_component(
    *,
    registered_provider: runtime_records.RegisteredProvider,
    runtime_version: str | None,
    process_identity: str,
    redactor: SecretRedactor,
) -> ExecutionProfileComponentIdentity:
    """Resolve live provider semantics using the ordinary admission owner."""
    material, process_local, application_versioned = _provider_adapter_material(
        registered_provider=registered_provider,
        provider_name=registered_provider.name,
        runtime_version=runtime_version,
        process_identity=process_identity,
        redactor=redactor,
    )
    return execution_profile_provider_adapter_component(
        material, process_local=process_local, application_versioned=application_versioned
    )


def _nested_provider_material(
    provider: object,
    *,
    behavior_identities: Mapping[int, ExecutionProfileBehaviorIdentity | None],
    process_identity: str,
    slot: str,
) -> dict[str, Any]:
    identity = behavior_identities.get(id(provider))
    if identity is not None:
        material = {
            "kind": "application_versioned",
            **identity.model_dump(mode="json"),
        }
    else:
        built_in = _cayu_provider_material(provider)
        material = (
            built_in
            if built_in is not None
            else _process_local_object_material(
                provider,
                process_identity=process_identity,
                slot=slot,
            )
        )
    return material


@lru_cache(maxsize=1)
def _cayu_provider_material_extractors() -> dict[
    type[object], tuple[str, int, _ExecutionProfileMaterialExtractor]
]:
    """Runtime owns the closed trust set and material schema versions."""
    from cayu.evals.testing import ScriptedModelProvider
    from cayu.evals.testing import _execution_profile_material as extract_0
    from cayu.providers.anthropic import AnthropicProvider
    from cayu.providers.anthropic import _execution_profile_material as extract_3
    from cayu.providers.bedrock import BedrockProvider
    from cayu.providers.bedrock import _execution_profile_material as extract_4
    from cayu.providers.chat_completions import ChatCompletionsProvider
    from cayu.providers.chat_completions import _execution_profile_material as extract_2
    from cayu.providers.demo import DemoModelProvider
    from cayu.providers.demo import _execution_profile_material as extract_6
    from cayu.providers.gateway import GatewayProvider
    from cayu.providers.gateway import _execution_profile_material as extract_7
    from cayu.providers.openai import OpenAIProvider
    from cayu.providers.openai import _execution_profile_material as extract_1
    from cayu.runtime._tool_call_proposals import ToolCallProposalProvider
    from cayu.runtime._tool_call_proposals import _execution_profile_material as extract_5

    return {
        ScriptedModelProvider: ("scripted-model-provider", 1, extract_0),
        OpenAIProvider: ("openai-responses", 7, extract_1),
        ChatCompletionsProvider: ("chat-completions", 4, extract_2),
        AnthropicProvider: ("anthropic-messages", 3, extract_3),
        BedrockProvider: ("bedrock-converse-stream", 3, extract_4),
        ToolCallProposalProvider: ("tool-call-proposal", 1, extract_5),
        DemoModelProvider: ("demo", 1, extract_6),
        GatewayProvider: ("cayu-gateway-chat-completions", 2, extract_7),
    }


def _cayu_provider_material(provider: object) -> dict[str, Any] | None:
    entry = _cayu_provider_material_extractors().get(type(provider))
    if entry is None:
        # Other subclasses, subscription/Vertex adapters, and other opaque
        # providers need application-declared identity or remain process-local.
        return None
    adapter, version, extract = entry
    material = extract(provider)
    if material is None:
        return None
    if "adapter" in material or "version" in material:
        raise ValueError("Provider material cannot replace runtime schema identity.")
    return {"adapter": adapter, "version": version, **material}


@lru_cache(maxsize=1)
def _providers_with_superseded_process_local_identity() -> frozenset[type[object]]:
    """Built-in providers that earlier Cayu builds could identify only per process."""
    from cayu.providers.gateway import GatewayProvider

    return frozenset({GatewayProvider})


def provider_identity_supersedes_process_local(
    *,
    expected_profile: ExecutionProfileIdentity,
    candidate_profile: ExecutionProfileIdentity,
    registered_provider: runtime_records.RegisteredProvider,
) -> bool:
    """Whether a stored opaque provider adapter can be an earlier build's identity
    for the provider now registered.

    The stored fingerprint commits to a private per-process key, so it can never
    be re-derived. This proves the shape only: the stored adapter was opaque and
    the live provider is one of the listed built-ins with Cayu-versioned identity
    and no application declaration. The caller still requires every other
    component, the provider target included, to be unchanged.
    """

    if (
        registered_provider.execution_profile_identity is not None
        or expected_profile.model_failover is not None
        or candidate_profile.model_failover is not None
    ):
        return False
    source = runtime_replay_profile_source(registered_provider.provider)
    if type(source) not in _providers_with_superseded_process_local_identity():
        return False
    if getattr(source, "api", None) != "chat_completions":
        # Earlier builds spoke only Chat Completions, so theirs is never this identity.
        return False
    if _cayu_provider_material(source) is None:
        return False
    component_class = ExecutionProfileComponentClass.PROVIDER_ADAPTER
    try:
        expected = expected_profile.component(component_class)
        candidate = candidate_profile.component(component_class)
    except KeyError:
        return False
    return (
        expected.strength is ExecutionProfileIdentityStrength.PROCESS_LOCAL
        and candidate.strength is ExecutionProfileIdentityStrength.STRUCTURAL
    )


def require_historical_artifact_environment(
    *,
    profile: ExecutionProfileIdentity,
    registered_environment: runtime_records.RegisteredEnvironment | None,
    registered_agent: runtime_records.RegisteredAgentState,
    runtime_version: str | None,
    process_identity: str,
    redactor: SecretRedactor,
) -> None:
    """Authenticate static artifact resolution without launching the source."""
    from cayu.execution_profiles import (
        _available_component,
    )
    from cayu.runtime.execution_profiles import (
        _aggregate_identity_strength,
    )

    if (
        registered_environment is None
        or registered_environment.factory_backed
        or type(registered_environment.environment.artifact_store) is not LocalArtifactStore
    ):
        raise ValueError("Historical resources require a qualified static artifact environment.")
    material, process_local, application_versioned = _environment_identity_material(
        registered_environment=registered_environment,
        execution_requirements=registered_agent.execution_requirements.model_dump(mode="json"),
        runtime_version=runtime_version,
        process_identity=process_identity,
        redactor=redactor,
    )
    expected = _available_component(
        ExecutionProfileComponentClass.EXECUTION_ENVIRONMENT,
        _aggregate_identity_strength(
            process_local=process_local, application_versioned=application_versioned
        ),
        material,
    )
    if profile.component(ExecutionProfileComponentClass.EXECUTION_ENVIRONMENT) != expected:
        raise ValueError("Historical artifact environment identity is unavailable.")


def _environment_identity_material(
    *,
    registered_environment: runtime_records.RegisteredEnvironment | None,
    execution_requirements: dict[str, Any],
    runtime_version: str | None,
    process_identity: str,
    redactor: SecretRedactor,
) -> tuple[dict[str, Any], bool, bool]:
    if registered_environment is None:
        return (
            {
                "environment": None,
                "execution_requirements": execution_requirements,
            },
            False,
            False,
        )
    environment = registered_environment.environment
    factory_managed = registered_environment.factory_backed
    application_versioned = registered_environment.spec.execution_profile_identity is not None
    environment_entry, process_local = _behavior_identity_material(
        identity=registered_environment.spec.execution_profile_identity,
        value=environment,
        runtime_version=runtime_version,
        process_identity=process_identity,
        slot=f"environment:{registered_environment.spec.name}",
    )
    runner_entry = None
    if environment.runner is not None:
        runner_entry, runner_process_local = _behavior_identity_material(
            identity=registered_environment.runner_execution_profile_identity,
            value=environment.runner,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=f"runner:{registered_environment.spec.name}",
            cayu_owned_material=_secret_safe_cayu_owned_material(
                _cayu_runner_material(environment.runner),
                redactor=redactor,
            ),
        )
        process_local |= runner_process_local
        application_versioned |= (
            registered_environment.runner_execution_profile_identity is not None
        )
    factory_entry = None
    if registered_environment.factory_backed:
        factory = registered_environment.factory or environment
        factory_entry, factory_process_local = _behavior_identity_material(
            identity=registered_environment.factory_execution_profile_identity,
            value=factory,
            runtime_version=runtime_version,
            process_identity=process_identity,
            slot=f"environment-factory:{registered_environment.spec.name}",
        )
        process_local |= factory_process_local
        application_versioned |= (
            registered_environment.factory_execution_profile_identity is not None
        )
    lifecycle_policy = registered_environment.spec.lifecycle_policy
    lifecycle = None if lifecycle_policy is None else lifecycle_policy.configuration_material()
    return (
        {
            "environment": {
                "name": registered_environment.spec.name,
                **(
                    {
                        "local_artifact_store": local_artifact_store_profile_identity(
                            environment.artifact_store
                        )
                    }
                    if type(environment.artifact_store) is LocalArtifactStore
                    else {}
                ),
                "behavior": environment_entry,
                "factory_backed": registered_environment.factory_backed,
                "factory": factory_entry,
                **(
                    {"factory_secret_resolution_scope": "static"}
                    if registered_environment.factory_backed
                    and registered_environment.factory_secret_resolution_scope == "static"
                    else {}
                ),
                "runner": runner_entry,
                "workspace_presence": (
                    "factory_managed"
                    if factory_managed
                    else ("present" if environment.workspace is not None else "none")
                ),
                "binding_presence": (
                    "factory_managed"
                    if factory_managed
                    else ("present" if environment.binding is not None else "none")
                ),
                "runner_presence": (
                    "factory_managed"
                    if factory_managed
                    else ("present" if environment.runner is not None else "none")
                ),
                **(
                    {}
                    if registered_environment.spec.workspace_checkpoint_policy is None
                    else {
                        "workspace_checkpoint_policy": registered_environment.spec.workspace_checkpoint_policy.configuration_material()
                    }
                ),
                # Present only once a lifecycle setting changes behaviour.
                **({"lifecycle_policy": lifecycle} if lifecycle else {}),
            },
            "execution_requirements": execution_requirements,
        },
        process_local,
        application_versioned,
    )
