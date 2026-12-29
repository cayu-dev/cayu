from __future__ import annotations

import hashlib
import inspect
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PlainSerializer,
    PlainValidator,
    PrivateAttr,
    field_validator,
    model_validator,
)

from cayu._knowledge_tool_supply import agent_knowledge_supply, is_knowledge_tool
from cayu._validation import (
    canonical_durable_json_bytes,
    collision_safe_json_object,
    copy_durable_json_object,
    copy_json_value,
    require_durable_clean_nonblank,
)
from cayu.agents import AgentAuthoringState
from cayu.configuration import CayuConfigSource
from cayu.context.footprints import (
    REQUEST_FOOTPRINT_CANONICALIZATION_VERSION,
    REQUEST_FOOTPRINT_SCHEMA_VERSION,
)
from cayu.environments.admission import ExecutionRequirements
from cayu.environments.base import NO_ENVIRONMENT
from cayu.managed_settings import ManagedSetting
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.tools._terminal_bounds import application_tool_declares_no_bound
from cayu.tools.catalogue import ToolExecutionContract
from cayu.tools.policy import (
    AllowAllToolPolicy,
    AllowlistRule,
    AlwaysRequireApprovalToolPolicy,
    ApprovalFloorToolPolicy,
    DenyPatternRule,
    EnvironmentScopedToolPolicy,
    EveryCallRule,
    GuardedToolPolicy,
    ParameterConstrainedToolPolicy,
    RequiredAllowlistRule,
    RequiredArguments,
    RequiredFieldRule,
    StaticToolPolicy,
    TaintAwareToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
)
from cayu.tools.policy_router import ToolPolicyRouter, taint_policies
from cayu.tools.result_projection import (
    ArtifactExternalizingToolResultPolicy,
    ToolResultProjectionPolicy,
)
from cayu.tools.setting_policy import SettingToolPolicy
from cayu.workspaces.branches import (
    WorkspaceBranchCapabilities,
    WorkspaceBranchLifecycleSummary,
    _copy_workspace_branch_capabilities,
    _copy_workspace_branch_lifecycle_summary,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.runtime import _runtime_records as runtime_records

APP_MANIFEST_SCHEMA_VERSION = "20"
_ABSOLUTE_PATH_PLACEHOLDER = "[ABSOLUTE_PATH]"
_MEMORY_ADDRESS_PLACEHOLDER = "[MEMORY_ADDRESS]"
_OBJECT_REPRESENTATION_PLACEHOLDER = "[OBJECT_REPRESENTATION]"
_TIMESTAMP_PLACEHOLDER = "[TIMESTAMP]"
_OBJECT_REPRESENTATION_PATTERN = re.compile(
    r"<[^<>\r\n]*\bobject at 0x[0-9a-f]+>",
    re.IGNORECASE,
)
_MEMORY_ADDRESS_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])0x[0-9a-f]{6,}(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_TIMESTAMP_PATTERN = re.compile(
    r"(?<!\d)\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}"
    r"(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})?(?!\d)",
)
_URI_OR_ABSOLUTE_PATH_PATTERN = re.compile(
    r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>]+"
    r"|(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]|\\\\)[^\s\"'<>]+"
    r"|(?<![A-Za-z0-9_./-])/[^\s\"'<>]+",
    re.IGNORECASE,
)


def _freeze_json_object(value: object) -> Mapping[str, object]:
    copied = copy_json_value(value, "JSON object")
    if type(copied) is not dict:
        raise ValueError("JSON object must be an object.")
    return cast("Mapping[str, object]", _freeze_json_value(copied))


def _freeze_json_value(value: object) -> object:
    if type(value) is dict:
        return MappingProxyType({str(key): _freeze_json_value(item) for key, item in value.items()})
    if type(value) is list:
        return tuple(_freeze_json_value(item) for item in value)
    return value


def _thaw_json_object(value: Mapping[str, object]) -> dict[str, object]:
    return {key: _thaw_json_value(item) for key, item in value.items()}


def _thaw_json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json_value(item) for item in value]
    return value


def _normalize_manifest_unstable_values(
    value: object,
    *,
    path: tuple[str, ...] = (),
) -> object:
    if type(value) is str:
        return _normalize_manifest_string(value)
    if type(value) is list:
        normalized = [
            _normalize_manifest_unstable_values(item, path=(*path, "*")) for item in value
        ]
        if path in {
            ("agents", "*", "execution_requirements", "required_executables"),
            ("agents", "*", "tools", "*", "named_checks", "*", "required_executables"),
        } and all(type(item) is str for item in normalized):
            # These typed sets require sorted unique members. Redaction may
            # collapse distinct paths; retain their cardinality using the same
            # collision-safe labels as manifest object keys, never raw paths.
            return sorted(
                collision_safe_json_object(
                    [(cast("str", item), None) for item in normalized],
                    preserve_input_order=False,
                )
            )
        return normalized
    if type(value) is dict:
        items: list[tuple[str, object]] = []
        for key, item in value.items():
            if type(key) is not str:
                raise AssertionError("Manifest JSON object keys must be strings.")
            normalized_key = _normalize_manifest_string(key)
            normalized_item = _normalize_manifest_unstable_values(item, path=(*path, key))
            items.append((normalized_key, normalized_item))
        return collision_safe_json_object(items, preserve_input_order=False)
    return value


def _normalize_manifest_string(value: str) -> str:
    if PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute():
        return _ABSOLUTE_PATH_PLACEHOLDER
    normalized = _OBJECT_REPRESENTATION_PATTERN.sub(
        _OBJECT_REPRESENTATION_PLACEHOLDER,
        value,
    )
    normalized = _TIMESTAMP_PATTERN.sub(_TIMESTAMP_PLACEHOLDER, normalized)
    normalized = _MEMORY_ADDRESS_PATTERN.sub(_MEMORY_ADDRESS_PLACEHOLDER, normalized)
    return _URI_OR_ABSOLUTE_PATH_PATTERN.sub(_normalize_manifest_token, normalized)


def _normalize_manifest_token(match: re.Match[str]) -> str:
    token = match.group(0)
    if "://" in token and not token.lower().startswith("file://"):
        return token
    return _ABSOLUTE_PATH_PLACEHOLDER


FrozenJsonObject = Annotated[
    Mapping[str, object],
    PlainValidator(_freeze_json_object, json_schema_input_type=dict[str, object]),
    PlainSerializer(_thaw_json_object, return_type=dict[str, object]),
]


class _ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RegistrationProvenance(_ManifestModel):
    kind: Literal["project", "built_in", "external", "dynamic", "unavailable"]
    symbol: str
    location: str | None = None


class CapabilityManifest(_ManifestModel):
    name: str
    declared: bool
    resolved: bool
    process_available: Literal["not_checked"] = "not_checked"
    live_verified: Literal["not_run"] = "not_run"


class NamedCheckManifest(_ManifestModel):
    """Bounded non-secret descriptor for one application-owned check."""

    name: str
    description: str
    timeout_s: int = Field(gt=0)
    max_output_bytes: int = Field(gt=0)
    required_executables: tuple[str, ...]
    profile_fingerprint: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @field_validator("name", "description")
    @classmethod
    def validate_bounded_text(cls, value: str, info) -> str:
        owned = require_durable_clean_nonblank(value, info.field_name)
        maximum = 128 if info.field_name == "name" else 4 * 1024
        if len(owned.encode("utf-8")) > maximum:
            raise ValueError(f"{info.field_name} must not exceed {maximum} bytes.")
        return owned

    @field_validator("required_executables")
    @classmethod
    def validate_required_executables(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) > 32:
            raise ValueError("required_executables must contain at most 32 entries.")
        owned: list[str] = []
        for executable in value:
            item = require_durable_clean_nonblank(executable, "required_executables item")
            if len(item.encode("utf-8")) > 4 * 1024:
                raise ValueError("required_executables entries must not exceed 4096 bytes.")
            owned.append(item)
        if tuple(sorted(set(owned))) != tuple(owned):
            raise ValueError("required_executables must be unique and sorted.")
        return tuple(owned)


class ToolManifest(_ManifestModel):
    name: str
    description: str
    effect: str
    parallel_safe: bool
    workspace_mutation: bool = False
    execution_boundary: Literal["in_process", "posix_process"] = "in_process"
    timeout_strength: Literal[
        "none",
        "cooperative_in_process",
        "hard_process_deadline",
    ] = "none"
    sandboxed: bool = False
    adapter_identity: FrozenJsonObject | None = None
    adapter_configuration_sha256: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    hard_deadline_seconds: float | None = Field(default=None, gt=0, le=24 * 60 * 60)
    input_schema: FrozenJsonObject = Field(default_factory=lambda: MappingProxyType({}))
    policy_coverage: Literal["allowed", "denied", "approval_required", "conditional", "unknown"]
    # Exact trusted-context scopes; None means this policy has no maintained scope declaration.
    policy_environment_names: tuple[str, ...] | None = None
    # Static configured decision, not a claim that every argument violates a rule.
    parameter_policy_decision: Literal["deny", "require_approval", "hold"] | None = None
    approval_validity_rules: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    command_policy: str | None = None
    named_checks: tuple[NamedCheckManifest, ...] = ()
    # False for a proposal-only tool: only application code proposes it, and no
    # model request ever lists it. Omitted when true, so other manifests keep
    # their fingerprint.
    offered_to_model: bool = Field(default=True, exclude_if=lambda value: value)
    # The managed setting a SettingToolPolicy decides this tool's calls from.
    policy_setting: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # The tool declares that its results carry content someone outside the application
    # could have written. Omitted when false, so other manifests keep their fingerprint.
    untrusted_content_source: bool = Field(default=False, exclude_if=lambda value: not value)
    registration_provenance: RegistrationProvenance
    implementation_provenance: RegistrationProvenance
    # In-process fact for checks, not part of the published manifest: the
    # registered policy names this tool in an explicit allowlist. A manifest
    # loaded from JSON keeps the conservative default.
    _policy_allows_explicitly: bool = PrivateAttr(default=False)
    # In-process fact for checks, like the one above: an application's own tool
    # declares no terminal payload bound. A manifest loaded from JSON cannot
    # tell and reports nothing.
    _terminal_payload_bound_undeclared: bool = PrivateAttr(default=False)
    # In-process fact for checks, like the ones above: a knowledge tool whose
    # agent's default environment supplies no knowledge store.
    _knowledge_store_unavailable: bool = PrivateAttr(default=False)
    # In-process fact for checks, like the ones above: a proposal-only tool that
    # a statically readable exposure policy names.
    _proposal_only_exposed: bool = PrivateAttr(default=False)
    # In-process facts for checks, like the ones above: what the tool's
    # SettingToolPolicy maps and whether it can, and the type of the opaque policy
    # that leaves the tool's coverage unknown.
    _setting_policy: SettingPolicyFacts | None = PrivateAttr(default=None)
    _opaque_policy: str | None = PrivateAttr(default=None)
    # In-process fact for checks, like the ones above: the opaque policy names this
    # tool in its ``application_owned_tools``.
    _application_owned: bool = PrivateAttr(default=False)
    # In-process facts for checks, like the ones above: the labels the agent's one
    # TaintAwareToolPolicy adds when this tool returns, and the labels that protect
    # this tool when that policy is the one deciding its calls (None when it isn't).
    _taint_source_labels: tuple[str, ...] = PrivateAttr(default=())
    _taint_protected_labels: tuple[str, ...] | None = PrivateAttr(default=None)
    # In-process fact for checks, like the ones above: an approval floor or a mandatory
    # control names this tool, so no call runs without a person.
    _approval_floored: bool = PrivateAttr(default=False)
    # In-process fact for checks, like the ones above: why the runtime asks in the
    # conversation about calls of this tool that its policy holds.
    _never_held_because: str | None = PrivateAttr(default=None)
    # The tools whose runs the policy holds when a call of this tool plans them, where only
    # they bring the hold.
    _held_planned_runs: tuple[str, ...] = PrivateAttr(default=())

    @field_validator("adapter_identity", mode="before")
    @classmethod
    def validate_adapter_identity(cls, value: object) -> object:
        if value is None:
            return None
        try:
            identity = ExecutionProfileBehaviorIdentity.model_validate(value)
        except Exception:
            raise ValueError("Process adapter identity is invalid.") from None
        return identity.model_dump(mode="json")

    @model_validator(mode="after")
    def validate_execution_boundary(self) -> ToolManifest:
        adapter_fields = (
            self.adapter_identity,
            self.adapter_configuration_sha256,
            self.hard_deadline_seconds,
        )
        if self.sandboxed:
            raise ValueError("Host-tool execution cannot claim sandboxing.")
        if self.execution_boundary == "in_process":
            if self.timeout_strength not in {"none", "cooperative_in_process"} or any(
                value is not None for value in adapter_fields
            ):
                raise ValueError("In-process tool manifest evidence is inconsistent.")
        elif self.timeout_strength != "hard_process_deadline" or any(
            value is None for value in adapter_fields
        ):
            raise ValueError("Process-isolated tool manifest evidence is incomplete.")
        return self


class HostedToolManifest(_ManifestModel):
    """Typed provider-hosted authority declared by one agent registration."""

    type: str
    #: The tool's own settings, as its provider's type declares them.
    settings: dict[str, JsonValue] = Field(default_factory=dict)


class AgentManifest(_ManifestModel):
    name: str
    model: str
    has_system_prompt: bool
    configured_provider: str | None
    resolved_provider: str | None
    provider_resolution: Literal["explicit", "model_pattern", "default", "missing", "ambiguous"]
    provider_candidates: tuple[str, ...] = ()
    workflow_tool_names: tuple[str, ...] = ()
    authoring_state: AgentAuthoringState | None = None
    execution_requirements: ExecutionRequirements
    # The agent's own default environment, from register_agent(environment_name=...).
    # Both are omitted when the agent uses the application default.
    default_environment: str | None = Field(default=None, exclude_if=lambda value: value is None)
    runs_without_environment: bool = Field(default=False, exclude_if=lambda value: not value)
    # The model slot whose binding chooses the agent's model for new sessions, if any.
    model_slot: str | None = Field(default=None, exclude_if=lambda value: value is None)
    tools: tuple[ToolManifest, ...] = ()
    hosted_tools: tuple[HostedToolManifest, ...] = ()
    targeted_tool_mode: (
        Literal[
            "call_tool",
            "openai_additional_tools",
            "openai_additional_tools_or_call_tool",
        ]
        | None
    ) = None
    tool_policy: str
    context_policy: str
    context_overflow_policy: str | None
    runtime_hooks: tuple[str, ...] = ()
    loop_policies: tuple[str, ...] = ()
    registration_provenance: RegistrationProvenance
    implementation_provenance: RegistrationProvenance


class ProviderManifest(_ManifestModel):
    name: str
    model_patterns: tuple[str, ...]
    is_default: bool
    implementation: str
    usage_dialect: str
    supports_native_structured_output: bool
    registration_provenance: RegistrationProvenance
    implementation_provenance: RegistrationProvenance


class EnvironmentManifest(_ManifestModel):
    name: str
    is_default: bool
    factory_backed: bool
    workspace: str | None
    workspace_branch_capabilities: FrozenJsonObject
    workspace_branch_lifecycle: FrozenJsonObject
    runner: str | None
    artifact_store: str | None
    vault: str | None
    credential_proxy: str | None
    binding: str | None
    knowledge_store: str | None
    mcp_servers: tuple[str, ...]
    workspace_checkpoint_policy: FrozenJsonObject | None = None
    execution_snapshot_capability: FrozenJsonObject | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    lifecycle_policy: FrozenJsonObject | None
    registration_provenance: RegistrationProvenance
    implementation_provenance: RegistrationProvenance
    deferred: bool = False
    """Whether the factory creates the runner on first use instead of at session start."""


class StoreManifest(_ManifestModel):
    session: str
    task: str | None
    knowledge: str | None
    budget: str
    budget_ledger: str
    event_watcher: str


class ApplicationDefaultsManifest(_ManifestModel):
    provider: str | None
    environment: str | None


class ToolResultProjectionPolicyManifest(_ManifestModel):
    identity: str
    max_inline_bytes: int | None = None
    max_inline_token_estimate: int | None = None
    preview_bytes: int | None = None
    token_estimation_method: str | None = None
    keep_inline_without_artifact_store: bool | None = None


class RequestFootprintConfigManifest(_ManifestModel):
    enabled: bool
    fingerprint_key_id: str | None
    fingerprinting_enabled: bool
    footprint_schema_version: int
    canonicalization_version: int


class RecoveryCleanupPolicyManifest(_ManifestModel):
    step_timeout_seconds: float
    overall_timeout_seconds: float
    max_supervised_tasks: int


class ConfigurationFieldProvenanceManifest(_ManifestModel):
    path: str
    owner: str
    source: CayuConfigSource


class RuntimeConfigurationManifest(_ManifestModel):
    """Redacted values and ownership for supported application tunables."""

    values: FrozenJsonObject
    provenance: tuple[ConfigurationFieldProvenanceManifest, ...]


class RuntimeManifest(_ManifestModel):
    configuration: RuntimeConfigurationManifest
    dispatcher: str
    retry_policy: str | None
    budget_policy: str | None
    runtime_hooks: tuple[str, ...]
    loop_policies: tuple[str, ...]
    event_sinks: tuple[str, ...]
    mcp_manifest_policy: str | None
    tool_result_projection_policy: ToolResultProjectionPolicyManifest | None
    context_counting: str
    request_footprint: RequestFootprintConfigManifest
    max_file_attachment_bytes: int
    max_total_file_attachment_bytes: int
    max_file_attachments_per_request: int
    tool_timeout_seconds: float | None
    max_parallel_tool_calls: int
    max_environment_lifecycle_owners: int
    recovery_cleanup_policy: RecoveryCleanupPolicyManifest


class ManagedSettingsManifest(_ManifestModel):
    """The Release's ``cayu.managed-settings-schema/v1`` document, sorted by key."""

    contract: Literal["cayu.managed-settings-schema/v1"]
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    settings: tuple[ManagedSetting, ...]


class ModelSlotManifest(_ManifestModel):
    """One declared model slot: the model it uses unless Cayu Cloud binds it."""

    name: str
    default: str | None
    label: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ConnectionSlotManifest(_ManifestModel):
    """One declared connection slot: the connectors it expects, the scopes it needs and the
    events its handlers take."""

    name: str
    connectors: tuple[str, ...]
    scopes: tuple[str, ...]
    description: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # Absent from slots without handlers, so their manifests and fingerprints don't change.
    events: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    # The connector's own settings, absent from slots given none.
    settings: FrozenJsonObject | None = Field(default=None, exclude_if=lambda value: value is None)


class AppManifest(_ManifestModel):
    # 18 manifests, recorded before connection slots, and 19 ones, recorded before a
    # hosted tool kept its settings under `settings`, load while they use neither.
    schema_version: Literal["18", "19", "20"] = APP_MANIFEST_SCHEMA_VERSION
    fingerprint: str
    agents: tuple[AgentManifest, ...]
    # Booted runtime evidence only; JSON manifests cannot establish this fact.
    _undeclared_execution_identities: tuple[str, ...] = PrivateAttr(default=())

    providers: tuple[ProviderManifest, ...]
    environments: tuple[EnvironmentManifest, ...]
    stores: StoreManifest
    defaults: ApplicationDefaultsManifest
    runtime: RuntimeManifest
    capabilities: tuple[CapabilityManifest, ...]
    # Absent only from manifests recorded before parts could declare settings.
    settings: ManagedSettingsManifest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    model_slots: tuple[ModelSlotManifest, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    connection_slots: tuple[ConnectionSlotManifest, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        # Ignore booted-only PrivateAttr evidence so a manifest equals its own
        # serialized round-trip.
        return self.__dict__ == other.__dict__

    @model_validator(mode="before")
    @classmethod
    def _hosted_tools_need_schema_20(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        manifest = cast("dict[str, Any]", value)
        if manifest.get("schema_version") in {"18", "19"}:
            agents = manifest.get("agents")
            if isinstance(agents, (list, tuple)) and any(
                isinstance(agent, dict) and cast("dict[str, Any]", agent).get("hosted_tools")
                for agent in agents
            ):
                raise ValueError(
                    "A manifest with a hosted tool recorded before schema 20 can't be read; "
                    "record it again."
                )
        return value

    @model_validator(mode="after")
    def _connection_slots_need_schema_19(self) -> AppManifest:
        if self.connection_slots and self.schema_version == "18":
            raise ValueError("A schema 18 manifest declares no connection slots.")
        return self


def _app_manifest_fingerprint(payload: dict[str, object]) -> str:
    structural_payload = {key: value for key, value in payload.items() if key != "fingerprint"}
    environments = structural_payload.get("environments")
    if type(environments) is list:
        structural_payload["environments"] = [
            {
                key: value
                for key, value in environment.items()
                if key != "workspace_branch_lifecycle"
            }
            if type(environment) is dict
            else environment
            for environment in environments
        ]
    # Schema 17 hashes numeric values, including untyped configuration/schema
    # mappings, identically before and after durable JSON/JSONB normalization.
    canonical = canonical_durable_json_bytes(structural_payload, "app manifest")
    return hashlib.sha256(canonical).hexdigest()


def describe_app(app: CayuApp, *, project_root: str | Path | None = None) -> AppManifest:
    """Build a deterministic, side-effect-free description of a booted application."""

    root = Path(project_root).resolve() if project_root is not None else None
    providers = tuple(
        ProviderManifest(
            name=name,
            model_patterns=tuple(sorted(registration.model_patterns)),
            is_default=name == app._provider_registry.default_name,
            implementation=_type_name(registration.provider),
            usage_dialect=str(registration.usage_dialect),
            supports_native_structured_output=bool(
                registration.provider.supports_native_structured_output
            ),
            registration_provenance=_registration_provenance(
                registration.registration_source,
                registration.registration_symbol,
                root,
                fallback=registration.provider,
            ),
            implementation_provenance=_provenance(registration.provider, root),
        )
        for name, registration in sorted(app._provider_registry.registrations.items())
    )
    agents = tuple(
        _describe_agent(app, name=name, registration=registration, project_root=root)
        for name, registration in sorted(app._agent_registry.registrations.items())
    )
    environments = tuple(
        _describe_environment(app, name=name, registration=registration, project_root=root)
        for name, registration in sorted(app._environment_registry.registrations.items())
    )
    stores = StoreManifest(
        session=_type_name(app.session_store),
        task=_optional_type_name(app.task_store),
        knowledge=_optional_type_name(app.knowledge_store),
        budget=_type_name(app.budget_store),
        budget_ledger=_type_name(app.budget_ledger),
        event_watcher=_type_name(app.event_watcher_store),
    )
    defaults = ApplicationDefaultsManifest(
        provider=app._provider_registry.default_name,
        environment=app._environment_registry.default_name,
    )
    runtime = RuntimeManifest(
        configuration=RuntimeConfigurationManifest(
            values=copy_durable_json_object(
                app._config.model_dump(mode="json", warnings=False),
                "runtime configuration",
            ),
            provenance=tuple(
                ConfigurationFieldProvenanceManifest(
                    path=path,
                    owner=app._config_owners[path],
                    source=source,
                )
                for path, source in sorted(app._config_sources.items())
            ),
        ),
        dispatcher=_type_name(app.dispatcher),
        retry_policy=_optional_type_name(app._config.run.retry_policy),
        budget_policy=_optional_type_name(app.budget_policy),
        runtime_hooks=tuple(_type_name(item.hook) for item in app._runtime_hooks),
        loop_policies=tuple(_type_name(item) for item in app._loop_policies),
        event_sinks=tuple(_type_name(item) for item in app._event_sinks),
        mcp_manifest_policy=_optional_type_name(app._mcp_manifest_policy),
        tool_result_projection_policy=_tool_result_projection_policy_manifest(
            app._tool_result_projection_policy
        ),
        context_counting=_type_name(app._context_counting),
        request_footprint=RequestFootprintConfigManifest(
            enabled=app._request_footprint.enabled,
            fingerprint_key_id=app._request_footprint.fingerprint_key_id,
            fingerprinting_enabled=app._request_footprint.fingerprint_key is not None,
            footprint_schema_version=REQUEST_FOOTPRINT_SCHEMA_VERSION,
            canonicalization_version=REQUEST_FOOTPRINT_CANONICALIZATION_VERSION,
        ),
        max_file_attachment_bytes=app._max_file_attachment_bytes,
        max_total_file_attachment_bytes=app._max_total_file_attachment_bytes,
        max_file_attachments_per_request=app._max_file_attachments_per_request,
        tool_timeout_seconds=app._tool_timeout_seconds,
        max_parallel_tool_calls=app._max_parallel_tool_calls,
        max_environment_lifecycle_owners=app._max_environment_lifecycle_owners,
        recovery_cleanup_policy=RecoveryCleanupPolicyManifest(
            step_timeout_seconds=app._recovery_cleanup_policy.step_timeout_seconds,
            overall_timeout_seconds=app._recovery_cleanup_policy.overall_timeout_seconds,
            max_supervised_tasks=app._recovery_cleanup_policy.max_supervised_tasks,
        ),
    )
    capabilities = _capabilities(
        agents=agents,
        providers=providers,
        environments=environments,
    )
    payload = {
        "schema_version": APP_MANIFEST_SCHEMA_VERSION,
        "agents": [agent.model_dump(mode="json") for agent in agents],
        "providers": [provider.model_dump(mode="json") for provider in providers],
        "environments": [environment.model_dump(mode="json") for environment in environments],
        "stores": stores.model_dump(mode="json"),
        "defaults": defaults.model_dump(mode="json"),
        "runtime": runtime.model_dump(mode="json"),
        "capabilities": [item.model_dump(mode="json") for item in capabilities],
    }
    redacted_payload = app.redact_json(payload)
    if type(redacted_payload) is dict:
        redacted_environments = redacted_payload.get("environments")
        if type(redacted_environments) is list and len(redacted_environments) == len(environments):
            for redacted_environment, environment in zip(
                redacted_environments,
                environments,
                strict=True,
            ):
                if type(redacted_environment) is dict:
                    owned_redacted_environment = cast(
                        "dict[str, object]",
                        redacted_environment,
                    )
                    owned_redacted_environment["workspace_branch_capabilities"] = dict(
                        environment.workspace_branch_capabilities
                    )
                    lifecycle = environment.workspace_branch_lifecycle
                    lifecycle_statuses = cast(
                        "tuple[object, ...]",
                        lifecycle["statuses"],
                    )
                    owned_redacted_environment["workspace_branch_lifecycle"] = {
                        "attached_count": lifecycle["attached_count"],
                        "statuses": list(lifecycle_statuses),
                        "truncated": lifecycle["truncated"],
                    }
    normalized_payload = _normalize_manifest_unstable_values(redacted_payload)
    if type(normalized_payload) is not dict:
        raise TypeError("Application manifest redaction must preserve the JSON object shape.")
    structural_payload = cast("dict[str, object]", normalized_payload)
    # The schema is published to Cloud as assembled, so the manifest carries it
    # unnormalized. Declaration already refuses settings that contain a secret.
    structural_payload["settings"] = app.managed_settings_schema()
    # Published to Cloud as declared too; declaring a slot refuses a secret value.
    model_slots = [slot.declaration() for slot in app.model_slots()]
    if model_slots:
        structural_payload["model_slots"] = model_slots
    connection_slots = [slot.declaration() for slot in app.connection_slots()]
    if connection_slots:
        structural_payload["connection_slots"] = connection_slots
    manifest = AppManifest.model_validate(
        {
            **normalized_payload,
            "fingerprint": _app_manifest_fingerprint(structural_payload),
        }
    )
    # Revalidation drops in-process private facts; carry them over by identity.
    explicit = {
        (agent.name, tool.name)
        for agent in agents
        for tool in agent.tools
        if tool._policy_allows_explicitly
    }
    unbounded = {
        (agent.name, tool.name)
        for agent in agents
        for tool in agent.tools
        if tool._terminal_payload_bound_undeclared
    }
    without_knowledge = {
        (agent.name, tool.name)
        for agent in agents
        for tool in agent.tools
        if tool._knowledge_store_unavailable
    }
    proposal_only_exposed = {
        (agent.name, tool.name)
        for agent in agents
        for tool in agent.tools
        if tool._proposal_only_exposed
    }
    policy_facts = {
        (agent.name, tool.name): (tool._setting_policy, tool._opaque_policy)
        for agent in agents
        for tool in agent.tools
    }
    application_owned = {
        (agent.name, tool.name)
        for agent in agents
        for tool in agent.tools
        if tool._application_owned
    }
    person_facts = {
        (agent.name, tool.name): (
            tool._taint_source_labels,
            tool._taint_protected_labels,
            tool._approval_floored,
            tool._never_held_because,
            tool._held_planned_runs,
        )
        for agent in agents
        for tool in agent.tools
    }
    for agent in manifest.agents:
        for tool in agent.tools:
            tool._proposal_only_exposed = (agent.name, tool.name) in proposal_only_exposed
            tool._setting_policy, tool._opaque_policy = policy_facts.get(
                (agent.name, tool.name), (None, None)
            )
            tool._policy_allows_explicitly = (agent.name, tool.name) in explicit
            tool._application_owned = (agent.name, tool.name) in application_owned
            tool._terminal_payload_bound_undeclared = (agent.name, tool.name) in unbounded
            tool._knowledge_store_unavailable = (agent.name, tool.name) in without_knowledge
            (
                tool._taint_source_labels,
                tool._taint_protected_labels,
                tool._approval_floored,
                tool._never_held_because,
                tool._held_planned_runs,
            ) = person_facts.get((agent.name, tool.name), ((), None, False, None, ()))
    from cayu.runtime._execution_profile_admission import undeclared_execution_identity_components
    from cayu.runtime._execution_profile_continuation import _runtime_version

    runtime_version = _runtime_version()
    identity_components = set(
        undeclared_execution_identity_components(
            runtime_hooks=app._runtime_hooks,
            loop_policies=app._loop_policies,
            loop_policy_identities=app._loop_policy_execution_profile_identities,
            runtime_version=runtime_version,
            process_identity=app._execution_profile_process_identity,
            redactor=app._secret_redactor,
        )
    )
    for agent in app._agent_registry.registrations.values():
        identity_components.update(
            undeclared_execution_identity_components(
                registered_agent=agent,
                runtime_version=runtime_version,
                process_identity=app._execution_profile_process_identity,
                redactor=app._secret_redactor,
            )
        )
    for provider in app._provider_registry.registrations.values():
        identity_components.update(
            undeclared_execution_identity_components(
                registered_provider=provider,
                runtime_version=runtime_version,
                process_identity=app._execution_profile_process_identity,
                redactor=app._secret_redactor,
            )
        )
    for environment in app._environment_registry.registrations.values():
        identity_components.update(
            undeclared_execution_identity_components(
                registered_environment=environment,
                runtime_version=runtime_version,
                process_identity=app._execution_profile_process_identity,
                redactor=app._secret_redactor,
            )
        )
    manifest._undeclared_execution_identities = tuple(
        sorted(name for name, _ in identity_components)
    )
    return manifest


def _tool_result_projection_policy_manifest(
    policy: ToolResultProjectionPolicy | None,
) -> ToolResultProjectionPolicyManifest | None:
    if policy is None:
        return None
    if isinstance(policy, ArtifactExternalizingToolResultPolicy):
        return ToolResultProjectionPolicyManifest(
            identity=policy.identity,
            max_inline_bytes=policy.max_inline_bytes,
            max_inline_token_estimate=policy.max_inline_token_estimate,
            preview_bytes=policy.preview_bytes,
            token_estimation_method=policy.token_estimation_method,
            keep_inline_without_artifact_store=policy.keep_inline_without_artifact_store,
        )
    return ToolResultProjectionPolicyManifest(identity=policy.identity)


def describe_inventory_tools(
    app: CayuApp, *, project_root: str | Path | None = None
) -> dict[str, tuple[ToolManifest, ...]]:
    """Internal typed declarations for inventory projectors, before public redaction.

    The caller must project and sanitize its allowlisted fields. Do not serialize
    this mapping as a public manifest: its keys and provenance retain authority.
    Both inventory consumers share the manifest's policy and provenance owners
    without materializing unrelated providers, environments or application defaults.
    """
    root = Path(project_root).resolve() if project_root is not None else None
    result = {}
    for name, registration in sorted(app._agent_registry.registrations.items()):
        provenance = _registration_provenance(
            registration.registration_source,
            registration.registration_symbol,
            root,
            fallback=registration.spec,
        )
        agent_taint_policy = _agent_taint_policy(registration.tool_policy)
        result[name] = tuple(
            _describe_tool(
                app,
                tool_name=tool_name,
                tool=tool,
                tool_policy=registration.tool_policy,
                taint_policy=agent_taint_policy,
                registration_provenance=provenance,
                project_root=root,
            )
            for tool_name, tool in sorted(registration.tools.items())
        )
    return result


def _describe_agent(
    app: CayuApp,
    *,
    name: str,
    registration: runtime_records.RegisteredAgentState,
    project_root: Path | None,
) -> AgentManifest:
    spec = registration.spec
    registration_provenance = _registration_provenance(
        registration.registration_source,
        registration.registration_symbol,
        project_root,
        fallback=spec,
    )
    candidates = tuple(
        sorted(provider.name for provider in app._provider_registry.matching(model=spec.model))
    )
    if spec.provider_name is not None:
        resolved = (
            spec.provider_name
            if spec.provider_name in app._provider_registry.registrations
            else None
        )
        resolution = "explicit" if resolved is not None else "missing"
        candidates = (spec.provider_name,)
    elif len(candidates) == 1:
        resolved = candidates[0]
        resolution = "model_pattern"
    elif len(candidates) > 1:
        resolved = None
        resolution = "ambiguous"
    elif app._provider_registry.default_name is not None:
        resolved = app._provider_registry.default_name
        resolution = "default"
    else:
        resolved = None
        resolution = "missing"
    knowledge_store_unavailable = (
        agent_knowledge_supply(
            registration.default_environment_name,
            environments=app._environment_registry.registrations,
            app_default_environment=app._environment_registry.default_name,
            complete=True,
        )
        == "missing"
    )
    from cayu.runtime._proposal_only_tools import exposure_policy_names_proposal_tool

    # Found once for the agent: it doesn't depend on the tool.
    agent_taint_policy = _agent_taint_policy(registration.tool_policy)

    exposed_proposal_tools = exposure_policy_names_proposal_tool(
        registration.tool_exposure_policy, registration.proposal_tool_names
    )
    return AgentManifest(
        name=name,
        model=spec.model,
        has_system_prompt=spec.system_prompt is not None,
        configured_provider=spec.provider_name,
        resolved_provider=resolved,
        provider_resolution=resolution,
        provider_candidates=candidates,
        workflow_tool_names=spec.workflow_tool_names,
        authoring_state=spec.authoring_state,
        execution_requirements=ExecutionRequirements.model_validate(
            registration.execution_requirements.model_dump(mode="python", warnings=False)
        ),
        default_environment=(
            registration.default_environment_name
            if type(registration.default_environment_name) is str
            else None
        ),
        runs_without_environment=registration.default_environment_name is NO_ENVIRONMENT,
        model_slot=registration.model_slot,
        tools=tuple(
            _describe_tool(
                app,
                tool_name=tool_name,
                tool=tool,
                tool_policy=registration.tool_policy,
                taint_policy=agent_taint_policy,
                registration_provenance=registration_provenance,
                project_root=project_root,
                knowledge_store_unavailable=knowledge_store_unavailable,
                proposal_only=tool_name in registration.proposal_tool_names,
                held_planned_runs=_held_planned_runs(registration, tool),
                exposure_policy_names_it=tool_name in exposed_proposal_tools,
            )
            for tool_name, tool in sorted(registration.tools.items())
        ),
        hosted_tools=tuple(
            HostedToolManifest(
                type=tool.type, settings=tool.model_dump(mode="json", exclude={"type"})
            )
            for tool in registration.hosted_tools
        ),
        targeted_tool_mode=(
            None
            if registration.targeted_tool_mode is None
            else registration.targeted_tool_mode.value
        ),
        tool_policy=_type_name(registration.tool_policy),
        context_policy=_type_name(registration.context_policy),
        context_overflow_policy=_optional_type_name(registration.context_overflow_policy),
        runtime_hooks=tuple(_type_name(item.hook) for item in registration.runtime_hooks),
        loop_policies=tuple(_type_name(item) for item in registration.loop_policies),
        registration_provenance=registration_provenance,
        implementation_provenance=_provenance(spec, project_root),
    )


def _agent_taint_policy(tool_policy: ToolPolicy) -> TaintAwareToolPolicy | None:
    """The agent's one taint-aware policy, as the runtime takes a session's taint labels from
    it (``cayu.tools.policy_router.taint_policies``). Only Cayu's own ``TaintAwareToolPolicy``
    counts: a subclass can override ``authorize()``, so its protection can't be read."""

    found = taint_policies(tool_policy)
    if len(found) != 1 or type(found[0]) is not TaintAwareToolPolicy:
        return None
    return found[0]


def _describe_tool(
    app: CayuApp,
    *,
    tool_name: str,
    tool: runtime_records.RegisteredTool,
    tool_policy: ToolPolicy,
    taint_policy: TaintAwareToolPolicy | None,
    registration_provenance: RegistrationProvenance,
    project_root: Path | None,
    knowledge_store_unavailable: bool = False,
    proposal_only: bool = False,
    held_planned_runs: tuple[str, ...] = (),
    exposure_policy_names_it: bool = False,
) -> ToolManifest:
    execution_contract = ToolExecutionContract.model_validate(tool.execution_contract)
    decisive, floored = _decisive_policy(tool_policy, tool_name)
    setting_policy = decisive if type(decisive) is SettingToolPolicy else None
    coverage = _tool_policy_coverage(tool_policy, tool_name, tool.schema)
    manifest = ToolManifest(
        name=tool_name,
        description=tool.description,
        effect=tool.effect.value,
        parallel_safe=tool.parallel_safe,
        workspace_mutation=tool.workspace_mutation,
        execution_boundary=execution_contract.boundary,
        timeout_strength=execution_contract.timeout_strength,
        sandboxed=execution_contract.sandboxed,
        adapter_identity=(
            None
            if execution_contract.adapter_identity is None
            else execution_contract.adapter_identity.model_dump(mode="json")
        ),
        adapter_configuration_sha256=execution_contract.adapter_configuration_sha256,
        hard_deadline_seconds=execution_contract.hard_deadline_seconds,
        input_schema=app.redact_json(tool.schema),
        policy_coverage=coverage,
        policy_environment_names=_policy_environment_names(tool_policy, tool_name),
        parameter_policy_decision=_parameter_policy_decision(tool_policy, tool_name),
        approval_validity_rules=_approval_validity_rules(tool_policy, tool_name, tool.schema),
        command_policy=_command_policy_name(tool.tool),
        named_checks=_named_check_manifests(tool.tool),
        offered_to_model=not proposal_only,
        policy_setting=None if setting_policy is None else setting_policy.setting,
        untrusted_content_source=getattr(tool.tool, "untrusted_content_source", False) is True,
        registration_provenance=registration_provenance,
        implementation_provenance=_provenance(tool.tool, project_root),
    )
    manifest._proposal_only_exposed = exposure_policy_names_it
    # Every call that isn't denied waits for a person, whatever the decisive policy allows.
    manifest._approval_floored = _approval_always_waits(tool_policy, tool_name)
    holds = _policy_may_hold(decisive, tool_name)
    # A call that is always denied never plans, and one that always asks waits without the hold.
    runs = () if holds or coverage in ("denied", "approval_required") else held_planned_runs
    if (holds or runs) and not proposal_only:
        from cayu.runtime._held_tool_calls import why_never_held

        manifest._never_held_because = why_never_held(tool)
        manifest._held_planned_runs = runs
    if taint_policy is not None:
        manifest._taint_source_labels = tuple(
            sorted(
                {
                    label
                    for name in (tool_name, *(inner.name for inner in tool.runs_tools))
                    for label in taint_policy.labels_for_source_tool(name)
                }
            )
        )
        if decisive is taint_policy:
            manifest._taint_protected_labels = tuple(
                sorted(taint_policy.protected_labels_for_tool(tool_name))
            )
    if setting_policy is not None:
        manifest._setting_policy = _setting_policy_facts(
            app, setting_policy, tool.schema, floored=floored
        )
    if coverage == "unknown":
        manifest._opaque_policy = _type_name(decisive)
        manifest._application_owned = tool_name in _application_owned_tools(decisive)
    manifest._policy_allows_explicitly = _policy_allows_explicitly(tool_policy, tool_name)
    manifest._terminal_payload_bound_undeclared = application_tool_declares_no_bound(
        tool.tool, execution_contract.max_terminal_payload_bytes
    )
    manifest._knowledge_store_unavailable = knowledge_store_unavailable and is_knowledge_tool(
        tool.tool
    )
    return manifest


# Cayu's parameter rules, whose violations are known without calling them. A subclass isn't one.
PARAMETER_RULE_TYPES = (
    RequiredFieldRule,
    AllowlistRule,
    RequiredAllowlistRule,
    DenyPatternRule,
    EveryCallRule,
)


def _approval_validity_rules(
    policy: ToolPolicy, tool_name: str, schema: Mapping[str, Any]
) -> tuple[str, ...]:
    """The rules that deny an invalid call which a person would otherwise decide."""

    routed = _routed_policy(policy, tool_name)
    if (
        type(routed) is not ParameterConstrainedToolPolicy
        or routed.decision is ToolPolicyDecision.DENY
    ):
        return ()

    def schema_requires_text(parameter: str) -> bool:
        declared = schema.get("properties", {}).get(parameter, {})
        return (
            parameter in schema.get("required", ())
            and declared.get("type") == "string"
            and declared.get("pattern") == r"\S"
        )

    return tuple(
        f"{type(rule).__name__}({rule.parameter})"
        for rule in routed.rules.get(tool_name, ())
        if type(rule) in {RequiredFieldRule, RequiredAllowlistRule}
        and not (type(rule) is RequiredFieldRule and schema_requires_text(rule.parameter))
    )


def _mandatory_control_behind(policy: ToolPolicy | None, tool_name: str) -> bool:
    """Whether a grant policy behind ``policy`` makes approval of the tool mandatory."""

    from cayu.approvals.authorization_grant_policy import ToolAuthorizationGrantPolicy
    from cayu.approvals.authorization_grants import is_mandatory_control
    from cayu.approvals.tool_call_preauthorizations import PreauthorizedToolCallPolicy

    seen: set[int] = set()
    while policy is not None and id(policy) not in seen:
        seen.add(id(policy))
        if type(policy) is ToolAuthorizationGrantPolicy:
            if is_mandatory_control(
                policy.mandatory_controls, tool_name=tool_name, approval_gate=None
            ):
                return True
            policy = policy.then
        elif type(policy) is ToolPolicyRouter:
            policy = policy.policy_for(tool_name)
        elif type(policy) is GuardedToolPolicy or type(policy) is PreauthorizedToolCallPolicy:
            policy = policy.then
        elif type(policy) is ApprovalFloorToolPolicy:
            policy = policy.inner
        else:
            return False
    return False


def _application_owned_tools(policy: ToolPolicy) -> frozenset[str]:
    """The tool names an opaque policy declares it decides by the application's rules.

    Only an exact set of names counts; anything else, or a declaration that
    raises, declares nothing.
    """

    try:
        declared = policy.application_owned_tools
    except Exception:
        return frozenset()
    if not isinstance(declared, (frozenset, set, tuple, list)):
        return frozenset()
    if not all(type(name) is str and name for name in declared):
        return frozenset()
    return frozenset(declared)


def _policy_allows_explicitly(
    policy: ToolPolicy, tool_name: str, *, _seen: frozenset[int] = frozenset()
) -> bool:
    """Whether a maintained policy allows this tool by naming it in an allowlist."""

    if id(policy) in _seen:
        return False
    seen = _seen | {id(policy)}
    if type(policy) is ToolPolicyRouter:
        return _policy_allows_explicitly(policy.policy_for(tool_name), tool_name, _seen=seen)
    if type(policy) is GuardedToolPolicy:
        return _policy_allows_explicitly(policy.then, tool_name, _seen=seen)
    if type(policy) is ApprovalFloorToolPolicy:
        return _policy_allows_explicitly(policy.inner, tool_name, _seen=seen)
    if type(policy) is StaticToolPolicy:
        return (
            policy.allow is not None and tool_name in policy.allow and tool_name not in policy.deny
        )
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    if type(policy) is StructuredCommandToolPolicy and policy._base_policy is not None:
        return _policy_allows_explicitly(policy._base_policy, tool_name, _seen=seen)
    return False


def _factory_defers_materialization(factory: object | None) -> bool:
    if factory is None:
        return False
    try:
        declared = getattr(factory, "deferred_materialization", None)
    except Exception:
        return False
    return declared is True


def _describe_environment(
    app: CayuApp,
    *,
    name: str,
    registration: runtime_records.RegisteredEnvironment,
    project_root: Path | None,
) -> EnvironmentManifest:
    environment = registration.environment
    mcp_servers = tuple(
        sorted(getattr(server, "name", _type_name(server)) for server in environment.mcp_servers)
    )
    described_object = registration.factory or environment
    return EnvironmentManifest(
        name=name,
        is_default=name == app._environment_registry.default_name,
        factory_backed=registration.factory is not None,
        deferred=_factory_defers_materialization(registration.factory),
        workspace=_optional_type_name(environment.workspace),
        workspace_branch_capabilities=_workspace_branch_capabilities(app, environment.workspace),
        workspace_branch_lifecycle=_workspace_branch_lifecycle(environment.workspace),
        runner=_optional_type_name(environment.runner),
        artifact_store=_optional_type_name(environment.artifact_store),
        vault=_optional_type_name(environment.vault),
        credential_proxy=_optional_type_name(environment.proxy),
        binding=_optional_type_name(environment.binding),
        knowledge_store=_optional_type_name(environment.knowledge_store),
        mcp_servers=mcp_servers,
        workspace_checkpoint_policy=(
            None
            if registration.spec.workspace_checkpoint_policy is None
            else registration.spec.workspace_checkpoint_policy.model_dump(mode="json")
        ),
        execution_snapshot_capability=(
            None
            if environment.execution_snapshot_adapter is None
            else environment.execution_snapshot_capability.model_dump(mode="json")
        ),
        lifecycle_policy=(
            None
            if registration.spec.lifecycle_policy is None
            else registration.spec.lifecycle_policy.model_dump(mode="json")
        ),
        registration_provenance=_registration_provenance(
            registration.registration_source,
            registration.registration_symbol,
            project_root,
            fallback=described_object,
        ),
        implementation_provenance=_provenance(described_object, project_root),
    )


def _workspace_branch_capabilities(
    app: CayuApp,
    workspace: object | None,
) -> dict[str, object]:
    if workspace is None:
        capabilities = WorkspaceBranchCapabilities()
    else:
        inspect_capabilities = getattr(workspace, "branch_capabilities", None)
        if not callable(inspect_capabilities):
            capabilities = WorkspaceBranchCapabilities()
        else:
            try:
                candidate = inspect_capabilities()
            except Exception:
                capabilities = WorkspaceBranchCapabilities(
                    detail_code="workspace_branch_capability_inspection_failed"
                )
            else:
                try:
                    capabilities = _copy_workspace_branch_capabilities(candidate)
                except (TypeError, ValueError):
                    capabilities = WorkspaceBranchCapabilities(
                        detail_code="workspace_branch_capability_evidence_invalid"
                    )
    projected = capabilities.model_dump(mode="json", warnings=False)
    redacted_detail = app.redact_json(projected["detail_code"])
    projected["detail_code"] = (
        redacted_detail
        if type(redacted_detail) is str
        else "workspace_branch_capability_detail_unavailable"
    )
    return projected


def _workspace_branch_lifecycle(workspace: object | None) -> dict[str, object]:
    unavailable = WorkspaceBranchLifecycleSummary(
        attached_count=0,
        statuses=(),
        truncated=True,
    )
    if workspace is None:
        summary = WorkspaceBranchLifecycleSummary(
            attached_count=0,
            statuses=(),
            truncated=False,
        )
    else:
        inspect_lifecycle = getattr(workspace, "branch_lifecycle_summary", None)
        if not callable(inspect_lifecycle):
            summary = unavailable
        else:
            try:
                candidate = inspect_lifecycle()
            except Exception:
                summary = unavailable
            else:
                try:
                    summary = _copy_workspace_branch_lifecycle_summary(candidate)
                except (TypeError, ValueError):
                    summary = unavailable
    return summary.model_dump(mode="json", warnings=False)


def _capabilities(
    *,
    agents: tuple[AgentManifest, ...],
    providers: tuple[ProviderManifest, ...],
    environments: tuple[EnvironmentManifest, ...],
) -> tuple[CapabilityManifest, ...]:
    present = {
        "agents": bool(agents),
        "providers": bool(providers),
        "environments": bool(environments),
        "workspaces": any(item.workspace is not None for item in environments),
        "runners": any(item.runner is not None for item in environments),
        "artifacts": any(item.artifact_store is not None for item in environments),
    }
    return tuple(
        CapabilityManifest(name=name, declared=value, resolved=value)
        for name, value in sorted(present.items())
    )


def _type_name(value: object) -> str:
    return type(value).__name__


def _command_policy_name(value: object) -> str | None:
    from cayu.tools.commands import ExecCommandTool
    from cayu.tools.named_checks import RunCheckTool

    if not isinstance(value, ExecCommandTool | RunCheckTool):
        return None
    return _optional_type_name(value.command_policy)


def _named_check_manifests(value: object) -> tuple[NamedCheckManifest, ...]:
    from cayu.tools.named_checks import RunCheckTool

    if type(value) is not RunCheckTool:
        return ()
    return tuple(
        NamedCheckManifest(
            name=check.name,
            description=check.description,
            timeout_s=check.timeout_s,
            max_output_bytes=check.max_output_bytes,
            required_executables=check.required_executables,
            profile_fingerprint=check.profile_fingerprint,
        )
        for check in value.checks
    )


def _optional_type_name(value: object | None) -> str | None:
    return None if value is None else _type_name(value)


def _parameter_policy_decision(
    policy: ToolPolicy, tool_name: str, *, _seen: frozenset[int] = frozenset()
) -> Literal["deny", "require_approval", "hold"] | None:
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    if type(policy) is ToolPolicyRouter:
        if id(policy) in _seen:
            return None
        return _parameter_policy_decision(
            policy.policy_for(tool_name), tool_name, _seen=_seen | {id(policy)}
        )
    seen = set(_seen)
    while type(policy) is StructuredCommandToolPolicy:
        if id(policy) in seen or policy._base_policy is None:
            return None
        seen.add(id(policy))
        policy = policy._base_policy
    # Do not project built-in semantics onto an overriding extension subclass.
    if type(policy) is GuardedToolPolicy or type(policy) is ApprovalFloorToolPolicy:
        if id(policy) in seen:
            return None
        inner = policy.inner if isinstance(policy, ApprovalFloorToolPolicy) else policy.then
        return _parameter_policy_decision(inner, tool_name, _seen=frozenset(seen) | {id(policy)})
    if (
        type(policy) is ParameterConstrainedToolPolicy
        and type(policy.decision) is ToolPolicyDecision
        and policy.rules.get(tool_name)
    ):
        if policy.decision == ToolPolicyDecision.DENY:
            return "deny"
        if policy.decision == ToolPolicyDecision.REQUIRE_APPROVAL:
            return "require_approval"
        if policy.decision == ToolPolicyDecision.HOLD:
            return "hold"
    return None


def _policy_environment_names(
    policy: ToolPolicy, tool_name: str, *, _seen: frozenset[int] = frozenset()
) -> tuple[str, ...] | None:
    if id(policy) in _seen:
        return None
    if type(policy) is ToolPolicyRouter:
        return _policy_environment_names(
            policy.policy_for(tool_name), tool_name, _seen=_seen | {id(policy)}
        )
    if type(policy) is GuardedToolPolicy:
        return _policy_environment_names(policy.then, tool_name, _seen=_seen | {id(policy)})
    if type(policy) is ApprovalFloorToolPolicy:
        return _policy_environment_names(policy.inner, tool_name, _seen=_seen | {id(policy)})
    if type(policy) is EnvironmentScopedToolPolicy:
        return tuple(sorted(policy.allow.get(tool_name, ())))
    return None


def _tool_policy_coverage(
    policy: ToolPolicy,
    tool_name: str,
    schema: Mapping[str, object],
    *,
    _seen: frozenset[int] = frozenset(),
) -> Literal["allowed", "denied", "approval_required", "conditional", "unknown"]:
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    if id(policy) in _seen:
        return "unknown"
    seen = _seen | {id(policy)}
    if type(policy) is ToolPolicyRouter:
        # Each tool's coverage is its own route's: only a tool routed to an opaque
        # policy is unknown.
        return _tool_policy_coverage(policy.policy_for(tool_name), tool_name, schema, _seen=seen)
    if type(policy) is SettingToolPolicy:
        possible = policy.possible_decisions()
        if possible == {ToolPolicyDecision.DENY}:
            return "denied"
        if ToolPolicyDecision.ALLOW not in possible:
            return "approval_required"
        return "conditional"
    if type(policy) is StructuredCommandToolPolicy:
        base = (
            "allowed"
            if policy._base_policy is None
            else _tool_policy_coverage(policy._base_policy, tool_name, schema, _seen=seen)
        )
        # authorize() consumes the base decision first. Never turn an opaque
        # base into trusted coverage, even though the outer wrapper is built in.
        if base in {"unknown", "denied", "approval_required"}:
            return base
        return "conditional" if tool_name == "run_command" else base
    # These descriptions are static facts about Cayu's concrete built-ins. A
    # subclass can override authorize(), so treating it as its parent would
    # turn an unknown custom policy into trusted coverage.
    if type(policy) is GuardedToolPolicy:
        coverage = _tool_policy_coverage(policy.then, tool_name, schema, _seen=seen)
        if coverage == "allowed" and any(
            type(guard) is RequiredArguments and guard._rules.get(tool_name)
            for guard in policy.guards
        ):
            return "conditional"
        return coverage
    if type(policy) is ApprovalFloorToolPolicy:
        coverage = _tool_policy_coverage(policy.inner, tool_name, schema, _seen=seen)
        if coverage == "allowed" and tool_name in policy.tools:
            return "approval_required"
        return coverage
    from cayu.approvals.authorization_grant_policy import ToolAuthorizationGrantPolicy
    from cayu.approvals.authorization_grants import is_mandatory_control

    if type(policy) is ToolAuthorizationGrantPolicy:
        coverage = (
            "approval_required"
            if policy.then is None
            else _tool_policy_coverage(policy.then, tool_name, schema, _seen=seen)
        )
        if coverage not in {"denied", "unknown"} and is_mandatory_control(
            policy.mandatory_controls, tool_name=tool_name, approval_gate=None
        ):
            # A mandatory control on the whole tool always asks a person, grant or not.
            return "approval_required"
        if coverage == "approval_required" and tool_name in policy.grantable:
            # An active grant can stand in for the person's approval.
            return "conditional"
        return coverage
    from cayu.approvals.tool_call_preauthorizations import PreauthorizedToolCallPolicy

    if type(policy) is PreauthorizedToolCallPolicy:
        coverage = (
            "approval_required"
            if policy.then is None
            else _tool_policy_coverage(policy.then, tool_name, schema, _seen=seen)
        )
        if (
            coverage == "approval_required"
            and tool_name in policy.tools
            and not _mandatory_control_behind(policy.then, tool_name)
        ):
            # A person's preauthorization of the exact call can stand in for approval.
            return "conditional"
        return coverage
    if type(policy) is AllowAllToolPolicy:
        return "allowed"
    if type(policy) is AlwaysRequireApprovalToolPolicy:
        return (
            "approval_required" if policy.tools is None or tool_name in policy.tools else "allowed"
        )
    if type(policy) is EnvironmentScopedToolPolicy:
        return "conditional" if policy.allow.get(tool_name) else "denied"
    if type(policy) is StaticToolPolicy:
        if tool_name in policy.deny or (policy.allow is not None and tool_name not in policy.allow):
            return "denied"
        return "allowed"
    if type(policy) is ParameterConstrainedToolPolicy:
        rules = policy.rules.get(tool_name, ())
        # Recognize only the maintained catch-all boundary, not arbitrary regex
        # or custom-rule semantics. Use the compiled pattern and path actually
        # consumed by check(), rather than their descriptive public attributes.
        # Every concrete built-in violation returns the same policy decision;
        # preceding validation cannot turn a later catch-all into an allow.
        # Custom rules may override check(), so do not infer their semantics.
        if type(rules) is not tuple or any(
            type(rule) not in PARAMETER_RULE_TYPES for rule in rules
        ):
            return "conditional" if tool_name in policy.rules else "allowed"
        # A person approves a held call too, beside the conversation.
        every_call = "denied" if policy.decision is ToolPolicyDecision.DENY else "approval_required"
        for rule in rules:
            if type(rule) is EveryCallRule:
                return every_call
            if type(rule) is not DenyPatternRule:
                continue
            path = rule._path
            patterns = rule._compiled_patterns
            required = schema.get("required")
            if (
                type(path) is tuple
                and len(path) == 1
                and type(path[0]) is str
                and isinstance(required, (list, tuple))
                and path[0] in required
                and type(patterns) is tuple
                and any(
                    type(pattern) is re.Pattern and pattern.pattern == r"(?s).*"
                    for pattern in patterns
                )
            ):
                return every_call
        return "conditional" if tool_name in policy.rules else "allowed"
    if type(policy) is TaintAwareToolPolicy:
        return "conditional" if policy.protected_labels_for_tool(tool_name) else "allowed"
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    if type(policy) is StructuredCommandToolPolicy:
        # The base policy decides first; when it allows, only run_command is further
        # resolved against the admitted command selectors.
        base = policy._base_policy
        base_coverage = (
            "allowed" if base is None else _tool_policy_coverage(base, tool_name, schema)
        )
        if base_coverage != "allowed":
            return base_coverage
        return "conditional" if tool_name == "run_command" else "allowed"
    return "unknown"


def _routed_policy(policy: ToolPolicy, tool_name: str) -> ToolPolicy:
    """The policy a router hands this tool to, following nested routers."""

    seen: set[int] = set()
    while type(policy) is ToolPolicyRouter and id(policy) not in seen:
        seen.add(id(policy))
        policy = policy.policy_for(tool_name)
    return policy


def _approval_always_waits(policy: ToolPolicy | None, tool_name: str) -> bool:
    """Whether a person must approve every call of the tool that isn't denied.

    True for a mandatory control on the whole tool, which nothing lifts, and for an approval
    floor naming it that no outer layer can lift: a grant policy that lists the tool as
    grantable, or a preauthorization policy that lists it, turns the floor's approval into an
    allow when a grant or preauthorization matches, so a floor behind one doesn't count.
    """

    from cayu.approvals.authorization_grant_policy import ToolAuthorizationGrantPolicy
    from cayu.approvals.authorization_grants import is_mandatory_control
    from cayu.approvals.tool_call_preauthorizations import PreauthorizedToolCallPolicy
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    liftable = False
    seen: set[int] = set()
    while policy is not None and id(policy) not in seen:
        seen.add(id(policy))
        if type(policy) is ToolPolicyRouter:
            policy = policy.policy_for(tool_name)
        elif type(policy) is GuardedToolPolicy:
            # Guards can only deny.
            policy = policy.then
        elif type(policy) is ApprovalFloorToolPolicy:
            if tool_name in policy.tools and not liftable:
                return True
            policy = policy.inner
        elif type(policy) is StructuredCommandToolPolicy and policy._base_policy is not None:
            policy = policy._base_policy
        elif type(policy) is ToolAuthorizationGrantPolicy:
            if is_mandatory_control(
                policy.mandatory_controls, tool_name=tool_name, approval_gate=None
            ):
                return True
            liftable = liftable or tool_name in policy.grantable
            policy = policy.then
        elif type(policy) is PreauthorizedToolCallPolicy:
            liftable = liftable or tool_name in policy.tools
            policy = policy.then
        else:
            return False
    return False


def _held_planned_runs(
    registration: runtime_records.RegisteredAgentState, tool: runtime_records.RegisteredTool
) -> tuple[str, ...]:
    """The tools whose runs the policy may hold when a call of ``tool`` plans them."""

    from cayu.runtime._tool_invocation.planned_runs import plans_runs

    if not plans_runs(tool):
        return ()
    return tuple(
        inner.name
        for inner in tool.runs_tools
        # A plan that names a proposal-only tool is refused.
        if inner.name not in registration.proposal_tool_names
        and _policy_may_hold(_decisive_policy(registration.tool_policy, inner.name)[0], inner.name)
    )


def _policy_may_hold(decisive: ToolPolicy, tool_name: str) -> bool:
    """Whether the policy that decides the tool's calls is one of Cayu's and holds some."""

    if type(decisive) is SettingToolPolicy:
        return ToolPolicyDecision.HOLD in decisive.possible_decisions()
    if type(decisive) is ParameterConstrainedToolPolicy:
        # What a required field finds missing is denied, never held.
        named = any(
            type(rule) is not RequiredFieldRule for rule in decisive.rules.get(tool_name, ())
        )
    elif type(decisive) is TaintAwareToolPolicy:
        named = bool(decisive.protected_labels_for_tool(tool_name))
    else:
        return False
    return named and decisive.decision is ToolPolicyDecision.HOLD


def _decisive_policy(policy: ToolPolicy, tool_name: str) -> tuple[ToolPolicy, bool]:
    """Follow the built-in wrappers to the policy that decides this tool's calls.

    Also says whether an approval floor on the way names the tool, so an allow
    from the decisive policy still needs approval.
    """

    from cayu.approvals.authorization_grant_policy import ToolAuthorizationGrantPolicy
    from cayu.approvals.authorization_grants import is_mandatory_control
    from cayu.approvals.tool_call_preauthorizations import PreauthorizedToolCallPolicy
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    floored = False
    seen: set[int] = set()
    while id(policy) not in seen:
        seen.add(id(policy))
        if type(policy) is ToolPolicyRouter:
            policy = policy.policy_for(tool_name)
        elif type(policy) is GuardedToolPolicy:
            policy = policy.then
        elif type(policy) is ApprovalFloorToolPolicy:
            floored = floored or tool_name in policy.tools
            policy = policy.inner
        elif type(policy) is StructuredCommandToolPolicy and policy._base_policy is not None:
            policy = policy._base_policy
        elif type(policy) is PreauthorizedToolCallPolicy and policy.then is not None:
            policy = policy.then
        elif type(policy) is ToolAuthorizationGrantPolicy and policy.then is not None:
            # A mandatory control on the whole tool is a floor too.
            floored = floored or is_mandatory_control(
                policy.mandatory_controls, tool_name=tool_name, approval_gate=None
            )
            policy = policy.then
        else:
            break
    return policy, floored


@dataclass(frozen=True)
class SettingPolicyFacts:
    """What a tool's SettingToolPolicy maps, for ``cayu check``."""

    setting: str
    key_argument: str | None
    problem: str | None
    allowing_values: tuple[str, ...]
    default_allows: bool


def _setting_policy_facts(
    app: CayuApp, policy: SettingToolPolicy, schema: Mapping[str, object], *, floored: bool
) -> SettingPolicyFacts:
    declared = next((item for item in app.managed_settings() if item.key == policy.setting), None)
    problem = policy.problem(declared, schema)
    allows = problem is None and not floored
    return SettingPolicyFacts(
        setting=policy.setting,
        key_argument=policy.key_argument,
        problem=problem,
        allowing_values=policy.allowing_values() if allows else (),
        default_allows=allows and declared is not None and policy.default_allows(declared),
    )


def _provenance(value: object, project_root: Path | None) -> RegistrationProvenance:
    target = value if inspect.isclass(value) or inspect.isfunction(value) else type(value)
    module = getattr(target, "__module__", None)
    qualname = getattr(target, "__qualname__", getattr(target, "__name__", None))
    symbol = ":".join(part for part in (module, qualname) if part) or "unavailable"
    if module == "__main__" or module is None:
        kind: Literal["project", "built_in", "external", "dynamic", "unavailable"] = "dynamic"
    elif module == "cayu" or module.startswith("cayu."):
        kind = "built_in"
    else:
        kind = "external"
    location: str | None = None
    try:
        source = inspect.getsourcefile(target)
    except (TypeError, OSError):
        source = None
    if source is not None and project_root is not None:
        try:
            relative = Path(source).resolve().relative_to(project_root)
        except (OSError, ValueError):
            pass
        else:
            kind = "project"
            location = relative.as_posix()
    if symbol == "unavailable":
        kind = "unavailable"
    return RegistrationProvenance(kind=kind, symbol=symbol, location=location)


def _registration_provenance(
    source: str | None,
    symbol: str | None,
    project_root: Path | None,
    *,
    fallback: object,
) -> RegistrationProvenance:
    if source is None or symbol is None:
        return _provenance(fallback, project_root)
    location: str | None = None
    kind: Literal["project", "built_in", "external", "dynamic", "unavailable"] = "external"
    if project_root is not None:
        try:
            location = Path(source).resolve().relative_to(project_root).as_posix()
        except (OSError, ValueError):
            pass
        else:
            kind = "project"
    if symbol.startswith("cayu."):
        kind = "built_in"
    return RegistrationProvenance(kind=kind, symbol=symbol, location=location)
