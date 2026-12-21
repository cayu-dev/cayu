from __future__ import annotations

import logging
import warnings
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from cayu import AgentSpec, CayuApp, CayuConfig, Tool, ToolEffect, ToolResult, ToolSpec
from cayu._validation import copy_durable_json_object, revalidate_model_input
from cayu.agents import AgentAuthoringState
from cayu.configuration import OperationsConfig
from cayu.context import RequestFootprintConfig
from cayu.environments import (
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    EnvironmentLifecyclePhase,
    EnvironmentLifecyclePolicy,
    EnvironmentSpec,
    ExecutionRequirements,
)
from cayu.evals import EvaluationTargetIdentity, ScriptedModelProvider
from cayu.providers import OpenAIWebSearch
from cayu.runtime import AppManifest
from cayu.sessions import RecoveryCleanupPolicy
from cayu.tools import (
    AllowlistRule,
    ArtifactExternalizingToolResultPolicy,
    DenyPatternRule,
    EveryCallRule,
    ExecCommandTool,
    ParameterConstrainedToolPolicy,
    ProcessCommandPolicy,
    RequiredAllowlistRule,
    RequiredFieldRule,
    ToolPolicyDecision,
)
from cayu.vaults import SecretRedactor
from cayu.workspaces import LocalWorkspace


class _SchemaTool(Tool):
    spec = ToolSpec(
        name="schema_tool",
        effect=ToolEffect.NONE,
        input_schema={
            "type": "object",
            "properties": {"token": {"const": "manifest-secret"}},
            "additionalProperties": False,
        },
    )

    async def run(self, ctx, args):
        return ToolResult(content="ok")


@pytest.mark.parametrize("decision", (ToolPolicyDecision.DENY, ToolPolicyDecision.REQUIRE_APPROVAL))
@pytest.mark.parametrize("custom", (False, True))
def test_manifest_parameter_policy_decision_is_concrete_static_evidence(decision, custom):
    class CustomPolicy(ParameterConstrainedToolPolicy):
        pass

    policy_type = CustomPolicy if custom else ParameterConstrainedToolPolicy
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="schema-only"),
        tools=[_SchemaTool()],
        tool_policy=policy_type({"schema_tool": (RequiredFieldRule("token"),)}, decision=decision),
    )
    manifest = app.describe()
    tool = manifest.agents[0].tools[0]
    assert tool.parameter_policy_decision == (None if custom else decision.value)
    assert tool.policy_coverage == ("unknown" if custom else "conditional")
    reconstructed = AppManifest.model_validate_json(manifest.model_dump_json())
    assert (
        reconstructed.agents[0].tools[0].parameter_policy_decision == tool.parameter_policy_decision
    )


@pytest.mark.parametrize("required", (False, True))
@pytest.mark.parametrize("catch_all", (False, True))
@pytest.mark.parametrize("decision", (ToolPolicyDecision.DENY, ToolPolicyDecision.REQUIRE_APPROVAL))
def test_manifest_catch_all_coverage_requires_actual_pattern_and_required_argument(
    required, catch_all, decision
):
    tool = _SchemaTool(
        ToolSpec(
            name="schema_tool",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"] if required else [],
            },
        )
    )
    rule = DenyPatternRule("text", patterns=(r"(?s).*" if catch_all else "forbidden",))
    # Public descriptions cannot substitute for the compiled runtime predicate.
    if not catch_all:
        rule.patterns = (r"(?s).*",)
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="schema-only"),
        tools=[tool],
        tool_policy=ParameterConstrainedToolPolicy({"schema_tool": (rule,)}, decision=decision),
    )
    manifest = app.describe()
    expected = "conditional"
    if required and catch_all:
        expected = "denied" if decision == ToolPolicyDecision.DENY else "approval_required"
    assert manifest.agents[0].tools[0].policy_coverage == expected


@pytest.mark.parametrize(
    ("decision", "expected"),
    (
        (ToolPolicyDecision.REQUIRE_APPROVAL, "approval_required"),
        (ToolPolicyDecision.DENY, "denied"),
    ),
)
def test_manifest_recognizes_every_call_rule_without_required_arguments(decision, expected):
    tool = _SchemaTool(
        ToolSpec(name="schema_tool", input_schema={"type": "object", "properties": {}})
    )
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="schema-only"),
        tools=[tool],
        tool_policy=ParameterConstrainedToolPolicy(
            {"schema_tool": (EveryCallRule(),)}, decision=decision
        ),
    )

    assert app.describe().agents[0].tools[0].policy_coverage == expected


@pytest.mark.parametrize("before", (False, True))
@pytest.mark.parametrize(
    "kind", ("required", "allowlist", "required_allowlist", "pattern", "custom")
)
def test_manifest_catch_all_rule_sequences_keep_custom_rules_conservative(before, kind):
    class CustomRule(RequiredFieldRule):
        pass

    extras = {
        "required": RequiredFieldRule("text"),
        "allowlist": AllowlistRule("text", values=("allowed",)),
        "required_allowlist": RequiredAllowlistRule("text", values=("allowed",)),
        "pattern": DenyPatternRule("text", patterns=("forbidden",)),
        "custom": CustomRule("text"),
    }
    catch_all = DenyPatternRule("text", patterns=(r"(?s).*",))
    extra = extras[kind]
    rules = (extra, catch_all) if before else (catch_all, extra)
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="schema-only"),
        tools=[
            _SchemaTool(
                ToolSpec(
                    name="schema_tool",
                    input_schema={
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                )
            )
        ],
        tool_policy=ParameterConstrainedToolPolicy(
            {"schema_tool": rules}, decision=ToolPolicyDecision.REQUIRE_APPROVAL
        ),
    )
    coverage = app.describe().agents[0].tools[0].policy_coverage
    assert coverage == ("conditional" if kind == "custom" else "approval_required")


class _PathSchemaTool(Tool):
    def __init__(
        self,
        *,
        posix_path: str,
        windows_path: str,
        reverse_path_keys: bool = False,
    ) -> None:
        path_properties = [
            (f"{posix_path}/alpha", {"const": "alpha"}),
            (f"{posix_path}/beta", {"const": "beta"}),
        ]
        if reverse_path_keys:
            path_properties.reverse()
        super().__init__(
            ToolSpec(
                name="path_schema_tool",
                effect=ToolEffect.NONE,
                input_schema={
                    "type": "object",
                    "description": f"Write the result to {posix_path} before returning.",
                    "comment": f"output:{posix_path}",
                    "properties": {
                        **dict(path_properties),
                        "output": {
                            "type": "string",
                            "default": posix_path,
                            "examples": [
                                windows_path,
                                f"file://{posix_path}",
                                "relative/output.txt",
                                "https://example.com/output",
                            ],
                        },
                    },
                    "additionalProperties": False,
                },
            )
        )

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _UnstableSchemaTool(Tool):
    def __init__(self, *, memory_address: str, timestamp: str) -> None:
        super().__init__(
            ToolSpec(
                name="unstable_schema_tool",
                effect=ToolEffect.NONE,
                input_schema={
                    "type": "object",
                    "properties": {
                        "manifest-secret": {
                            "description": f"Captured <object object at {memory_address}>",
                            "default": timestamp,
                        },
                        "debug": {
                            "description": f"Raw address {memory_address}",
                        },
                    },
                    "additionalProperties": False,
                },
            )
        )

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _UncalledEnvironmentFactory(EnvironmentFactory):
    def __init__(self) -> None:
        self.called = False

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        self.called = True
        raise AssertionError("describe() must not invoke environment factories")


def _described_app(*, reverse: bool = False) -> CayuApp:
    app = CayuApp(enable_logging=False)
    providers = (
        ScriptedModelProvider([], name="secondary"),
        ScriptedModelProvider([], name="primary"),
    )
    if reverse:
        providers = tuple(reversed(providers))
    for provider in providers:
        app.register_provider(
            provider,
            default=provider.name == "primary",
            model_patterns=("primary-*",) if provider.name == "primary" else (),
        )
    agents = (
        AgentSpec(name="writer", model="primary-small"),
        AgentSpec(name="reviewer", model="other", provider_name="secondary"),
    )
    if reverse:
        agents = tuple(reversed(agents))
    for agent in agents:
        app.register_agent(agent)
    app.register_environment(Environment(EnvironmentSpec(name="local")), default=True)
    return app


def test_describe_returns_a_deterministic_public_application_manifest() -> None:
    manifest = _described_app().describe()
    reversed_manifest = _described_app(reverse=True).describe()

    assert manifest.schema_version == "20"
    assert manifest.defaults.provider == "primary"
    assert manifest.defaults.environment == "local"
    assert [agent.name for agent in manifest.agents] == ["reviewer", "writer"]
    assert [agent.resolved_provider for agent in manifest.agents] == ["secondary", "primary"]
    assert [provider.name for provider in manifest.providers] == ["primary", "secondary"]
    assert manifest.environments[0].workspace_branch_capabilities == {
        "detail_code": "workspace_branching_unsupported",
        "isolation": False,
        "lifecycle_inspection": "unsupported",
        "net_changes": False,
        "publication": "unsupported",
        "recovery": "unsupported",
        "retention": "unsupported",
    }
    assert manifest.environments[0].workspace_branch_lifecycle == {
        "attached_count": 0,
        "statuses": (),
        "truncated": False,
    }
    assert manifest.model_dump(mode="json") == reversed_manifest.model_dump(mode="json")
    assert manifest.fingerprint == reversed_manifest.fingerprint
    assert len(manifest.fingerprint) == 64


def test_manifest_fingerprint_survives_durable_json_round_trip() -> None:
    target = EvaluationTargetIdentity(
        target_key="manifest-target",
        application_release_id="manifest-release",
        app_manifest=CayuApp(enable_logging=False).describe(),
    )
    stored = copy_durable_json_object(target.model_dump(mode="json"), "eval target")

    restored = EvaluationTargetIdentity.model_validate(stored)

    assert restored == target


def test_manifest_survives_defensive_model_revalidation() -> None:
    manifest = CayuApp(enable_logging=False).describe()

    restored = revalidate_model_input(manifest, AppManifest)

    assert restored == manifest
    assert restored is not manifest
    assert restored.runtime.configuration.values is not manifest.runtime.configuration.values


def test_environment_owner_capacity_is_manifested_and_fingerprinted() -> None:
    first = CayuApp(
        enable_logging=False,
        config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=1)),
    ).describe()
    second = CayuApp(
        enable_logging=False,
        config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=2)),
    ).describe()

    assert first.runtime.max_environment_lifecycle_owners == 1
    assert second.runtime.max_environment_lifecycle_owners == 2
    assert first.fingerprint != second.fingerprint


def test_environment_lifecycle_policy_is_manifested_and_fingerprinted() -> None:
    def described(timeout_seconds: float):
        app = CayuApp(enable_logging=False)
        app.register_environment(
            Environment(
                EnvironmentSpec(
                    name="sandbox",
                    lifecycle_policy=EnvironmentLifecyclePolicy(
                        lifecycle_timeout_seconds=timeout_seconds,
                        phase_timeout_seconds={EnvironmentLifecyclePhase.TRANSFER: 3.0},
                    ),
                )
            ),
            default=True,
        )
        return app.describe()

    first = described(20.0)
    second = described(21.0)

    policy = first.environments[0].lifecycle_policy
    assert policy is not None
    assert policy["lifecycle_timeout_seconds"] == 20.0
    assert policy["phase_timeout_seconds"]["transfer"] == 3.0
    assert first.fingerprint != second.fingerprint


def test_recovery_cleanup_policy_is_manifested_and_fingerprinted() -> None:
    first = CayuApp(
        enable_logging=False,
        config=CayuConfig(
            operations=OperationsConfig(
                recovery_cleanup_policy=RecoveryCleanupPolicy(step_timeout_seconds=1)
            )
        ),
    ).describe()
    second = CayuApp(
        enable_logging=False,
        config=CayuConfig(
            operations=OperationsConfig(
                recovery_cleanup_policy=RecoveryCleanupPolicy(step_timeout_seconds=2)
            )
        ),
    ).describe()

    assert first.runtime.recovery_cleanup_policy.step_timeout_seconds == 1
    assert second.runtime.recovery_cleanup_policy.step_timeout_seconds == 2
    assert first.fingerprint != second.fingerprint


def test_manifest_exposes_supported_workspace_branch_capability(tmp_path: Path) -> None:
    app = CayuApp(enable_logging=False)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="branch-capable"),
            workspace=LocalWorkspace(tmp_path),
        ),
        default=True,
    )

    capabilities = app.describe().environments[0].workspace_branch_capabilities

    assert capabilities == {
        "detail_code": "process_local_workspace_branches",
        "isolation": True,
        "lifecycle_inspection": "attached",
        "net_changes": True,
        "publication": "cooperative_atomic",
        "recovery": "process_local",
        "retention": "process_local",
    }


def test_manifest_preserves_branch_controls_while_redacting_capability_detail(
    tmp_path: Path,
) -> None:
    app = CayuApp(
        secret_redactor=SecretRedactor(["process_local", "workspace_branches"]),
        enable_logging=False,
    )
    app.register_environment(
        Environment(
            EnvironmentSpec(name="branch-capable"),
            workspace=LocalWorkspace(tmp_path),
        ),
        default=True,
    )

    capabilities = app.describe().environments[0].workspace_branch_capabilities

    assert capabilities["recovery"] == "process_local"
    assert capabilities["retention"] == "process_local"
    assert capabilities["publication"] == "cooperative_atomic"
    assert "workspace_branches" not in capabilities["detail_code"]
    assert "[REDACTED_SECRET]" in capabilities["detail_code"]


def test_manifest_rejects_mutated_branch_capabilities_without_diagnostic_exposure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from cayu.workspaces import WorkspaceBranchCapabilities

    canary = "mutated-capability-secret"

    class SecretBearingWrongType:
        def __repr__(self) -> str:
            return canary

        def __str__(self) -> str:
            return canary

    candidate = WorkspaceBranchCapabilities()
    object.__setattr__(candidate, "detail_code", SecretBearingWrongType())

    class MutatedCapabilityWorkspace(LocalWorkspace):
        def branch_capabilities(self) -> WorkspaceBranchCapabilities:
            return candidate

    app = CayuApp(enable_logging=False)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="mutated-capability"),
            workspace=MutatedCapabilityWorkspace(tmp_path),
        ),
        default=True,
    )

    with warnings.catch_warnings(record=True) as caught, caplog.at_level(logging.WARNING):
        manifest = app.describe()

    captured = capsys.readouterr()
    assert manifest.environments[0].workspace_branch_capabilities["detail_code"] == (
        "workspace_branch_capability_evidence_invalid"
    )
    diagnostic_text = "\n".join(
        [
            repr(manifest),
            str(manifest),
            *(str(item.message) for item in caught),
            caplog.text,
            captured.out,
            captured.err,
        ]
    )
    assert canary not in diagnostic_text


def test_request_footprint_config_is_safely_manifested_and_fingerprinted() -> None:
    enabled = CayuApp(
        request_footprint=RequestFootprintConfig(
            fingerprint_key_id="manifest-key",
            fingerprint_key=SecretStr("m" * 32),
        ),
        enable_logging=False,
    ).describe()
    disabled = CayuApp(
        request_footprint=RequestFootprintConfig(enabled=False),
        enable_logging=False,
    ).describe()

    assert enabled.runtime.request_footprint.model_dump(mode="json") == {
        "enabled": True,
        "fingerprint_key_id": "manifest-key",
        "fingerprinting_enabled": True,
        "footprint_schema_version": 7,
        "canonicalization_version": 1,
    }
    assert disabled.runtime.request_footprint.enabled is False
    assert enabled.fingerprint != disabled.fingerprint
    assert "m" * 32 not in enabled.model_dump_json()


def test_hosted_web_search_authority_is_manifested_and_fingerprinted() -> None:
    low = CayuApp(enable_logging=False)
    low.register_agent(
        AgentSpec(name="researcher", model="gpt-5.6"),
        hosted_tools=[
            OpenAIWebSearch(
                search_context_size="low",
                external_web_access=False,
                allowed_domains=("openai.com",),
            )
        ],
    )
    high = CayuApp(enable_logging=False)
    high.register_agent(
        AgentSpec(name="researcher", model="gpt-5.6"),
        hosted_tools=[OpenAIWebSearch(search_context_size="high")],
    )

    assert low.describe().agents[0].hosted_tools[0].model_dump(mode="json") == {
        "type": "openai_web_search",
        "settings": {
            "search_context_size": "low",
            "external_web_access": False,
            "allowed_domains": ["openai.com"],
            "blocked_domains": [],
            "return_token_budget": "default",
            "include_sources": True,
        },
    }
    assert low.describe().fingerprint != high.describe().fingerprint


def test_tool_result_projection_policy_is_manifested_and_fingerprinted() -> None:
    default = CayuApp(enable_logging=False).describe()
    externalizing = CayuApp(
        enable_logging=False,
        tool_result_projection_policy=ArtifactExternalizingToolResultPolicy(),
    ).describe()
    tuned = CayuApp(
        enable_logging=False,
        tool_result_projection_policy=ArtifactExternalizingToolResultPolicy(
            max_inline_bytes=256,
            max_inline_token_estimate=None,
            preview_bytes=1,
            chars_per_token=2,
        ),
    ).describe()

    assert default.runtime.tool_result_projection_policy is None
    assert externalizing.runtime.tool_result_projection_policy is not None
    assert externalizing.runtime.tool_result_projection_policy.identity == (
        "cayu.artifact_externalizing_tool_result.v1"
    )
    assert externalizing.runtime.tool_result_projection_policy.max_inline_bytes == 32 * 1024
    assert externalizing.runtime.tool_result_projection_policy.max_inline_token_estimate == 8 * 1024
    assert externalizing.runtime.tool_result_projection_policy.preview_bytes == 2 * 1024
    assert externalizing.runtime.tool_result_projection_policy.token_estimation_method == (
        "unicode_codepoints_divided_by_4_ceiling_v1"
    )
    assert tuned.runtime.tool_result_projection_policy is not None
    assert tuned.runtime.tool_result_projection_policy.identity == (
        externalizing.runtime.tool_result_projection_policy.identity
    )
    assert tuned.runtime.tool_result_projection_policy.max_inline_bytes == 256
    assert tuned.runtime.tool_result_projection_policy.max_inline_token_estimate is None
    assert tuned.runtime.tool_result_projection_policy.preview_bytes == 1
    assert tuned.runtime.tool_result_projection_policy.token_estimation_method == (
        "unicode_codepoints_divided_by_2_ceiling_v1"
    )
    assert default.fingerprint != externalizing.fingerprint
    assert externalizing.fingerprint != tuned.fingerprint


def test_agent_authoring_state_is_typed_copied_and_fingerprinted() -> None:
    spec = AgentSpec(
        name="generated",
        model="model",
        authoring_state=AgentAuthoringState.UNFINISHED_GENERATED_TRACER_BULLET,
    )
    app = CayuApp(enable_logging=False)
    app.register_agent(spec)

    marked = app.describe()
    spec.authoring_state = None

    assert app.get_agent("generated").spec.authoring_state is (
        AgentAuthoringState.UNFINISHED_GENERATED_TRACER_BULLET
    )
    assert marked.agents[0].authoring_state is (
        AgentAuthoringState.UNFINISHED_GENERATED_TRACER_BULLET
    )

    complete = CayuApp(enable_logging=False)
    complete.register_agent(AgentSpec(name="generated", model="model"))
    completed_manifest = complete.describe()

    assert completed_manifest.agents[0].authoring_state is None
    assert marked.fingerprint != completed_manifest.fingerprint

    with pytest.raises(ValidationError, match="authoring_state"):
        AgentSpec(name="bad", model="model", authoring_state="complete")


def test_manifest_reports_prompt_presence_without_exposing_prompt_content() -> None:
    without_prompt = CayuApp(enable_logging=False)
    without_prompt.register_agent(AgentSpec(name="writer", model="model"))
    with_prompt = CayuApp(enable_logging=False)
    with_prompt.register_agent(
        AgentSpec(
            name="writer",
            model="model",
            system_prompt="private low entropy prompt text",
        )
    )

    absent = without_prompt.describe()
    present = with_prompt.describe()

    assert absent.agents[0].has_system_prompt is False
    assert present.agents[0].has_system_prompt is True
    assert "private low entropy prompt text" not in present.model_dump_json()
    assert absent.fingerprint != present.fingerprint

    changed_prompt = CayuApp(enable_logging=False)
    changed_prompt.register_agent(
        AgentSpec(name="writer", model="model", system_prompt="different private prompt")
    )
    assert changed_prompt.describe().fingerprint == present.fingerprint


def test_manifest_reports_and_fingerprints_targeted_tool_mode() -> None:
    disabled = CayuApp(enable_logging=False)
    disabled.register_agent(AgentSpec(name="writer", model="model"))
    enabled = CayuApp(enable_logging=False)
    enabled.register_agent(
        AgentSpec(name="writer", model="model"),
        targeted_tool_mode="call_tool",
    )

    disabled_manifest = disabled.describe()
    enabled_manifest = enabled.describe()
    assert disabled_manifest.agents[0].targeted_tool_mode is None
    assert enabled_manifest.agents[0].targeted_tool_mode == "call_tool"
    assert disabled_manifest.fingerprint != enabled_manifest.fingerprint


def test_agent_execution_requirements_are_typed_and_fingerprinted() -> None:
    trusted = CayuApp(enable_logging=False)
    trusted.register_agent(AgentSpec(name="worker", model="model"))

    isolated = CayuApp(enable_logging=False)
    isolated.register_agent(
        AgentSpec(name="worker", model="model"),
        execution_requirements=ExecutionRequirements.untrusted(),
    )

    trusted_manifest = trusted.describe()
    isolated_manifest = isolated.describe()

    assert trusted_manifest.agents[0].execution_requirements == ExecutionRequirements.trusted()
    assert isolated_manifest.agents[0].execution_requirements == (ExecutionRequirements.untrusted())
    assert trusted_manifest.fingerprint != isolated_manifest.fingerprint


def test_manifest_redacts_executable_paths_without_invalidating_typed_sets() -> None:
    app = CayuApp(enable_logging=False)
    requirements = ExecutionRequirements.trusted(
        required_executables=("/private/first/python", "/private/second/pytest", "git"),
    )
    app.register_agent(AgentSpec(name="worker", model="model"), execution_requirements=requirements)
    manifest = app.describe()
    executables = manifest.agents[0].execution_requirements.required_executables
    assert len(executables) == 3
    assert executables == tuple(sorted(set(executables)))
    assert "/private" not in manifest.model_dump_json()
    assert type(manifest).model_validate_json(manifest.model_dump_json()) == manifest
    assert requirements.required_executables == (
        "/private/first/python",
        "/private/second/pytest",
        "git",
    )


def test_manifest_reports_command_policy_posture_without_policy_internals() -> None:
    bare = CayuApp(enable_logging=False)
    bare.register_agent(
        AgentSpec(name="worker", model="model"),
        tools=[ExecCommandTool()],
    )

    guarded = CayuApp(enable_logging=False)
    guarded.register_agent(
        AgentSpec(name="worker", model="model"),
        tools=[
            ExecCommandTool(
                policy=ProcessCommandPolicy(
                    allowed_executables=["python3"],
                    allowed_cwds=["/workspace"],
                )
            )
        ],
    )

    bare_tool = bare.describe().agents[0].tools[0]
    guarded_manifest = guarded.describe()
    guarded_tool = guarded_manifest.agents[0].tools[0]

    assert bare_tool.command_policy is None
    assert guarded_tool.command_policy == "ProcessCommandPolicy"
    assert "python3" not in guarded_manifest.model_dump_json()
    assert "/workspace" not in guarded_manifest.model_dump_json()


def test_describe_reports_no_default_for_a_non_default_static_environment() -> None:
    app = CayuApp(enable_logging=False)
    app.register_environment(Environment(EnvironmentSpec(name="optional")), default=False)

    manifest = app.describe()

    assert manifest.defaults.environment is None
    assert [(item.name, item.is_default) for item in manifest.environments] == [("optional", False)]


def test_describe_reports_no_default_for_a_non_default_environment_factory() -> None:
    app = CayuApp(enable_logging=False)
    factory = _UncalledEnvironmentFactory()
    app.register_environment_factory(
        EnvironmentSpec(name="optional"),
        factory,
        default=False,
    )

    manifest = app.describe()

    assert manifest.defaults.environment is None
    assert [(item.name, item.is_default) for item in manifest.environments] == [("optional", False)]
    assert factory.called is False


def test_explicit_default_replaces_the_previous_default_and_non_default_does_not() -> None:
    app = CayuApp(enable_logging=False)
    optional_factory = _UncalledEnvironmentFactory()
    replacement_factory = _UncalledEnvironmentFactory()
    app.register_environment(
        Environment(EnvironmentSpec(name="primary")),
        default=True,
    )
    app.register_environment_factory(
        EnvironmentSpec(name="optional"),
        optional_factory,
        default=False,
    )

    before_replacement = app.describe()

    assert before_replacement.defaults.environment == "primary"
    assert {item.name: item.is_default for item in before_replacement.environments} == {
        "optional": False,
        "primary": True,
    }

    app.register_environment_factory(
        EnvironmentSpec(name="replacement"),
        replacement_factory,
        default=True,
    )
    after_replacement = app.describe()

    assert after_replacement.defaults.environment == "replacement"
    assert {item.name: item.is_default for item in after_replacement.environments} == {
        "optional": False,
        "primary": False,
        "replacement": True,
    }
    assert optional_factory.called is False
    assert replacement_factory.called is False


def test_manifest_is_public_versioned_redacted_and_deeply_read_only(tmp_path: Path) -> None:
    app = CayuApp(
        enable_logging=False,
        secret_redactor=SecretRedactor("manifest-secret"),
    )
    app.register_agent(
        AgentSpec(name="reader", model="manifest-secret"),
        tools=[_SchemaTool()],
    )
    factory = _UncalledEnvironmentFactory()
    app.register_environment_factory(EnvironmentSpec(name="dynamic"), factory)

    manifest = app.describe(project_root=tmp_path)
    payload = manifest.model_dump_json()
    schema = AppManifest.model_json_schema(mode="serialization")

    assert schema["properties"]["schema_version"]["enum"] == ["18", "19", "20"]
    assert "manifest-secret" not in payload
    assert str(tmp_path) not in payload
    assert factory.called is False
    capabilities = {item.name: item for item in manifest.capabilities}
    assert capabilities["environments"].declared is True
    assert capabilities["workspaces"].declared is False
    assert capabilities["runners"].declared is False
    assert capabilities["artifacts"].declared is False
    tool_schema = manifest.agents[0].tools[0].input_schema
    with pytest.raises(TypeError):
        tool_schema["new"] = "value"  # type: ignore[index]
    with pytest.raises(TypeError):
        tool_schema["properties"]["token"] = {}  # type: ignore[index]


def test_manifest_normalizes_nested_absolute_schema_paths_before_fingerprinting() -> None:
    def describe(
        *,
        posix_path: str,
        windows_path: str,
        reverse_path_keys: bool = False,
    ) -> AppManifest:
        app = CayuApp(enable_logging=False)
        app.register_agent(
            AgentSpec(name="reader", model="model"),
            tools=[
                _PathSchemaTool(
                    posix_path=posix_path,
                    windows_path=windows_path,
                    reverse_path_keys=reverse_path_keys,
                )
            ],
        )
        return app.describe()

    first = describe(
        posix_path="/private/tmp/host-a/output.txt",
        windows_path=r"C:\Users\alice\output.txt",
    )
    second = describe(
        posix_path="/var/tmp/host-b/output.txt",
        windows_path=r"D:\Users\bob\output.txt",
        reverse_path_keys=True,
    )

    schema = first.agents[0].tools[0].input_schema
    assert schema["description"] == "Write the result to [ABSOLUTE_PATH] before returning."
    assert schema["comment"] == "output:[ABSOLUTE_PATH]"
    assert "[ABSOLUTE_PATH]" in schema["properties"]
    assert schema["properties"]["[ABSOLUTE_PATH]"]["const"] == "alpha"
    assert schema["properties"]["[ABSOLUTE_PATH]_2"]["const"] == "beta"
    output = schema["properties"]["output"]
    assert output["default"] == "[ABSOLUTE_PATH]"
    assert output["examples"] == (
        "[ABSOLUTE_PATH]",
        "[ABSOLUTE_PATH]",
        "relative/output.txt",
        "https://example.com/output",
    )
    assert "/private/tmp/host-a" not in first.model_dump_json()
    assert r"C:\\Users\\alice" not in first.model_dump_json()
    assert first.fingerprint == second.fingerprint


def test_manifest_normalizes_secrets_and_unstable_schema_strings_before_fingerprinting() -> None:
    def describe(*, memory_address: str, timestamp: str) -> AppManifest:
        app = CayuApp(
            enable_logging=False,
            secret_redactor=SecretRedactor("manifest-secret"),
        )
        app.register_agent(
            AgentSpec(name="reader", model="model"),
            tools=[
                _UnstableSchemaTool(
                    memory_address=memory_address,
                    timestamp=timestamp,
                )
            ],
        )
        return app.describe()

    first = describe(
        memory_address="0xDEADBEEF",
        timestamp="2026-07-13T23:59:59+00:00",
    )
    second = describe(
        memory_address="0xCAFEBABE",
        timestamp="2027-08-14T12:34:56.123456Z",
    )

    payload = first.model_dump_json()
    schema = first.agents[0].tools[0].input_schema
    assert "manifest-secret" not in payload
    assert "0xDEADBEEF" not in payload
    assert "2026-07-13T23:59:59+00:00" not in payload
    assert "[REDACTED_SECRET]" in schema["properties"]
    assert schema["properties"]["[REDACTED_SECRET]"]["description"] == (
        "Captured [OBJECT_REPRESENTATION]"
    )
    assert schema["properties"]["[REDACTED_SECRET]"]["default"] == "[TIMESTAMP]"
    assert schema["properties"]["debug"]["description"] == ("Raw address [MEMORY_ADDRESS]")
    assert first.fingerprint == second.fingerprint


def test_manifest_rejects_non_json_schema_payloads() -> None:
    with pytest.raises(ValidationError, match="JSON-compatible"):
        AppManifest.model_validate(
            {
                "schema_version": "18",
                "fingerprint": "0" * 64,
                "agents": [
                    {
                        "name": "agent",
                        "model": "model",
                        "configured_provider": None,
                        "resolved_provider": None,
                        "provider_resolution": "missing",
                        "execution_requirements": ExecutionRequirements.trusted().model_dump(
                            mode="json"
                        ),
                        "tools": [
                            {
                                "name": "bad",
                                "description": "",
                                "effect": "none",
                                "parallel_safe": True,
                                "input_schema": {"bad": object()},
                                "policy_coverage": "allowed",
                                "registration_provenance": {
                                    "kind": "unavailable",
                                    "symbol": "unavailable",
                                },
                                "implementation_provenance": {
                                    "kind": "unavailable",
                                    "symbol": "unavailable",
                                },
                            }
                        ],
                        "tool_policy": "AllowAllToolPolicy",
                        "context_policy": "FullContextPolicy",
                        "registration_provenance": {
                            "kind": "unavailable",
                            "symbol": "unavailable",
                        },
                        "implementation_provenance": {
                            "kind": "unavailable",
                            "symbol": "unavailable",
                        },
                    }
                ],
                "providers": [],
                "environments": [],
                "stores": {
                    "session": "InMemorySessionStore",
                    "task": None,
                    "knowledge": None,
                    "budget": "InMemoryBudgetStore",
                    "budget_ledger": "InMemoryBudgetLedger",
                    "event_watcher": "InMemoryEventWatcherStore",
                },
                "defaults": {"provider": None, "environment": None},
                "runtime": {
                    "dispatcher": "InlineDispatcher",
                    "retry_policy": None,
                    "budget_policy": None,
                    "runtime_hooks": [],
                    "loop_policies": [],
                    "event_sinks": [],
                    "mcp_manifest_policy": None,
                    "context_counting": "ContextCountingConfig",
                    "request_footprint": {
                        "enabled": True,
                        "fingerprint_key_id": None,
                        "fingerprinting_enabled": False,
                        "footprint_schema_version": 7,
                        "canonicalization_version": 1,
                    },
                    "max_file_attachment_bytes": 1,
                    "max_total_file_attachment_bytes": 1,
                    "max_file_attachments_per_request": 1,
                    "tool_timeout_seconds": None,
                    "max_parallel_tool_calls": 1,
                    "max_environment_lifecycle_owners": 256,
                    "recovery_cleanup_policy": {
                        "step_timeout_seconds": 30.0,
                        "overall_timeout_seconds": 120.0,
                        "max_supervised_tasks": 256,
                    },
                },
                "capabilities": [],
            }
        )


@pytest.mark.parametrize(
    ("base", "tool_name", "expected"),
    (
        (None, "read_file", "allowed"),
        (None, "run_command", "conditional"),
        ("approve_write", "write_file", "approval_required"),
        ("approve_write", "read_file", "allowed"),
        ("approve_write", "run_command", "conditional"),
        ("deny_delete", "delete_file", "denied"),
    ),
)
def test_manifest_derives_structured_command_policy_coverage(base, tool_name, expected):
    from cayu.runtime.manifest import _tool_policy_coverage
    from cayu.tools import AlwaysRequireApprovalToolPolicy, StaticToolPolicy
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    # Coverage reads only the policy type and its base policy, not the toolchain profile.
    policy = object.__new__(StructuredCommandToolPolicy)
    policy._base_policy = {
        None: None,
        "approve_write": AlwaysRequireApprovalToolPolicy(tools=["write_file"]),
        "deny_delete": StaticToolPolicy(deny=["delete_file"]),
    }[base]

    assert _tool_policy_coverage(policy, tool_name, {}) == expected
