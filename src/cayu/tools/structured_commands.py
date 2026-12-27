"""Closed selector-plus-argv command execution for admitted coding toolchains."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import MappingProxyType
from typing import Any, Protocol, cast, runtime_checkable

from pydantic import ValidationError

from cayu._command_diagnostics import CommandDenialCode, CommandValidationError
from cayu._validation import canonical_durable_json_bytes, copy_json_value
from cayu.artifacts.base import ArtifactMetadata, ArtifactScope
from cayu.environments._dependency_install import (
    dependency_failure_status,
    prepare_toolchain_dependencies,
)
from cayu.environments.admission import ExecutionAdmissionCandidate
from cayu.environments.coding_toolchains import (
    CodingCommandAuthority,
    CodingToolchainError,
    CodingToolchainProfile,
    ensure_coding_toolchain_runner_admission,
    owned_coding_toolchain_profile,
)
from cayu.environments.docker_toolchains import (
    DockerCodingToolchainProfile,
)
from cayu.runners.base import (
    CommandEndedBy,
    ExecCommand,
    ExecResult,
    Runner,
    RunnerExecutionError,
    runner_workspace_mutation_settlement,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.tools._errors import structured_invalid_arguments, tool_argument_validation
from cayu.tools._terminal_bounds import (
    DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES,
    TERMINAL_PAYLOAD_FIT_MARGIN_BYTES,
    bounded_terminal_result,
    call_payload_bound,
    tool_terminal_payload_bound,
)
from cayu.tools.base import (
    DurableToolRecoveryAuthority,
    DurableToolRecoveryEvidence,
    DurableToolRecoveryIdentity,
    Tool,
    ToolContext,
    ToolEffect,
    ToolExecutableRequirement,
    ToolExecutionRequirement,
    ToolResult,
    ToolSpec,
    WorkspaceHandle,
    _runtime_tool_invocation_authority,
)
from cayu.tools.commands import (
    CommandPolicy,
    CommandPolicyDecision,
    CommandPolicyResult,
    CommandRequest,
    ExecCommandTool,
    _command_output_encoding,
    _command_output_label,
    _command_output_preview_encoding,
    _portable_command_output,
)
from cayu.tools.display import ToolDisplay
from cayu.tools.policy import (
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
)
from cayu.workspaces.base import (
    Workspace,
    WorkspaceContentManifest,
    WorkspaceGitEntry,
    WorkspaceGitEntryListResult,
    WorkspaceManifestLimits,
    WorkspaceReadResult,
)

RUN_COMMAND_RESULT_SCHEMA = "cayu.run_command_result.v1"
STRUCTURED_COMMAND_TOOL_POLICY_SCHEMA = "cayu.structured_command_tool_policy.v1"
_OUTPUT_TRUNCATION_MARKER = "\n[command output preview truncated]"
# Room a journaled result leaves for the fields terminal recovery adds
# (``recovered``, ``replayed`` and ``dispatch``, about 64 bytes).
_RECOVERY_EVIDENCE_HEADROOM_BYTES = 256
# The model is told which paths broke a selector's mutation scope; the durable
# evidence keeps only their identity. Longer or unprintable paths are counted.
_MODEL_CONTENT_MAX_NAMED_PATHS = 5
_MODEL_CONTENT_MAX_PATH_CHARS = 200
_COMMAND_ERROR_EXPLANATIONS = MappingProxyType(
    {
        "workspace_observation_incomplete": (
            "Cayu could not observe the whole workspace after the command, so its "
            "workspace changes are unproven."
        ),
        "workspace_cleanup_deferred": "The runner has not finished settling the command.",
        "workspace_cleanup_uncertain": "The runner could not prove that the command settled.",
        "output_publication_incomplete": "The complete command output could not be retained.",
    }
)
# A command observes the workspace within the manifest limits the workspace
# declares, normally its environment's transfer limits, or within these.
_COMMAND_MANIFEST_MAX_PATHS = 10_000
_COMMAND_MANIFEST_MAX_FILE_BYTES = 8 * 1024 * 1024
_COMMAND_MANIFEST_MAX_TOTAL_BYTES = 64 * 1024 * 1024
# The journal record keeps the before manifest, five durable JSON nodes per
# path, and a durable record holds at most 250,000 nodes.
_COMMAND_MANIFEST_MAX_PATHS_CEILING = 40_000
_COMMAND_MANIFEST_MAX_TOTAL_BYTES_CEILING = 64 * 1024 * 1024 * 1024
_COMMAND_JOURNAL_RECORD_TYPE = "cayu.run_command.journal"
_COMMAND_JOURNAL_SCHEMA_VERSION = 2
_DURABLE_RUNNER_OPERATION_SCHEMA = "cayu.durable_runner_operation.v1"


class _WorkspaceManifestError(RuntimeError):
    """A complete bounded command mutation observation was unavailable."""


class _CommandJournalError(RuntimeError):
    """A durable structured-command dispatch boundary could not be advanced safely."""


@dataclass(frozen=True)
class _WorkspaceCommandManifest:
    entries: tuple[tuple[str, str, int, str], ...]
    total_bytes: int

    @property
    def fingerprint(self) -> str:
        return (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(
                    {
                        "entries": [list(entry) for entry in self.entries],
                        "total_bytes": self.total_bytes,
                    },
                    "structured_command_workspace_manifest",
                )
            ).hexdigest()
        )

    @property
    def paths(self) -> dict[str, tuple[str, int, str]]:
        return {
            path: (content_sha256, size, git_mode)
            for path, content_sha256, size, git_mode in self.entries
        }


class _StructuredCommandJournal:
    """Runtime-owned durable boundary for one structured command dispatch."""

    def __init__(self, authority: Any, storage_key: str, record: dict[str, Any]) -> None:
        self.authority = authority
        self.storage_key = storage_key
        self.record = record

    async def mark_dispatching(self) -> None:
        if self.record.get("state") != "prepared":
            raise _CommandJournalError("Structured-command journal is not prepared.")
        desired = _copy_command_journal_record(self.record)
        desired["state"] = "dispatching"
        await self._advance(desired)

    async def terminal(self, result: ToolResult) -> None:
        if self.record.get("state") != "dispatching":
            raise _CommandJournalError("Structured-command journal is not dispatching.")
        desired = _copy_command_journal_record(self.record)
        desired["state"] = "terminal"
        desired["terminal_result"] = result.model_dump(mode="json")
        try:
            desired = self.authority.seal_durable_output(desired)
        except Exception as exc:
            raise _CommandJournalError("Structured-command terminal sealing failed.") from exc
        await self._advance(desired)

    async def checkpoint_runner_terminal(
        self,
        result: ToolResult,
        *,
        timing: Mapping[str, object],
    ) -> None:
        """Persist redacted process/output/cleanup evidence before projection."""

        if self.record.get("state") != "dispatching":
            raise _CommandJournalError("Structured-command journal is not dispatching.")
        await self._advance(_with_runner_terminal(self.record, result, timing))

    async def checkpoint_timeout(self, result: ExecResult) -> None:
        """Keep a timed-out result whose cleanup may remove the sandbox and its receipt.

        It has no cleanup evidence yet, so recovery settles the stop itself.
        """

        await self._advance(
            _with_runner_terminal(
                self.record,
                _raw_command_tool_result(result),
                {
                    "started_at": None,
                    "finished_at": datetime.now(UTC).isoformat(),
                    "duration_ms": None,
                },
            )
        )

    async def _advance(self, desired: dict[str, Any]) -> None:
        expected = self.record
        try:
            persisted = await self.authority.compare_and_set_durable_operation(
                self.storage_key,
                expected,
                desired,
                {},
            )
        except Exception as exc:
            persisted = await self.authority.load_durable_operation(self.storage_key)
            if persisted != desired:
                raise _CommandJournalError(
                    "Structured-command journal publication failed."
                ) from exc
        if persisted != desired:
            raise _CommandJournalError(
                "Structured-command journal publication returned conflicting evidence."
            )
        self.record = desired


def _with_runner_terminal(
    record: Mapping[str, Any], result: ToolResult, timing: Mapping[str, object]
) -> dict[str, Any]:
    """Return the journal record with the runner's result, before its projection."""

    desired = _copy_command_journal_record(record)
    desired["runner_terminal_result"] = result.model_dump(mode="json")
    desired["runner_terminal_timing"] = copy_json_value(dict(timing), "runner_timing")
    desired["runner_terminal_identity"] = _runner_terminal_identity(result)
    return desired


@runtime_checkable
class _ReceiptAdmissionRunner(Protocol):
    def execution_admission_candidate(self) -> ExecutionAdmissionCandidate | None: ...


class _AdmittedStructuredCommandPolicy(CommandPolicy):
    """Defense in depth for commands already resolved by :class:`RunCommandTool`."""

    def __init__(
        self,
        profile: CodingToolchainProfile,
        authority: CodingCommandAuthority,
    ) -> None:
        self._profile = profile
        self._authority = authority
        self._identity = ExecutionProfileBehaviorIdentity(
            name="cayu.structured_command_policy",
            behavior_version="1",
            implementation_version=profile.fingerprint,
        )

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return self._identity

    async def evaluate(
        self,
        ctx: ToolContext,
        request: CommandRequest,
    ) -> CommandPolicyResult:
        del ctx
        command = request.command
        if command.kind != "process" or command.argv is None or command.shell is not None:
            return _denied("Structured command authority permits only direct process argv.")
        argv = tuple(command.argv)
        authority = self._authority
        prefix = (authority.executable, *authority.fixed_arguments)
        suffix = authority.suffix_arguments
        if len(argv) < len(prefix) + len(suffix) or argv[: len(prefix)] != prefix:
            return _denied("Resolved command does not match its selected authority.")
        if suffix and argv[-len(suffix) :] != suffix:
            return _denied("Resolved command does not match its selected authority.")
        end = len(argv) - len(suffix) if suffix else len(argv)
        arguments = argv[len(prefix) : end]
        try:
            authority.validate_model_arguments(arguments)
            working_directory = _relative_working_directory(
                request.canonical_cwd,
                workspace_path=self._profile.workspace_path,
            )
            authority.validate_working_directory(working_directory)
        except ValueError:
            return _denied("Resolved command does not match its selected authority.")
        if (
            request.cwd != (None if working_directory == "." else working_directory)
            or request.env != authority.environment
            or request.stdin is not None
            or request.timeout_s > authority.timeout_seconds
        ):
            return _denied("Resolved command does not match its selected authority.")
        return CommandPolicyResult(decision=CommandPolicyDecision.ALLOW)


class _AdmittedStructuredCommandCataloguePolicy(CommandPolicy):
    """Identity-bearing exact policy for every selector in one profile."""

    def __init__(self, profile: CodingToolchainProfile) -> None:
        self._policies = tuple(
            _AdmittedStructuredCommandPolicy(profile, authority)
            for authority in profile.structured_command_authorities
        )
        self._identity = ExecutionProfileBehaviorIdentity(
            name="cayu.structured_command_catalogue_policy",
            behavior_version="1",
            implementation_version=profile.fingerprint,
        )

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return self._identity

    async def evaluate(
        self,
        ctx: ToolContext,
        request: CommandRequest,
    ) -> CommandPolicyResult:
        for policy in self._policies:
            verdict = await policy.evaluate(ctx, request)
            if verdict.decision is CommandPolicyDecision.ALLOW:
                return verdict
        return _denied("Resolved command does not match the admitted selector catalogue.")


class StructuredCommandToolPolicy(ToolPolicy):
    """Resolve structured commands before runtime policy and durable approval."""

    def __init__(
        self,
        *,
        toolchain_profile: CodingToolchainProfile,
        base_policy: ToolPolicy | None = None,
    ) -> None:
        owned_profile = owned_coding_toolchain_profile(toolchain_profile)
        if base_policy is not None and not isinstance(base_policy, ToolPolicy):
            raise TypeError("base_policy must implement ToolPolicy or be None.")
        self._profile = owned_profile
        self._authorities = {
            item.selector: item for item in self._profile.structured_command_authorities
        }
        if not self._authorities:
            raise ValueError("toolchain_profile must expose at least one structured command.")
        self._base_policy = base_policy
        base_identity = None if base_policy is None else base_policy.execution_profile_identity
        if base_policy is not None and base_identity is None:
            self._identity = None
        else:
            material = {
                "schema": STRUCTURED_COMMAND_TOOL_POLICY_SCHEMA,
                "toolchain_profile_fingerprint": self._profile.fingerprint,
                "base_policy_identity": (
                    None if base_identity is None else base_identity.model_dump(mode="json")
                ),
                **_neutral_admission_material(self._profile),
            }
            self._identity = ExecutionProfileBehaviorIdentity(
                name="cayu.structured_command_tool_policy",
                behavior_version="2",
                implementation_version="sha256:"
                + sha256(
                    canonical_durable_json_bytes(material, "structured_command_tool_policy")
                ).hexdigest(),
            )

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        return self._identity

    def _execution_profile_material(self) -> dict[str, object] | None:
        if self._identity is None:
            return None
        return {
            "schema": STRUCTURED_COMMAND_TOOL_POLICY_SCHEMA,
            "profile_fingerprint": self._profile.fingerprint,
            "identity": self._identity.model_dump(mode="json"),
            **_neutral_admission_material(self._profile),
        }

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if self._base_policy is not None:
            base_result = await self._base_policy.authorize(request)
            if type(base_result) is not ToolPolicyResult:
                raise TypeError("base_policy must return an exact ToolPolicyResult.")
            if base_result.decision is not ToolPolicyDecision.ALLOW:
                return base_result
        if request.tool_name != "run_command":
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        try:
            authority, arguments, working_directory, timeout_seconds, output_mode = (
                _resolve_structured_command_request(self._authorities, request.arguments)
            )
        except CommandValidationError as exc:
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                command_denial_code=exc.code,
            )
        except ValueError:
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                reason="Structured command request does not match its admitted authority.",
                metadata={
                    "schema": STRUCTURED_COMMAND_TOOL_POLICY_SCHEMA,
                    "error": "structured_command_authority_mismatch",
                    "toolchain_profile_fingerprint": self._profile.fingerprint,
                },
            )
        argv = authority.command_argv(arguments)
        metadata = {
            "schema": STRUCTURED_COMMAND_TOOL_POLICY_SCHEMA,
            "selector": authority.selector,
            "selector_revision": authority.revision,
            "selector_fingerprint": authority.fingerprint,
            "argv_sha256": _argv_digest(argv),
            "argument_count": len(arguments),
            "working_directory_sha256": "sha256:"
            + sha256(working_directory.encode("utf-8")).hexdigest(),
            "effect": authority.effect,
            "parallel_safe": authority.parallel_safe,
            "idempotent": authority.idempotent,
            "timeout_seconds": timeout_seconds,
            "max_output_bytes": authority.max_output_bytes,
            "output_mode": output_mode,
            "environment_identity": _environment_identity(authority),
            "mutation_scope_identity": _mutation_scope_identity(authority),
            **self._profile.evidence(),
        }
        if authority.approval == "required":
            return ToolPolicyResult(
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                reason="Structured command selector requires durable application approval.",
                metadata=metadata,
                approval_expires_in_seconds=authority.approval_expires_in_seconds,
            )
        return ToolPolicyResult(
            decision=ToolPolicyDecision.ALLOW,
            metadata=metadata,
        )


def _resolve_structured_command_request(
    authorities: Mapping[str, CodingCommandAuthority],
    args: dict,
) -> tuple[CodingCommandAuthority, tuple[str, ...], str, int, str]:
    if type(args) is not dict:
        raise CommandValidationError(CommandDenialCode.ARGUMENT_SHAPE)
    allowed = {"selector", "args", "workingDirectory", "timeoutSeconds", "outputMode"}
    if set(args) - allowed or "selector" not in args:
        raise CommandValidationError(CommandDenialCode.ARGUMENT_SHAPE)
    selector = args.get("selector")
    if type(selector) is not str:
        raise CommandValidationError(CommandDenialCode.ARGUMENT_SHAPE)
    authority = authorities.get(selector)
    if authority is None:
        raise CommandValidationError(CommandDenialCode.UNKNOWN_SELECTOR)
    raw_arguments = args.get("args", [])
    if type(raw_arguments) is not list or any(type(item) is not str for item in raw_arguments):
        raise CommandValidationError(CommandDenialCode.ARGUMENT_SHAPE)
    if not authority.min_arguments <= len(raw_arguments) <= authority.max_arguments:
        raise CommandValidationError(CommandDenialCode.ARGUMENT_COUNT)
    try:
        arguments = authority.validate_model_arguments(tuple(raw_arguments))
    except CommandValidationError:
        raise
    except ValueError:
        raise CommandValidationError(CommandDenialCode.ARGUMENT_SHAPE) from None
    raw_working_directory = args.get("workingDirectory")
    if raw_working_directory is not None and type(raw_working_directory) is not str:
        raise CommandValidationError(CommandDenialCode.WORKING_DIRECTORY)
    try:
        working_directory = authority.validate_working_directory(raw_working_directory)
    except ValueError:
        raise CommandValidationError(CommandDenialCode.WORKING_DIRECTORY) from None
    timeout_seconds = args.get("timeoutSeconds", authority.timeout_seconds)
    if type(timeout_seconds) is not int or isinstance(timeout_seconds, bool):
        raise CommandValidationError(CommandDenialCode.TIMEOUT_CEILING)
    if not 1 <= timeout_seconds <= authority.timeout_seconds:
        raise CommandValidationError(CommandDenialCode.TIMEOUT_CEILING)
    output_mode = args.get("outputMode", "summary")
    if type(output_mode) is not str or output_mode not in {
        "summary",
        "summary_and_artifact",
    }:
        raise CommandValidationError(CommandDenialCode.OUTPUT_MODE)
    return authority, arguments, working_directory, timeout_seconds, output_mode


class RunCommandTool(Tool):
    """Run one bounded structured command selected from an admitted toolchain profile."""

    runs_in_place = True
    spec = ToolSpec(
        display=ToolDisplay(verb="Ran", noun="command"),
        name="run_command",
        description=(
            "Run a bounded application-admitted command selector with structured arguments. "
            "This is not a shell."
        ),
        parallel_safe=False,
        effect=ToolEffect.EXTERNAL,
        workspace_mutation=True,
        input_schema={
            "type": "object",
            "properties": {
                "selector": {"type": "string", "enum": []},
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 64,
                    "default": [],
                },
                "workingDirectory": {"type": "string"},
                "timeoutSeconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 600,
                },
                "outputMode": {
                    "type": "string",
                    "enum": ["summary", "summary_and_artifact"],
                    "default": "summary",
                },
            },
            "required": ["selector"],
            "additionalProperties": False,
        },
    )

    def __init__(
        self,
        *,
        toolchain_profile: CodingToolchainProfile,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        owned_profile = owned_coding_toolchain_profile(toolchain_profile)
        # The profile's own publication ceiling is at most 200,000 bytes, so the
        # default bound only applies when an application sets a smaller one.
        terminal_bound = tool_terminal_payload_bound(
            max_terminal_payload_bytes,
            default=DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES,
        )
        authorities = owned_profile.structured_command_authorities
        if not authorities:
            raise ValueError("toolchain_profile must expose at least one structured command.")
        schema = copy_json_value(type(self).spec.input_schema, "run_command.input_schema")
        schema["properties"]["selector"]["enum"] = [item.selector for item in authorities]
        schema["properties"]["args"]["maxItems"] = max(item.max_arguments for item in authorities)
        schema["properties"]["timeoutSeconds"]["maximum"] = max(
            item.timeout_seconds for item in authorities
        )
        schema["properties"]["workingDirectory"]["enum"] = sorted(
            {directory for item in authorities for directory in item.allowed_working_directories}
        )
        # The union schema alone cannot express each selector's narrower contract.
        # Publish only model-callable inputs; executable paths and fixed environment
        # values remain application-owned and are not part of model arguments.
        catalogue = [
            {
                "selector": item.selector,
                "description": item.description,
                "args": {
                    "minItems": item.min_arguments,
                    "maxItems": item.max_arguments,
                    "allowed_flags": list(item.allowed_flags),
                    "required_flags": list(item.required_flags),
                    "flags_with_values": list(item.flags_with_values),
                    "path_value_flags": list(item.path_value_flags),
                    "allowed_literals": list(item.allowed_literals),
                    "allow_positional_arguments": item.allow_positional_arguments,
                    "positional_arguments_are_paths": item.positional_arguments_are_paths,
                    "positional_path_prefixes": list(item.positional_path_prefixes),
                    "positional_path_suffixes": list(item.positional_path_suffixes),
                    "allow_pytest_node_ids": item.allow_pytest_node_ids,
                    "max_argument_bytes": item.max_argument_bytes,
                    "max_total_argument_bytes": item.max_total_argument_bytes,
                },
                "workingDirectory": {
                    "default": item.default_working_directory,
                    "enum": list(item.allowed_working_directories),
                },
                "timeoutSeconds": {
                    "default": item.timeout_seconds,
                    "maximum": item.timeout_seconds,
                },
            }
            for item in authorities
        ]
        description = (
            type(self).spec.description
            + " Select a catalogue entry and follow its limits. Omit optional fields to use "
            "that selector's defaults. args contains only additional arguments, not the "
            "executable or fixed command arguments. A selector with maxItems=0 uses args=[]. "
            "workingDirectory is relative to the workspace root. Catalogue: "
            + canonical_durable_json_bytes(catalogue, "run_command.catalogue").decode("utf-8")
        )
        super().__init__(
            type(self).spec.model_copy(
                update={
                    "input_schema": schema,
                    "description": description,
                    "max_terminal_payload_bytes": terminal_bound,
                    "execution_requirements": tuple(
                        sorted(
                            (
                                ToolExecutionRequirement(
                                    name=f"executable_{index}",
                                    alternatives=(
                                        ToolExecutableRequirement(executable=executable),
                                    ),
                                )
                                for index, executable in enumerate(
                                    sorted({item.executable for item in authorities})
                                )
                            ),
                            key=lambda requirement: requirement.name,
                        )
                    ),
                }
            )
        )
        self._profile = owned_profile
        self._authorities = {item.selector: item for item in authorities}
        self._command_policies = {
            item.selector: _AdmittedStructuredCommandPolicy(owned_profile, item)
            for item in authorities
        }
        self._executors = {
            selector: ExecCommandTool(policy=policy)
            for selector, policy in self._command_policies.items()
        }
        self._command_policy = _AdmittedStructuredCommandCataloguePolicy(owned_profile)

    @property
    def toolchain_profile(self) -> CodingToolchainProfile:
        return owned_coding_toolchain_profile(self._profile)

    @property
    def _result_publication_ceiling(self) -> int:
        """The profile's publication ceiling, tightened to fit this tool's terminal bound.

        Live results and journaled results both use it, so a result recovered
        after a restart fits the declared bound exactly as the live one did.
        """

        return self._publication_ceiling_within(self.spec.max_terminal_payload_bytes)

    def _publication_ceiling_within(self, bound: int | None) -> int:
        ceiling = self._profile.result_publication_max_bytes
        if bound is None:
            return ceiling
        return min(ceiling, bound - TERMINAL_PAYLOAD_FIT_MARGIN_BYTES)

    @property
    def selectors(self) -> tuple[CodingCommandAuthority, ...]:
        return self._profile.structured_command_authorities

    @property
    def command_policy(self) -> CommandPolicy:
        """Return the exact identity-bearing policy for the complete selector catalogue."""

        return self._command_policy

    @property
    def _publish_arguments(self) -> bool:
        return False

    @property
    def retain_arguments_for_model(self) -> bool:
        """Show the model which command each of its earlier calls ran; the result doesn't say."""

        return True

    def _execution_profile_material(self) -> dict[str, object]:
        return {
            "result_schema": RUN_COMMAND_RESULT_SCHEMA,
            "toolchain_profile_fingerprint": self._profile.fingerprint,
            "selector_fingerprints": [
                authority.fingerprint for authority in self._profile.structured_command_authorities
            ],
            **_neutral_admission_material(self._profile),
        }

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        with tool_argument_validation():
            authority, arguments, working_directory, timeout_seconds, output_mode = (
                self._resolve_arguments(args)
            )
        runner_failure = await ensure_coding_toolchain_runner_admission(
            ctx.runner, profile=self._profile
        )
        if runner_failure is not None:
            return self._error_result(
                authority,
                status="unavailable",
                error=runner_failure,
                content=_admission_refusal_content(self._profile),
            )
        if ctx.workspace is None:
            return self._error_result(
                authority,
                status="unavailable",
                error="workspace_unavailable",
                content="Structured command requires an active admitted workspace.",
            )
        if authority.dependency_sensitive:
            try:
                await prepare_toolchain_dependencies(
                    self._profile,
                    cast("Workspace", ctx.workspace),
                    cast("Runner", ctx.runner),
                )
            except CodingToolchainError as exc:
                return self._error_result(
                    authority,
                    status=(
                        "unavailable"
                        if (status := dependency_failure_status(exc.code))
                        == "toolchain_unavailable"
                        else status
                    ),
                    error=exc.code,
                    content=str(exc),
                    extra={
                        "dependency_path_count": exc.path_count,
                        "dependency_paths_fingerprint": exc.paths_fingerprint,
                    },
                )
        pre_capture_started_at = datetime.now(UTC)
        try:
            before_manifest = await _capture_workspace_command_manifest(ctx.workspace)
        except _WorkspaceManifestError:
            return self._error_result(
                authority,
                status="unavailable",
                error="workspace_observation_unavailable",
                content=(
                    "Structured command requires a complete bounded workspace "
                    "observation before dispatch."
                ),
            )
        pre_capture_timing = _timing_evidence(pre_capture_started_at, datetime.now(UTC))
        runner_failure = await ensure_coding_toolchain_runner_admission(
            ctx.runner, profile=self._profile
        )
        if runner_failure is not None:
            return self._error_result(
                authority,
                status="unavailable",
                error=runner_failure,
                content=(
                    "Structured command admission changed before dispatch; no command was run."
                ),
            )
        command_argv = authority.command_argv(arguments)
        command = ExecCommand.process(*command_argv)
        requested_cwd = None if working_directory == "." else working_directory
        try:
            journal = await _start_command_journal(
                ctx,
                profile=self._profile,
                authority=authority,
                command_argv=command_argv,
                working_directory=working_directory,
                timeout_seconds=timeout_seconds,
                output_mode=output_mode,
                before_manifest=before_manifest,
            )
            if journal is not None:
                _bind_durable_runner_operation(
                    ctx.runner,
                    journal,
                )
                await journal.mark_dispatching()
        except _CommandJournalError:
            return self._error_result(
                authority,
                status="unavailable",
                error="durable_command_journal_unavailable",
                content="Structured command durable dispatch evidence was unavailable.",
            )
        runner_failure = await ensure_coding_toolchain_runner_admission(
            ctx.runner, profile=self._profile
        )
        if runner_failure is not None:
            result = self._error_result(
                authority,
                status="unavailable",
                error=runner_failure,
                content=("Structured command admission changed at dispatch; no command was run."),
                extra={"workspace_mutation_settlement": "complete", "cleanup_uncertain": False},
            )
            return await self._finish_durable_result(journal, result)
        started_at = datetime.now(UTC)
        try:
            raw_result = await self._executors[authority.selector]._execute_resolved_command(
                ctx,
                command=command,
                cwd=requested_cwd,
                canonical_cwd=None,
                env=authority.environment,
                timeout_s=timeout_seconds,
                stdin=None,
                max_output_bytes=authority.max_output_bytes,
                policy_source=self,
                include_runner_evidence=True,
            )
            process_timing = _timing_evidence(started_at, datetime.now(UTC))
            process_timing["pre_capture"] = pre_capture_timing
            if journal is not None:
                try:
                    await journal.checkpoint_runner_terminal(
                        raw_result,
                        timing=process_timing,
                    )
                except _CommandJournalError:
                    result = self._error_result(
                        authority,
                        status="ambiguous",
                        error="durable_runner_terminal_unsettled",
                        content=(
                            "Structured command finished at the runner boundary but its durable "
                            "terminal evidence could not be settled."
                        ),
                        extra={"reconstruction_required": True},
                    )
                    return await self._finish_durable_result(journal, result)
        except RunnerExecutionError as exc:
            process_timing = _timing_evidence(started_at, datetime.now(UTC))
            process_timing["pre_capture"] = pre_capture_timing
            post_capture_started_at = datetime.now(UTC)
            mutation_settlement = runner_workspace_mutation_settlement(result=None, error=exc)
            try:
                failed_after_manifest = await _capture_workspace_command_manifest(ctx.workspace)
            except _WorkspaceManifestError:
                failed_after_manifest = None
            process_timing["post_capture"] = _timing_evidence(
                post_capture_started_at,
                datetime.now(UTC),
            )
            result = self._error_result(
                authority,
                status="failed",
                error="runner_execution_failed",
                content="Structured command failed at the runner execution boundary.",
                extra={
                    "diagnostic": copy_json_value(exc.diagnostic, "diagnostic"),
                    "workspace_mutation_settlement": mutation_settlement,
                    "cleanup_uncertain": mutation_settlement in {"deferred", "uncertain"},
                    "workspace_mutation_evidence": _command_mutation_evidence(
                        authority,
                        before=before_manifest,
                        after=failed_after_manifest,
                    )[0],
                    **process_timing,
                },
                artifacts=exc.artifacts,
            )
            return await self._finish_durable_result(journal, result)
        except TypeError as exc:
            if str(exc) != "Runner returned invalid result type.":
                raise
            result = self._error_result(
                authority,
                status="failed",
                error="malformed_runner_result",
                content="Structured command returned malformed runner evidence.",
            )
            return await self._finish_durable_result(journal, result)
        try:
            post_capture_started_at = datetime.now(UTC)
            try:
                after_manifest = await _capture_workspace_command_manifest(ctx.workspace)
            except _WorkspaceManifestError:
                after_manifest = None
            process_timing["post_capture"] = _timing_evidence(
                post_capture_started_at,
                datetime.now(UTC),
            )
            result = await self._project_result(
                ctx,
                authority=authority,
                arguments=arguments,
                working_directory=working_directory,
                timeout_seconds=timeout_seconds,
                output_mode=output_mode,
                command_argv=command_argv,
                raw_result=raw_result,
                timing=process_timing,
                before_manifest=before_manifest,
                after_manifest=after_manifest,
                durable_evidence=(
                    None if journal is None else _durable_result_evidence(journal.record)
                ),
            )
            return await self._finish_durable_result(journal, result)
        except TypeError as exc:
            if str(exc) != "Runner returned invalid result type.":
                raise
            result = self._error_result(
                authority,
                status="failed",
                error="malformed_runner_result",
                content="Structured command returned malformed runner evidence.",
            )
            return await self._finish_durable_result(journal, result)

    async def _finish_durable_result(
        self,
        journal: _StructuredCommandJournal | None,
        result: ToolResult,
    ) -> ToolResult:
        if journal is None:
            return result
        structured = {} if result.structured is None else dict(result.structured)
        for field, value in _durable_result_evidence(journal.record).items():
            structured.setdefault(field, value)
        result = result.model_copy(update={"structured": structured})
        authority = next(
            (
                item
                for item in self._profile.structured_command_authorities
                if item.selector == journal.record.get("selector")
            ),
            None,
        )
        if (
            authority is not None
            and type(structured.get("stdout")) is str
            and type(structured.get("stderr")) is str
        ):
            # A projected result already fits here: ``_project_result`` sized
            # it with these fields and the recovery headroom, and stored its
            # output artifact if that cut it. This fits the other results.
            result = _bound_command_result_publication(
                result,
                authority=authority,
                stdout=structured["stdout"],
                stderr=structured["stderr"],
                maximum=self._result_publication_ceiling - _RECOVERY_EVIDENCE_HEADROOM_BYTES,
            )
        try:
            await journal.terminal(result)
        except _CommandJournalError:
            structured.update(
                {
                    "status": "ambiguous",
                    "error": "durable_command_journal_unsettled",
                    "reconstruction_required": True,
                }
            )
            unsettled = result.model_copy(
                update={
                    "content": (
                        "Structured command acknowledgement is ambiguous; recover its durable "
                        "operation before considering any replay."
                    ),
                    "structured": structured,
                    "is_error": True,
                }
            )
            if (
                authority is not None
                and type(structured.get("stdout")) is str
                and type(structured.get("stderr")) is str
            ):
                unsettled = _bound_command_result_publication(
                    unsettled,
                    authority=authority,
                    stdout=structured["stdout"],
                    stderr=structured["stderr"],
                    maximum=self._result_publication_ceiling,
                )
            return unsettled
        return result

    async def reconcile_durable_tool_call(
        self,
        *,
        parent_session_id: str,
        parent_run_epoch: int,
        execution_profile_fingerprint: str | None,
        environment_name: str | None,
        environment_allocation_fingerprint: str | None,
        model_step_id: str,
        model_attempt_id: str,
        tool_round_id: str,
        tool_call_id: str,
        idempotency_key: str,
        arguments: dict[str, Any],
        started: bool,
        load_operation: Callable[[str], Awaitable[dict[str, Any] | None]],
        recovery_authority: DurableToolRecoveryAuthority | None = None,
    ) -> DurableToolRecoveryEvidence | None:
        """Reconcile durable command evidence without ever replaying the command."""

        del started
        storage_key = _command_journal_key(parent_session_id, idempotency_key)
        record = await load_operation(storage_key)
        if record is None:
            return None
        result = await _recover_command_journal_result(
            record,
            tool=self,
            parent_session_id=parent_session_id,
            parent_run_epoch=parent_run_epoch,
            execution_profile_fingerprint=execution_profile_fingerprint,
            environment_name=environment_name,
            environment_allocation_fingerprint=environment_allocation_fingerprint,
            model_step_id=model_step_id,
            model_attempt_id=model_attempt_id,
            tool_round_id=tool_round_id,
            tool_call_id=tool_call_id,
            idempotency_key=idempotency_key,
            arguments=arguments,
            recovery_authority=recovery_authority,
        )
        if type(result) is not DurableToolRecoveryEvidence:
            raise AssertionError("Recovery returned inspection-only evidence.")
        return result

    async def inspect_durable_tool_call(
        self, *, identity: DurableToolRecoveryIdentity, load_operation, observe_receipt
    ) -> bool:
        from dataclasses import asdict

        record = await load_operation(
            _command_journal_key(identity.parent_session_id, identity.idempotency_key)
        )
        if record is None:
            return False

        async def prohibit_publication(*args, **kwargs):
            raise AssertionError("Recovery inspection cannot publish.")

        operation = record.get("runner_operation")
        authority = DurableToolRecoveryAuthority(
            agent_name="inspection",
            environment_name=identity.environment_name,
            workspace=None,
            artifact_reader=None,
            compare_and_set_operation=prohibit_publication,
            runner_resource_identity=None
            if type(operation) is not dict
            else operation.get("runner_resource_identity"),
            reconcile_runner_receipt=observe_receipt,
        )
        result = await _recover_command_journal_result(
            record,
            tool=self,
            **asdict(identity),
            recovery_authority=authority,
            inspection_only=True,
        )
        return result is True

    def _resolve_arguments(
        self,
        args: dict,
    ) -> tuple[CodingCommandAuthority, tuple[str, ...], str, int, str]:
        return _resolve_structured_command_request(self._authorities, args)

    async def _project_result(
        self,
        ctx: ToolContext,
        *,
        authority: CodingCommandAuthority,
        arguments: tuple[str, ...],
        working_directory: str,
        timeout_seconds: int,
        output_mode: str,
        command_argv: tuple[str, ...],
        raw_result: ToolResult,
        timing: Mapping[str, object],
        before_manifest: _WorkspaceCommandManifest,
        after_manifest: _WorkspaceCommandManifest | None,
        durable_evidence: Mapping[str, object] | None = None,
    ) -> ToolResult:
        """Project a runner result, fitted to the size it will be published at.

        A journaled result passes the ``durable_evidence`` it is journaled with.
        It is sized with those fields and with room for the fields recovery
        adds, so the output-artifact decision here sees the result's final size
        and nothing later has to cut its output.
        """

        structured = raw_result.structured
        error = None if structured is None else structured.get("error")
        if error in {"command_denied", "command_approval_required"}:
            return self._error_result(
                authority,
                status=("denied" if error == "command_denied" else "approval_required"),
                error=str(error),
                content=raw_result.content,
                extra={
                    **({} if structured is None else dict(structured)),
                    "workspace_mutation_settlement": "complete",
                    "cleanup_uncertain": False,
                },
                artifacts=raw_result.artifacts,
            )
        if error == "runner_unavailable" or structured is None:
            return self._error_result(
                authority,
                status="unavailable",
                error="runner_unavailable",
                content=raw_result.content,
                extra={} if structured is None else dict(structured),
                artifacts=raw_result.artifacts,
            )
        stdout = _required_text(structured, "stdout")
        stderr = _required_text(structured, "stderr")
        stdout_encoding = _command_output_encoding(structured, "stdout")
        stderr_encoding = _command_output_encoding(structured, "stderr")
        stdout_preview, stdout_projection_truncated = _truncate_utf8(
            stdout,
            maximum=authority.max_model_output_bytes,
        )
        stderr_preview, stderr_projection_truncated = _truncate_utf8(
            stderr,
            maximum=authority.max_model_output_bytes,
        )
        stdout_runner_truncated = _required_bool(structured, "stdout_truncated")
        stderr_runner_truncated = _required_bool(structured, "stderr_truncated")
        timed_out = _required_bool(structured, "timed_out")
        cancelled = _required_bool(structured, "cancelled")
        exit_code = _required_int(structured, "exit_code")
        mutation_settlement = _required_text(structured, "workspace_mutation_settlement")
        argv_digest = _argv_digest(command_argv)
        output_record = canonical_durable_json_bytes(
            {
                "schema": RUN_COMMAND_RESULT_SCHEMA,
                "selector": authority.selector,
                "selector_fingerprint": authority.fingerprint,
                "argv_sha256": argv_digest,
                "stdout": stdout,
                "stderr": stderr,
                "stdout_encoding": stdout_encoding,
                "stderr_encoding": stderr_encoding,
                "stdout_runner_truncated": stdout_runner_truncated,
                "stderr_runner_truncated": stderr_runner_truncated,
            },
            "structured_command_output",
        )
        output_sha256 = "sha256:" + sha256(output_record).hexdigest()
        artifacts = _result_artifacts(structured)
        store_output = (
            output_mode == "summary_and_artifact"
            or stdout_projection_truncated
            or stderr_projection_truncated
        )
        artifact_status = "not_requested"
        if store_output:
            artifact_status, output_artifact = await _store_output_artifact(
                ctx,
                authority=authority,
                content=output_record,
                content_sha256=output_sha256,
            )
            if output_artifact is not None:
                artifacts.append(output_artifact)
        process_status = (
            "timed_out"
            if timed_out
            else "cancelled"
            if cancelled
            else "succeeded"
            if exit_code == 0
            else "nonzero"
        )
        mutation_evidence, unexpected_paths = _command_mutation_evidence(
            authority,
            before=before_manifest,
            after=after_manifest,
        )
        mutation_observation_complete = bool(mutation_evidence["complete"])
        mutation_scope_admitted = bool(mutation_evidence["scope_admitted"])
        cleanup_complete = mutation_settlement in {"complete", "runner_quiescent"}
        status = process_status
        collection_complete = not stdout_runner_truncated and not stderr_runner_truncated
        publication_complete = not store_output or artifact_status == "stored"
        if (
            not timed_out
            and not cancelled
            and (
                not collection_complete
                or not publication_complete
                or not mutation_observation_complete
            )
        ):
            status = "partial"
        if mutation_observation_complete and not mutation_scope_admitted:
            status = "failed"
        if status not in {"cancelled", "failed", "timed_out"}:
            if mutation_settlement == "deferred":
                status = "partial"
            elif mutation_settlement == "uncertain":
                status = "ambiguous"
        exit_code_admitted = exit_code in authority.allowed_exit_codes
        projected = {
            "schema": RUN_COMMAND_RESULT_SCHEMA,
            "status": status,
            "process_status": process_status,
            "selector": authority.selector,
            "selector_revision": authority.revision,
            "selector_fingerprint": authority.fingerprint,
            "executable": authority.executable,
            "argv_sha256": argv_digest,
            "argument_count": len(arguments),
            "working_directory_sha256": "sha256:"
            + sha256(working_directory.encode("utf-8")).hexdigest(),
            "effect": authority.effect,
            "parallel_safe": authority.parallel_safe,
            "idempotent": authority.idempotent,
            "environment_identity": _environment_identity(authority),
            "mutation_scope_identity": _mutation_scope_identity(authority),
            "timeout_seconds": timeout_seconds,
            "max_output_bytes": authority.max_output_bytes,
            "max_model_output_bytes": authority.max_model_output_bytes,
            "allowed_exit_codes": list(authority.allowed_exit_codes),
            "exit_code": exit_code,
            "exit_code_admitted": exit_code_admitted,
            "timed_out": timed_out,
            "cancelled": cancelled,
            "stdout": stdout_preview,
            "stderr": stderr_preview,
            "stdout_encoding": _command_output_preview_encoding(
                stdout_encoding, stdout_projection_truncated
            ),
            "stderr_encoding": _command_output_preview_encoding(
                stderr_encoding, stderr_projection_truncated
            ),
            "stdout_truncated": stdout_runner_truncated or stdout_projection_truncated,
            "stderr_truncated": stderr_runner_truncated or stderr_projection_truncated,
            "stdout_runner_truncated": stdout_runner_truncated,
            "stderr_runner_truncated": stderr_runner_truncated,
            "stdout_projection_truncated": stdout_projection_truncated,
            "stderr_projection_truncated": stderr_projection_truncated,
            "stdout_bytes": _optional_nonnegative_int(structured, "stdout_bytes"),
            "stderr_bytes": _optional_nonnegative_int(structured, "stderr_bytes"),
            "output_sha256": output_sha256,
            "output_artifact_status": artifact_status,
            "output_collection_complete": collection_complete,
            "output_publication_complete": publication_complete,
            "workspace_mutation_settlement": mutation_settlement,
            "cleanup_uncertain": mutation_settlement in {"deferred", "uncertain"},
            "workspace_mutation_evidence": mutation_evidence,
            "session_id": ctx.session_id,
            "workspace_id": ctx.workspace_id,
            **dict(timing),
            **_context_receipt_evidence(ctx),
            **_runner_receipt_evidence(ctx.runner),
            **self._profile.evidence(),
            "artifacts": artifacts,
        }
        ended_by = structured.get("ended_by")
        if type(ended_by) is dict:
            projected["ended_by"] = copy_json_value(ended_by, "ended_by")
        publication_ceiling = self._publication_ceiling_within(call_payload_bound(self, ctx))
        if durable_evidence is not None:
            for field, value in durable_evidence.items():
                projected.setdefault(field, value)
            publication_ceiling -= _RECOVERY_EVIDENCE_HEADROOM_BYTES
        if not mutation_observation_complete:
            projected["error"] = "workspace_observation_incomplete"
        elif not mutation_scope_admitted:
            projected["error"] = "unexpected_workspace_mutation"
        elif mutation_settlement == "deferred":
            projected["error"] = "workspace_cleanup_deferred"
        elif mutation_settlement == "uncertain":
            projected["error"] = "workspace_cleanup_uncertain"
        result = ToolResult(
            content=_model_content(
                headline=_command_headline(
                    authority.selector, projected, unexpected_paths=unexpected_paths
                ),
                stdout=stdout_preview,
                stdout_encoding=_command_output_encoding(projected, "stdout"),
                stderr=stderr_preview,
                stderr_encoding=_command_output_encoding(projected, "stderr"),
                truncated=projected["stdout_truncated"] or projected["stderr_truncated"],
            ),
            structured=projected,
            artifacts=list(artifacts),
            is_error=(
                timed_out
                or cancelled
                or not exit_code_admitted
                or not collection_complete
                or not publication_complete
                or not mutation_observation_complete
                or not mutation_scope_admitted
                or not cleanup_complete
            ),
        )
        if _tool_result_publication_bytes(result) > publication_ceiling and not store_output:
            artifact_status, output_artifact = await _store_output_artifact(
                ctx,
                authority=authority,
                content=output_record,
                content_sha256=output_sha256,
            )
            if output_artifact is not None:
                artifacts.append(output_artifact)
            publication_complete = artifact_status == "stored"
            if (
                not timed_out
                and not cancelled
                and not publication_complete
                and status not in {"failed", "ambiguous"}
            ):
                status = "partial"
            projected["status"] = status
            projected["output_artifact_status"] = artifact_status
            projected["output_publication_complete"] = publication_complete
            projected["artifacts"] = artifacts
            if not publication_complete and "error" not in projected:
                projected["error"] = "output_publication_incomplete"
            result = ToolResult(
                content=_model_content(
                    headline=_command_headline(
                        authority.selector, projected, unexpected_paths=unexpected_paths
                    ),
                    stdout=stdout_preview,
                    stdout_encoding=_command_output_encoding(projected, "stdout"),
                    stderr=stderr_preview,
                    stderr_encoding=_command_output_encoding(projected, "stderr"),
                    truncated=(projected["stdout_truncated"] or projected["stderr_truncated"]),
                ),
                structured=projected,
                artifacts=list(artifacts),
                is_error=(result.is_error or not publication_complete),
            )
        return _bound_command_result_publication(
            result,
            authority=authority,
            stdout=stdout,
            stderr=stderr,
            maximum=publication_ceiling,
        )

    def _error_result(
        self,
        authority: CodingCommandAuthority,
        *,
        status: str,
        error: str,
        content: str,
        extra: Mapping[str, object] | None = None,
        artifacts: Sequence[Mapping[str, object]] = (),
    ) -> ToolResult:
        result = ToolResult(
            content=content,
            structured={
                "schema": RUN_COMMAND_RESULT_SCHEMA,
                "status": status,
                "error": error,
                "selector": authority.selector,
                "selector_revision": authority.revision,
                "selector_fingerprint": authority.fingerprint,
                **self._profile.evidence(),
                **({} if extra is None else dict(extra)),
            },
            artifacts=list(artifacts),
            is_error=True,
        )
        if _tool_result_publication_bytes(result) <= self._result_publication_ceiling:
            return result
        return _minimal_publication_ceiling_result(
            authority,
            maximum=self._result_publication_ceiling,
        )


def retains_command_arguments_by_default(tool: Tool) -> bool:
    """Whether a tool has ``RunCommandTool``'s own retention, not one its application chose.

    Applications that never asked for retention have it too, so it must neither change
    their execution profile nor require a store that can keep private arguments.
    """

    return type(tool).retain_arguments_for_model is RunCommandTool.retain_arguments_for_model


def _admission_refusal_content(profile: CodingToolchainProfile) -> str:
    if type(profile) is DockerCodingToolchainProfile:
        return "Structured commands require the exact admitted Docker toolchain."
    return "Structured commands require the exact admitted toolchain."


def _neutral_admission_material(profile: CodingToolchainProfile) -> dict[str, object]:
    """Identity material for a neutral profile's admission; Docker's stays unchanged."""

    if type(profile) is DockerCodingToolchainProfile:
        return {}
    return {"toolchain_admission": "cayu.coding_toolchain_evidence_policy.v1"}


def _relative_working_directory(canonical: str | None, *, workspace_path: str) -> str:
    if canonical == workspace_path:
        return "."
    if canonical is None or not canonical.startswith(workspace_path + "/"):
        raise ValueError("Canonical command cwd escaped the admitted workspace.")
    return canonical.removeprefix(workspace_path + "/")


def _denied(reason: str) -> CommandPolicyResult:
    return CommandPolicyResult(decision=CommandPolicyDecision.DENY, reason=reason)


def _argv_digest(argv: tuple[str, ...]) -> str:
    return (
        "sha256:"
        + sha256(canonical_durable_json_bytes(list(argv), "structured_command_argv")).hexdigest()
    )


def _environment_identity(authority: CodingCommandAuthority) -> str:
    return (
        "sha256:"
        + sha256(
            canonical_durable_json_bytes(
                [item.model_dump(mode="json") for item in authority.fixed_environment],
                "structured_command_environment",
            )
        ).hexdigest()
    )


def _mutation_scope_identity(authority: CodingCommandAuthority) -> str:
    return (
        "sha256:"
        + sha256(
            canonical_durable_json_bytes(
                list(authority.mutation_path_prefixes),
                "structured_command_mutation_scope",
            )
        ).hexdigest()
    )


def _command_manifest_limits(workspace: WorkspaceHandle) -> tuple[int, int, int]:
    """Return the path, per-file and total bounds for one command manifest."""

    declared = getattr(workspace, "manifest_limits", None)
    if type(declared) is not WorkspaceManifestLimits:
        return (
            _COMMAND_MANIFEST_MAX_PATHS,
            _COMMAND_MANIFEST_MAX_FILE_BYTES,
            _COMMAND_MANIFEST_MAX_TOTAL_BYTES,
        )
    max_total_bytes = min(declared.max_total_bytes, _COMMAND_MANIFEST_MAX_TOTAL_BYTES_CEILING)
    return (
        min(declared.max_paths, _COMMAND_MANIFEST_MAX_PATHS_CEILING),
        min(declared.max_file_bytes, max_total_bytes),
        max_total_bytes,
    )


async def _capture_workspace_command_manifest(
    workspace: WorkspaceHandle,
) -> _WorkspaceCommandManifest:
    """Capture one complete content manifest within the workspace's manifest bounds."""

    max_paths, max_file_bytes, max_total_bytes = _command_manifest_limits(workspace)
    try:
        capture = getattr(workspace, "capture_content_manifest", None)
        if callable(capture):
            manifest = await capture(
                max_paths=max_paths,
                max_file_bytes=max_file_bytes,
                max_total_bytes=max_total_bytes,
            )
            if manifest is not None:
                if type(manifest) is not WorkspaceContentManifest:
                    raise _WorkspaceManifestError
                manifest = WorkspaceContentManifest(manifest.entries, manifest.total_bytes)
                if (
                    len(manifest.entries) > max_paths
                    or manifest.total_bytes > max_total_bytes
                    or any(row[2] > max_file_bytes for row in manifest.entries)
                ):
                    raise _WorkspaceManifestError
                return _WorkspaceCommandManifest(manifest.entries, manifest.total_bytes)
        list_git_entries = getattr(workspace, "list_git_entries", None)
        if not callable(list_git_entries):
            raise _WorkspaceManifestError
        listing = await list_git_entries(limit=max_paths + 1)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise _WorkspaceManifestError from None
    if (
        type(listing) is not WorkspaceGitEntryListResult
        or listing.truncated
        or listing.total_count != len(listing.entries)
        or len(listing.entries) > max_paths
    ):
        raise _WorkspaceManifestError

    entries: list[tuple[str, str, int, str]] = []
    total_bytes = 0
    for observed_entry in listing.entries:
        if type(observed_entry) is not WorkspaceGitEntry:
            raise _WorkspaceManifestError
        path = observed_entry.path
        if observed_entry.git_mode == "120000":
            target_sha256 = observed_entry.symlink_target_sha256
            target_bytes = observed_entry.symlink_target_bytes
            if target_sha256 is None or target_bytes is None:
                raise _WorkspaceManifestError
            total_bytes += target_bytes
            if total_bytes > max_total_bytes:
                raise _WorkspaceManifestError
            entries.append((path, target_sha256, target_bytes, "120000"))
            continue
        try:
            result = await workspace.read_bytes(
                path,
                offset=0,
                max_bytes=max_file_bytes + 1,
            )
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise _WorkspaceManifestError from None
        if (
            type(result) is not WorkspaceReadResult
            or result.truncated
            or result.offset != 0
            or result.redaction_truncated
            or result.source_bytes_read != result.total_bytes
            or result.sha256 is None
            or result.total_bytes > max_file_bytes
            or result.git_mode != observed_entry.git_mode
        ):
            raise _WorkspaceManifestError
        total_bytes += result.total_bytes
        if total_bytes > max_total_bytes:
            raise _WorkspaceManifestError
        entries.append((path, result.sha256, result.total_bytes, result.git_mode))
    return _WorkspaceCommandManifest(entries=tuple(entries), total_bytes=total_bytes)


def _durable_result_evidence(record: Mapping[str, Any]) -> dict[str, object]:
    """The journal identities a journaled command result carries."""

    evidence: dict[str, object] = {
        field: record[field]
        for field in (
            "argv_sha256",
            "working_directory_sha256",
            "environment_identity",
            "mutation_scope_identity",
        )
    }
    for field in ("runner_operation", "runner_terminal_identity"):
        if record.get(field) is not None:
            evidence[field] = record[field]
    return evidence


def _copy_command_journal_record(value: object) -> dict[str, Any]:
    copied = copy_json_value(value, "structured_command_journal")
    if type(copied) is not dict:
        raise _CommandJournalError("Structured-command journal must be an object.")
    return copied


def _command_journal_key(parent_session_id: str, idempotency_key: str) -> str:
    material = canonical_durable_json_bytes(
        [parent_session_id, idempotency_key],
        "structured_command_journal_key",
    )
    return "run-command:v1:" + sha256(material).hexdigest()


def _sha256_identity(value: object, *, purpose: str) -> str:
    return "sha256:" + sha256(canonical_durable_json_bytes(value, purpose)).hexdigest()


def _durable_runner_resource_identity(runner: object) -> str | None:
    resolver = getattr(runner, "durable_resource_identity", None)
    if not callable(resolver):
        return None
    try:
        identity = resolver()
    except (RuntimeError, TypeError, ValueError):
        return None
    if (
        type(identity) is not str
        or len(identity) != 71
        or not identity.startswith("sha256:")
        or any(character not in "0123456789abcdef" for character in identity[7:])
    ):
        return None
    return identity


def _command_runner_operation_identity(
    *,
    storage_key: str,
    runner_resource_identity: str | None,
    argv_sha256: str,
    working_directory_sha256: str,
    environment_identity: str,
    timeout_seconds: int,
) -> dict[str, Any] | None:
    if runner_resource_identity is None:
        return None
    request_identity = _sha256_identity(
        {
            "argv_sha256": argv_sha256,
            "working_directory_sha256": working_directory_sha256,
            "environment_identity": environment_identity,
            "timeout_seconds": timeout_seconds,
        },
        purpose="structured_command_runner_request",
    )
    operation_id = _sha256_identity(
        [storage_key, runner_resource_identity, request_identity],
        purpose="structured_command_runner_operation",
    )
    return {
        "schema": _DURABLE_RUNNER_OPERATION_SCHEMA,
        "operation_id": operation_id,
        "runner_resource_identity": runner_resource_identity,
        "request_identity": request_identity,
        "process_identity": _sha256_identity(
            [operation_id, "process"], purpose="structured_command_process_identity"
        ),
        "output_identity": _sha256_identity(
            [operation_id, "output"], purpose="structured_command_output_identity"
        ),
        "artifact_identity": _sha256_identity(
            [operation_id, "artifact"], purpose="structured_command_artifact_identity"
        ),
        "cleanup_identity": _sha256_identity(
            [operation_id, "cleanup"], purpose="structured_command_cleanup_identity"
        ),
    }


def _bind_durable_runner_operation(runner: object, journal: _StructuredCommandJournal) -> None:
    identity = journal.record.get("runner_operation")
    receipt = journal.record.get("runner_receipt")
    if identity is None:
        return
    binder = getattr(runner, "bind_durable_command_operation", None)
    if not callable(binder):
        raise _CommandJournalError(
            "Structured-command runner cannot bind its durable operation identity."
        )
    try:
        if receipt is None:
            binder(copy_json_value(identity, "runner_operation"))
        else:
            binder(
                copy_json_value(identity, "runner_operation"),
                receipt=copy_json_value(receipt, "private_runner_receipt"),
                on_timeout=journal.checkpoint_timeout,
            )
    except (RuntimeError, TypeError, ValueError) as exc:
        raise _CommandJournalError(
            "Structured-command runner rejected its durable operation identity."
        ) from exc


def _optional_command_identity_sha256(value: str | None) -> str | None:
    return None if value is None else "sha256:" + sha256(value.encode("utf-8")).hexdigest()


async def _start_command_journal(
    ctx: ToolContext,
    *,
    profile: CodingToolchainProfile,
    authority: CodingCommandAuthority,
    command_argv: tuple[str, ...],
    working_directory: str,
    timeout_seconds: int,
    output_mode: str,
    before_manifest: _WorkspaceCommandManifest,
    tool_name: str = "run_command",
) -> _StructuredCommandJournal | None:
    runtime_authority = _runtime_tool_invocation_authority(ctx)
    if runtime_authority is None or not runtime_authority.journals:
        return None
    if (
        runtime_authority.tool_name != tool_name
        or ctx.idempotency_key != runtime_authority.idempotency_key
    ):
        raise _CommandJournalError(
            "Structured-command durable authority does not match the invocation."
        )
    storage_key = _command_journal_key(ctx.session_id, runtime_authority.idempotency_key)
    runner_resource_identity = _durable_runner_resource_identity(ctx.runner)
    runner_operation = _command_runner_operation_identity(
        storage_key=storage_key,
        runner_resource_identity=runner_resource_identity,
        argv_sha256=_argv_digest(command_argv),
        working_directory_sha256=(
            "sha256:" + sha256(working_directory.encode("utf-8")).hexdigest()
        ),
        environment_identity=_environment_identity(authority),
        timeout_seconds=timeout_seconds,
    )
    receipt = None
    prepare_receipt = getattr(ctx.runner, "prepare_command_receipt", None)
    if runner_operation is not None and callable(prepare_receipt):
        try:
            receipt = prepare_receipt(
                runner_operation,
                command=ExecCommand.process(*command_argv),
                cwd=None if working_directory == "." else working_directory,
                env=authority.environment,
                timeout_s=timeout_seconds,
                output_limit_bytes=authority.max_output_bytes,
            )
        except (TypeError, ValueError, RuntimeError) as exc:
            raise _CommandJournalError("Runner durable preparation failed.") from exc
    record: dict[str, Any] = {
        "record_type": _COMMAND_JOURNAL_RECORD_TYPE,
        "schema_version": _COMMAND_JOURNAL_SCHEMA_VERSION,
        "tool_name": tool_name,
        "state": "prepared",
        "parent_session_id": ctx.session_id,
        "parent_run_epoch": runtime_authority.parent_run_epoch,
        "environment_name": ctx.environment_name,
        "environment_allocation_fingerprint": (
            runtime_authority.environment_allocation_fingerprint
        ),
        "model_step_id": runtime_authority.model_step_id,
        "model_attempt_id": runtime_authority.model_attempt_id,
        "tool_round_id": runtime_authority.tool_round_id,
        "tool_call_id": runtime_authority.tool_call_id,
        "idempotency_key": runtime_authority.idempotency_key,
        "execution_profile_fingerprint": runtime_authority.execution_profile_fingerprint,
        "effective_arguments_sha256": runtime_authority.effective_arguments_sha256,
        "workspace_id_sha256": _optional_command_identity_sha256(ctx.workspace_id),
        "toolchain_profile_fingerprint": profile.fingerprint,
        "selector": authority.selector,
        "selector_fingerprint": authority.fingerprint,
        "argv_sha256": _argv_digest(command_argv),
        "working_directory_sha256": (
            "sha256:" + sha256(working_directory.encode("utf-8")).hexdigest()
        ),
        "environment_identity": _environment_identity(authority),
        "mutation_scope_identity": _mutation_scope_identity(authority),
        "effect": authority.effect,
        "idempotent": authority.idempotent,
        "timeout_seconds": timeout_seconds,
        "output_mode": output_mode,
        "before_manifest_fingerprint": before_manifest.fingerprint,
        "before_manifest_path_count": len(before_manifest.entries),
        "before_manifest_total_bytes": before_manifest.total_bytes,
        "before_manifest_entries": [list(entry) for entry in before_manifest.entries],
        "runner_operation": runner_operation,
        "runner_receipt": receipt,
        "runner_terminal_result": None,
        "runner_terminal_timing": None,
        "runner_terminal_identity": None,
        "terminal_result": None,
    }
    existing = await runtime_authority.load_durable_operation(storage_key)
    if existing is not None:
        raise _CommandJournalError(
            "A durable record already exists for this structured-command invocation."
        )
    try:
        persisted = await runtime_authority.compare_and_set_durable_operation(
            storage_key,
            None,
            record,
            {},
        )
    except Exception as exc:
        persisted = await runtime_authority.load_durable_operation(storage_key)
        if persisted != record:
            raise _CommandJournalError(
                "Structured-command dispatch intent publication failed."
            ) from exc
    if persisted != record:
        raise _CommandJournalError(
            "Structured-command dispatch intent returned conflicting evidence."
        )
    return _StructuredCommandJournal(runtime_authority, storage_key, record)


async def _recover_command_journal_result(
    raw_record: object,
    *,
    tool: RunCommandTool,
    parent_session_id: str,
    parent_run_epoch: int,
    execution_profile_fingerprint: str | None,
    environment_name: str | None,
    environment_allocation_fingerprint: str | None,
    model_step_id: str,
    model_attempt_id: str,
    tool_round_id: str,
    tool_call_id: str,
    idempotency_key: str,
    arguments: dict[str, Any],
    recovery_authority: DurableToolRecoveryAuthority | None,
    inspection_only: bool = False,
) -> DurableToolRecoveryEvidence | bool:
    try:
        record = _copy_command_journal_record(raw_record)
    except (TypeError, ValueError, _CommandJournalError):
        return _command_recovery_refusal("durable_command_journal_invalid")
    expected_identity = {
        "record_type": _COMMAND_JOURNAL_RECORD_TYPE,
        "schema_version": _COMMAND_JOURNAL_SCHEMA_VERSION,
        "parent_session_id": parent_session_id,
        "parent_run_epoch": parent_run_epoch,
        "environment_name": environment_name,
        "model_step_id": model_step_id,
        "model_attempt_id": model_attempt_id,
        "tool_round_id": tool_round_id,
        "tool_call_id": tool_call_id,
        "idempotency_key": idempotency_key,
    }
    if any(record.get(field) != expected for field, expected in expected_identity.items()):
        return _command_recovery_refusal("durable_command_journal_identity_mismatch")
    recorded_tool_name = record.get("tool_name")
    if (recorded_tool_name is not None and recorded_tool_name != tool.spec.name) or (
        tool.spec.name == "run_check" and recorded_tool_name != "run_check"
    ):
        return _command_recovery_refusal("durable_command_journal_identity_mismatch")
    if (
        execution_profile_fingerprint is None
        or record.get("execution_profile_fingerprint") != execution_profile_fingerprint
        or record.get("environment_allocation_fingerprint") != environment_allocation_fingerprint
    ):
        return _command_recovery_refusal("execution_profile_drift")
    try:
        argument_digest = sha256(
            canonical_durable_json_bytes(arguments, "run_command_recovery.arguments")
        ).hexdigest()
        authority, resolved_arguments, working_directory, timeout_seconds, output_mode = (
            tool._resolve_arguments(arguments)
        )
        command_argv = authority.command_argv(resolved_arguments)
    except (TypeError, ValueError, UnicodeError):
        return _command_recovery_refusal("durable_command_journal_argument_mismatch")
    expected_request = {
        "effective_arguments_sha256": argument_digest,
        "toolchain_profile_fingerprint": tool._profile.fingerprint,
        "selector": authority.selector,
        "selector_fingerprint": authority.fingerprint,
        "argv_sha256": _argv_digest(command_argv),
        "working_directory_sha256": (
            "sha256:" + sha256(working_directory.encode("utf-8")).hexdigest()
        ),
        "environment_identity": _environment_identity(authority),
        "mutation_scope_identity": _mutation_scope_identity(authority),
        "effect": authority.effect,
        "idempotent": authority.idempotent,
        "timeout_seconds": timeout_seconds,
        "output_mode": output_mode,
    }
    if any(record.get(field) != expected for field, expected in expected_request.items()):
        return _command_recovery_refusal("durable_command_journal_argument_mismatch")
    state = record.get("state")
    if state == "terminal":
        terminal = _recover_terminal_command_result(
            record,
            authority=authority,
            profile=tool._profile,
            maximum=tool._result_publication_ceiling,
        )
        return terminal.disposition == "confirmed" if inspection_only else terminal
    if state == "prepared":
        result = tool._error_result(
            authority,
            status="reconstruction_required",
            error="command_not_dispatched",
            content=(
                "Recovered durable structured-command intent before dispatch; the command "
                "was not replayed."
            ),
            extra={
                "recovered": True,
                "replayed": False,
                "dispatch": "not_started",
                "reconstruction_required": True,
            },
        )
        return DurableToolRecoveryEvidence("not_started", result)
    if state != "dispatching" or record.get("terminal_result") is not None:
        return _command_recovery_refusal("durable_command_journal_invalid")

    runner_operation = record.get("runner_operation")
    runner_terminal_result = record.get("runner_terminal_result")
    runner_terminal_timing = record.get("runner_terminal_timing")
    runner_observation_state = "unknown"
    if (
        runner_terminal_result is None
        and type(runner_operation) is dict
        and recovery_authority is not None
        and recovery_authority.runner_resource_identity
        == runner_operation.get("runner_resource_identity")
        and (
            recovery_authority.reconcile_runner_operation is not None
            or recovery_authority.reconcile_runner_receipt is not None
        )
    ):
        try:
            if record.get("runner_receipt") is not None:
                observer = recovery_authority.reconcile_runner_receipt
                observation = (
                    None
                    if observer is None
                    else await observer(
                        copy_json_value(runner_operation, "runner_operation"),
                        copy_json_value(record["runner_receipt"], "private_runner_receipt"),
                    )
                )
            else:
                observation = (
                    None
                    if recovery_authority.reconcile_runner_operation is None
                    else await recovery_authority.reconcile_runner_operation(
                        copy_json_value(runner_operation, "runner_operation")
                    )
                )
        except Exception:
            observation = None
        if type(observation) is dict and observation.get("identity") == runner_operation:
            runner_observation_state = str(observation.get("state"))
            if observation.get("state") == "terminal":
                try:
                    observed_result = ExecResult.model_validate(observation.get("result"))
                except Exception:
                    return _command_recovery_refusal("durable_runner_terminal_result_invalid")
                runner_terminal_result = _raw_command_tool_result(observed_result).model_dump(
                    mode="json"
                )
                runner_terminal_timing = {
                    "started_at": None,
                    "finished_at": datetime.now(UTC).isoformat(),
                    "duration_ms": None,
                }
    if runner_terminal_result is not None:
        if inspection_only:
            try:
                raw = ToolResult.model_validate(runner_terminal_result)
                expected_terminal = record.get("runner_terminal_identity")
                if expected_terminal is not None and expected_terminal != _sha256_identity(
                    raw.model_dump(mode="json"), purpose="structured_command_runner_terminal"
                ):
                    return False
                return (
                    raw.structured is not None
                    and (
                        raw.structured.get("workspace_mutation_settlement")
                        in {"complete", "runner_quiescent"}
                        # The recovery owner verifies the stop or removes the sandbox.
                        or _is_unsettled_receipt_timeout(record, raw)
                    )
                    and _recover_before_command_manifest(record) is not None
                )
            except (TypeError, ValueError):
                return False
        return await _recover_runner_terminal_command_result(
            record,
            raw_result=runner_terminal_result,
            timing=runner_terminal_timing,
            tool=tool,
            authority=authority,
            arguments=resolved_arguments,
            working_directory=working_directory,
            timeout_seconds=timeout_seconds,
            output_mode=output_mode,
            command_argv=command_argv,
            parent_session_id=parent_session_id,
            environment_name=environment_name,
            tool_call_id=tool_call_id,
            idempotency_key=idempotency_key,
            execution_profile_fingerprint=execution_profile_fingerprint,
            recovery_authority=recovery_authority,
        )

    if inspection_only:
        return False
    after_manifest: _WorkspaceCommandManifest | None = None
    workspace_identity_matches = False
    if recovery_authority is not None and recovery_authority.workspace is not None:
        workspace = recovery_authority.workspace
        workspace_identity_matches = (
            recovery_authority.environment_name == environment_name
            and _optional_command_identity_sha256(getattr(workspace, "id", None))
            == record.get("workspace_id_sha256")
        )
        if workspace_identity_matches:
            try:
                after_manifest = await _capture_workspace_command_manifest(workspace)
            except _WorkspaceManifestError:
                after_manifest = None
    before_fingerprint = record.get("before_manifest_fingerprint")
    after_fingerprint = None if after_manifest is None else after_manifest.fingerprint
    workspace_changed = (
        None if after_fingerprint is None else after_fingerprint != before_fingerprint
    )
    mutation_evidence = {
        "complete": after_manifest is not None,
        "scope_admitted": False,
        "effect": authority.effect,
        "scope_identity": _mutation_scope_identity(authority),
        "before_manifest_fingerprint": before_fingerprint,
        "after_manifest_fingerprint": after_fingerprint,
        "changed_path_count": None,
        "changed_paths_identity": None,
        "unexpected_path_count": None,
        "unexpected_paths_identity": None,
        "workspace_changed": workspace_changed,
    }
    result = tool._error_result(
        authority,
        status="ambiguous",
        error="command_acknowledgement_lost",
        content=(
            "Structured command dispatch was durable but its terminal acknowledgement was lost. "
            "The command was not replayed; inspect fresh workspace evidence before continuing."
        ),
        extra={
            "recovered": True,
            "replayed": False,
            "dispatch": "started",
            "process_status": (
                "running" if runner_observation_state in {"bound", "dispatching"} else "unknown"
            ),
            "runner_operation": runner_operation,
            "runner_observation_state": runner_observation_state,
            "output_collection_complete": False,
            "output_publication_complete": False,
            "workspace_identity_matches": workspace_identity_matches,
            "workspace_mutation_settlement": "uncertain",
            "cleanup_uncertain": True,
            "workspace_mutation_evidence": mutation_evidence,
            "reconstruction_required": True,
        },
    )
    return DurableToolRecoveryEvidence("unresolved", result)


def _raw_command_tool_result(result: ExecResult) -> ToolResult:
    settlement = runner_workspace_mutation_settlement(result=result, error=None)
    stdout, stdout_encoding = _portable_command_output(result.stdout)
    stderr, stderr_encoding = _portable_command_output(result.stderr)
    structured = {
        "stdout": stdout,
        "stderr": stderr,
        "stdout_encoding": stdout_encoding,
        "stderr_encoding": stderr_encoding,
        "stdout_truncated": result.stdout_truncated,
        "stderr_truncated": result.stderr_truncated,
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "cancelled": result.cancelled,
        "artifacts": copy_json_value(result.artifacts, "artifacts"),
        "stdout_bytes": result.stdout_bytes,
        "stderr_bytes": result.stderr_bytes,
        "workspace_mutation_settlement": settlement,
    }
    if result.ended_by is not None:
        structured["ended_by"] = result.ended_by.model_dump(mode="json")
    return ToolResult(
        structured=structured,
        artifacts=result.artifacts,
        is_error=result.timed_out or result.cancelled,
    )


def _recover_before_command_manifest(
    record: Mapping[str, object],
) -> _WorkspaceCommandManifest | None:
    raw_entries = record.get("before_manifest_entries")
    if type(raw_entries) is not list or len(raw_entries) > _COMMAND_MANIFEST_MAX_PATHS_CEILING:
        return None
    entries: list[tuple[str, str, int, str]] = []
    total_bytes = 0
    for raw_entry in raw_entries:
        if type(raw_entry) is not list or len(raw_entry) != 4:
            return None
        path, content_sha256, byte_count, git_mode = raw_entry
        if (
            type(path) is not str
            or type(content_sha256) is not str
            or len(content_sha256) != 64
            or any(character not in "0123456789abcdef" for character in content_sha256)
            or type(byte_count) is not int
            or byte_count < 0
        ):
            return None
        if git_mode == "120000":
            normalized_git_mode = "120000"
        elif git_mode == "100644":
            normalized_git_mode = "100644"
        elif git_mode == "100755":
            normalized_git_mode = "100755"
        else:
            return None
        try:
            if normalized_git_mode == "120000":
                WorkspaceGitEntry(
                    path=path,
                    git_mode="120000",
                    symlink_target_sha256=content_sha256,
                    symlink_target_bytes=byte_count,
                )
            else:
                WorkspaceGitEntry(path=path, git_mode=normalized_git_mode)
        except (TypeError, ValueError):
            return None
        total_bytes += byte_count
        if total_bytes > _COMMAND_MANIFEST_MAX_TOTAL_BYTES_CEILING:
            return None
        entries.append((path, content_sha256, byte_count, normalized_git_mode))
    manifest = _WorkspaceCommandManifest(entries=tuple(entries), total_bytes=total_bytes)
    if (
        manifest.fingerprint != record.get("before_manifest_fingerprint")
        or len(entries) != record.get("before_manifest_path_count")
        or total_bytes != record.get("before_manifest_total_bytes")
    ):
        return None
    return manifest


def _runner_terminal_identity(result: ToolResult) -> str:
    return _sha256_identity(
        result.model_dump(mode="json"), purpose="structured_command_runner_terminal"
    )


def _is_unsettled_receipt_timeout(record: Mapping[str, object], result: ToolResult) -> bool:
    """Whether the command timed out and nothing shows that its processes are gone."""

    return (
        record.get("runner_receipt") is not None
        and result.structured is not None
        and result.structured.get("timed_out") is True
        and result.structured.get("workspace_mutation_settlement") == "uncertain"
    )


async def _settle_recovered_timeout(
    record: dict[str, Any],
    result: ToolResult,
    *,
    timing: Mapping[str, object],
    storage_key: str,
    recovery_authority: DurableToolRecoveryAuthority,
) -> tuple[dict[str, Any], ToolResult]:
    """Verify the stop of a timed-out command for its dead worker, or remove its sandbox.

    The only receipt is inside that sandbox, so the known result is journaled
    before a removal: a second crash then still finds it. That record says the
    stop is unverified, so the next recovery settles it again.
    """

    async def keep_result() -> None:
        nonlocal record
        if record.get("runner_terminal_result") is not None:
            return
        desired = _with_runner_terminal(record, result, timing)
        persisted = await recovery_authority.compare_and_set_operation(
            storage_key, record, desired, {}
        )
        if persisted != desired:
            raise _CommandJournalError("Recovered command result was not journaled.")
        record = desired

    if recovery_authority.sandbox_disposed:
        cleanup = [
            {
                "type": "cayu.runner_cleanup.v1",
                "adapter": "environment",
                "action": "kill_sandbox",
                "status": "completed",
                "evidence": "allocation_disposed",
            }
        ]
    elif recovery_authority.settle_timed_out_command is not None:
        cleanup = await recovery_authority.settle_timed_out_command(
            copy_json_value(record["runner_operation"], "runner_operation"),
            copy_json_value(record["runner_receipt"], "private_runner_receipt"),
            keep_result,
        )
    else:
        return record, result  # Stays unsettled, and is reported so.
    artifacts: list[dict[str, Any]] = [
        *(dict(item) for item in result.artifacts if item.get("type") != "cayu.runner_cleanup.v1"),
        *cleanup,
    ]
    structured = {
        **(result.structured or {}),
        "artifacts": copy_json_value(artifacts, "artifacts"),
        "workspace_mutation_settlement": runner_workspace_mutation_settlement(
            result=ExecResult(exit_code=-1, timed_out=True, artifacts=artifacts), error=None
        ),
    }
    return record, result.model_copy(update={"structured": structured, "artifacts": artifacts})


async def _recover_runner_terminal_command_result(
    record: dict[str, Any],
    *,
    raw_result: object,
    timing: object,
    tool: RunCommandTool,
    authority: CodingCommandAuthority,
    arguments: tuple[str, ...],
    working_directory: str,
    timeout_seconds: int,
    output_mode: str,
    command_argv: tuple[str, ...],
    parent_session_id: str,
    environment_name: str | None,
    tool_call_id: str,
    idempotency_key: str,
    execution_profile_fingerprint: str,
    recovery_authority: DurableToolRecoveryAuthority | None,
) -> DurableToolRecoveryEvidence:
    if recovery_authority is None or (
        recovery_authority.workspace is None and not recovery_authority.sandbox_disposed
    ):
        return _command_recovery_refusal("durable_runner_recovery_authority_unavailable")
    try:
        runner_result = ToolResult.model_validate(raw_result)
    except Exception:
        return _command_recovery_refusal("durable_runner_terminal_result_invalid")
    terminal_identity = _runner_terminal_identity(runner_result)
    recorded_terminal_identity = record.get("runner_terminal_identity")
    if recorded_terminal_identity is not None and recorded_terminal_identity != terminal_identity:
        return _command_recovery_refusal("durable_runner_terminal_result_invalid")
    before_manifest = _recover_before_command_manifest(record)
    if before_manifest is None:
        return _command_recovery_refusal("durable_command_before_manifest_invalid")
    workspace = recovery_authority.workspace
    if recovery_authority.environment_name != environment_name or (
        workspace is not None
        and _optional_command_identity_sha256(getattr(workspace, "id", None))
        != record.get("workspace_id_sha256")
    ):
        return _command_recovery_refusal("durable_command_workspace_identity_mismatch")
    if _is_unsettled_receipt_timeout(record, runner_result):
        try:
            record, runner_result = await _settle_recovered_timeout(
                record,
                runner_result,
                timing=cast("Mapping[str, object]", timing) if type(timing) is dict else {},
                storage_key=_command_journal_key(parent_session_id, idempotency_key),
                recovery_authority=recovery_authority,
            )
        except Exception:
            return _command_recovery_refusal("durable_command_recovery_settlement_failed")
        terminal_identity = _runner_terminal_identity(runner_result)
    post_capture_started_at = datetime.now(UTC)
    after_manifest = None
    if workspace is not None:
        with suppress(_WorkspaceManifestError):
            after_manifest = await _capture_workspace_command_manifest(workspace)
    recovered_timing: dict[str, Any] = (
        copy_json_value(timing, "runner_terminal_timing") if type(timing) is dict else {}
    )
    if not {
        "started_at",
        "finished_at",
        "duration_ms",
    }.issubset(recovered_timing):
        observed_at = datetime.now(UTC).isoformat()
        recovered_timing = {
            "started_at": observed_at,
            "finished_at": observed_at,
            "duration_ms": 0,
        }
    recovered_timing["post_capture"] = _timing_evidence(
        post_capture_started_at,
        datetime.now(UTC),
    )
    context = ToolContext(
        session_id=parent_session_id,
        agent_name=recovery_authority.agent_name,
        environment_name=environment_name,
        workspace_id=getattr(workspace, "id", None),
        idempotency_key=idempotency_key,
        workspace=workspace,
        metadata={
            "tool_call_id": tool_call_id,
            "idempotency_key": idempotency_key,
            "execution_profile_fingerprint": execution_profile_fingerprint,
        },
    )
    recovery_evidence = {
        "runner_operation": record.get("runner_operation"),
        "runner_terminal_identity": terminal_identity,
        "recovered": True,
        "replayed": False,
        "dispatch": "runner_terminal_evidence",
        "runner_observation_state": "terminal",
        "reconstruction_required": False,
    }
    try:
        # Sized with the recovery fields, so its output-artifact decision sees
        # the size the result is published and journaled at.
        result = await tool._project_result(
            context,
            authority=authority,
            arguments=arguments,
            working_directory=working_directory,
            timeout_seconds=timeout_seconds,
            output_mode=output_mode,
            command_argv=command_argv,
            raw_result=runner_result,
            timing=recovered_timing,
            before_manifest=before_manifest,
            after_manifest=after_manifest,
            durable_evidence=recovery_evidence,
        )
    except (TypeError, ValueError):
        return _command_recovery_refusal("durable_runner_terminal_result_invalid")
    structured = {} if result.structured is None else dict(result.structured)
    structured.update(recovery_evidence)
    result = result.model_copy(update={"structured": structured})
    raw_structured = runner_result.structured
    if raw_structured is None:
        return _command_recovery_refusal("durable_runner_terminal_result_invalid")
    result = _bound_command_result_publication(
        result,
        authority=authority,
        stdout=_required_text(raw_structured, "stdout"),
        stderr=_required_text(raw_structured, "stderr"),
        maximum=tool._result_publication_ceiling,
    )
    if _is_unsettled_receipt_timeout(record, runner_result):
        # A terminal record is final. Leave this one open, so that the next
        # recovery can still verify the stop or remove the sandbox.
        return _command_terminal_recovery_evidence(result)
    desired = _copy_command_journal_record(record)
    desired.update(
        {
            "state": "terminal",
            "runner_terminal_result": runner_result.model_dump(mode="json"),
            "runner_terminal_timing": recovered_timing,
            "runner_terminal_identity": terminal_identity,
            "terminal_result": result.model_dump(mode="json"),
        }
    )
    try:
        persisted = await recovery_authority.compare_and_set_operation(
            _command_journal_key(parent_session_id, idempotency_key),
            record,
            desired,
            {},
        )
    except Exception:
        return _command_recovery_refusal("durable_command_recovery_settlement_failed")
    if persisted != desired:
        return _command_recovery_refusal("durable_command_recovery_settlement_failed")
    return _command_terminal_recovery_evidence(result)


def _recover_terminal_command_result(
    record: dict[str, Any],
    *,
    authority: CodingCommandAuthority,
    profile: CodingToolchainProfile,
    maximum: int,
) -> DurableToolRecoveryEvidence:
    raw_result = record.get("terminal_result")
    try:
        result = ToolResult.model_validate(raw_result)
    except Exception:
        return _command_recovery_refusal("durable_command_terminal_result_invalid")
    structured = None if result.structured is None else dict(result.structured)
    if structured is None or any(
        structured.get(field) != expected
        for field, expected in {
            "selector": authority.selector,
            "selector_fingerprint": authority.fingerprint,
            "toolchain_profile_fingerprint": profile.fingerprint,
            "argv_sha256": record.get("argv_sha256"),
        }.items()
    ):
        return _command_recovery_refusal("durable_command_terminal_result_invalid")
    structured.update(
        {
            "recovered": True,
            "replayed": False,
            "dispatch": "terminal_evidence",
        }
    )
    recovered = result.model_copy(update={"structured": structured})
    # The journaled result was fitted with room for these recovery fields, so
    # it fits unchanged unless the bound has since been lowered. Then its
    # output is omitted, never cut: see ``_bound_command_result_publication``.
    if type(structured.get("stdout")) is str and type(structured.get("stderr")) is str:
        recovered = _bound_command_result_publication(
            recovered,
            authority=authority,
            stdout=structured["stdout"],
            stderr=structured["stderr"],
            maximum=maximum,
            cut_output=False,
        )
    elif _tool_result_publication_bytes(recovered) > maximum:
        recovered = _minimal_publication_ceiling_result(authority, maximum=maximum)
    return _command_terminal_recovery_evidence(recovered)


def _command_terminal_recovery_evidence(result: ToolResult) -> DurableToolRecoveryEvidence:
    """A terminal journal row does not itself prove command cleanup settled.

    Both reconstruction paths use the command owner's positive settlement
    evidence. Output-only partial results remain usable; uncertain cleanup,
    absent evidence, and unknown future classifications do not gain authority.
    """
    structured = result.structured
    confirmed = (
        structured is not None
        and type(structured.get("status")) is str
        and structured["status"]
        in {
            "passed",
            "succeeded",
            "nonzero",
            "timed_out",
            "cancelled",
            "failed",
            "partial",
            "execution_failed",
            "malformed_execution",
            "denied",
            "approval_required",
            "policy_denied",
            "runner_unavailable",
            "toolchain_unavailable",
            "stale_toolchain",
            "unavailable",
        }
        and type(structured.get("workspace_mutation_settlement")) is str
        and structured["workspace_mutation_settlement"] in {"complete", "runner_quiescent"}
        and structured.get("cleanup_uncertain") is False
    )
    return DurableToolRecoveryEvidence("confirmed" if confirmed else "unresolved", result)


def _command_recovery_refusal(error: str) -> DurableToolRecoveryEvidence:
    result = ToolResult(
        content=(
            "Structured command recovery could not authenticate complete durable evidence; "
            "the command was not replayed."
        ),
        structured={
            "schema": RUN_COMMAND_RESULT_SCHEMA,
            "status": "reconstruction_required",
            "error": error,
            "recovered": True,
            "replayed": False,
            "reconstruction_required": True,
        },
        is_error=True,
    )
    return DurableToolRecoveryEvidence("unresolved", result)


def _command_mutation_evidence(
    authority: CodingCommandAuthority,
    *,
    before: _WorkspaceCommandManifest,
    after: _WorkspaceCommandManifest | None,
) -> tuple[dict[str, object], tuple[str, ...]]:
    """Return durable mutation evidence and the unexpected paths it identifies.

    The evidence keeps only counts and identities; the paths are for the
    model-facing explanation and are never stored with it.
    """
    scope_identity = _mutation_scope_identity(authority)
    if after is None:
        return {
            "complete": False,
            "scope_admitted": False,
            "effect": authority.effect,
            "scope_identity": scope_identity,
            "before_manifest_fingerprint": before.fingerprint,
            "after_manifest_fingerprint": None,
            "changed_path_count": None,
            "changed_paths_identity": None,
            "unexpected_path_count": None,
            "unexpected_paths_identity": None,
        }, ()

    before_paths = before.paths
    after_paths = after.paths
    changed_paths = tuple(
        sorted(
            path
            for path in set(before_paths) | set(after_paths)
            if before_paths.get(path) != after_paths.get(path)
        )
    )
    unexpected_paths = tuple(
        path
        for path in changed_paths
        if authority.effect == "read_only"
        or not _path_is_within_mutation_scope(path, authority.mutation_path_prefixes)
    )
    evidence: dict[str, object] = {
        "complete": True,
        "scope_admitted": not unexpected_paths,
        "effect": authority.effect,
        "scope_identity": scope_identity,
        "before_manifest_fingerprint": before.fingerprint,
        "after_manifest_fingerprint": after.fingerprint,
        "changed_path_count": len(changed_paths),
        "changed_paths_identity": _path_set_identity(
            changed_paths,
            purpose="structured_command_changed_paths",
        ),
        "unexpected_path_count": len(unexpected_paths),
        "unexpected_paths_identity": _path_set_identity(
            unexpected_paths,
            purpose="structured_command_unexpected_paths",
        ),
    }
    return evidence, unexpected_paths


def _path_is_within_mutation_scope(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(path == prefix or path.startswith(prefix + "/") for prefix in prefixes)


def _path_set_identity(paths: tuple[str, ...], *, purpose: str) -> str:
    return "sha256:" + sha256(canonical_durable_json_bytes(list(paths), purpose)).hexdigest()


def _context_receipt_evidence(ctx: ToolContext) -> dict[str, object]:
    evidence: dict[str, object] = {}
    for source, target in (
        ("tool_call_id", "tool_call_id"),
        ("approval_id", "approval_id"),
        ("idempotency_key", "idempotency_key"),
        ("execution_profile_fingerprint", "execution_profile_fingerprint"),
    ):
        value = ctx.metadata.get(source)
        if type(value) is str:
            evidence[target] = value
    return evidence


def _timing_evidence(
    started_at: datetime,
    finished_at: datetime,
) -> dict[str, object]:
    return {
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_ms": max(0, (finished_at - started_at) // timedelta(milliseconds=1)),
    }


def _runner_receipt_evidence(runner: object) -> dict[str, object]:
    if not isinstance(runner, _ReceiptAdmissionRunner):
        return {}
    try:
        candidate = runner.execution_admission_candidate()
    except (RuntimeError, TypeError, ValueError):
        return {}
    if candidate is None or type(candidate) is not ExecutionAdmissionCandidate:
        return {}
    evidence = candidate.evidence
    material: dict[str, object] = {
        "docker_environment_fingerprint": evidence.environment_fingerprint,
        "docker_image_fingerprint": evidence.image_fingerprint,
    }
    if evidence.tool_requirements is not None:
        material["docker_tool_requirements_identity"] = (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(
                    evidence.tool_requirements.model_dump(mode="json"),
                    "docker_tool_requirements",
                )
            ).hexdigest()
        )
    return material


def _required_text(structured: Mapping[str, object], field_name: str) -> str:
    value = structured.get(field_name)
    if type(value) is not str:
        raise TypeError("Runner returned invalid result type.")
    return value


def _required_bool(structured: Mapping[str, object], field_name: str) -> bool:
    value = structured.get(field_name)
    if type(value) is not bool:
        raise TypeError("Runner returned invalid result type.")
    return value


def _required_int(structured: Mapping[str, object], field_name: str) -> int:
    value = structured.get(field_name)
    if type(value) is not int:
        raise TypeError("Runner returned invalid result type.")
    return value


def _optional_nonnegative_int(
    structured: Mapping[str, object],
    field_name: str,
) -> int | None:
    value = structured.get(field_name)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise TypeError("Runner returned invalid result type.")
    return value


def _result_artifacts(structured: Mapping[str, object]) -> list[dict]:
    value = structured.get("artifacts", [])
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise TypeError("Runner returned invalid result type.")
    return copy_json_value(list(value), "artifacts")


def _truncate_utf8(value: str, *, maximum: int) -> tuple[str, bool]:
    encoded = value.encode("utf-8")
    if len(encoded) <= maximum:
        return value, False
    marker = _OUTPUT_TRUNCATION_MARKER.encode("utf-8")
    if maximum < len(marker):
        return "", bool(encoded)
    prefix = encoded[: maximum - len(marker)]
    return prefix.decode("utf-8", errors="ignore").rstrip() + _OUTPUT_TRUNCATION_MARKER, True


def _tool_result_publication_bytes(result: ToolResult) -> int:
    """Measure the exact compact JSON representation admitted for publication."""

    return len(result.model_dump_json().encode("utf-8"))


def _bound_command_result_publication(
    result: ToolResult,
    *,
    authority: CodingCommandAuthority,
    stdout: str,
    stderr: str,
    maximum: int,
    cut_output: bool = True,
) -> ToolResult:
    """Fit the complete duplicated ToolResult beneath the profile publication ceiling.

    With ``cut_output=False`` the output previews are never shortened: a result
    that does not fit as it is omits both previews instead. Recovery uses it,
    because it projects journaled text with no invocation registry to redact
    with first, and a new cut could leave part of a secret registered since the
    command ran that the runtime's later redaction no longer matches.
    """

    if _tool_result_publication_bytes(result) <= maximum:
        return result
    if result.structured is None:
        return _minimal_publication_ceiling_result(authority, maximum=maximum)

    original = dict(result.structured)
    # Keep a headline this module wrote, which can name paths the structured
    # evidence holds only by identity; rebuild it from the evidence otherwise.
    rebuilt_headline = _command_headline(authority.selector, original)
    headline = rebuilt_headline
    if result.content.startswith(f"Command selector {authority.selector!r} "):
        headline = result.content.split("\n\n", 1)[0]

    def candidate(preview_maximum: int) -> ToolResult:
        stdout_preview, stdout_publication_truncated = _truncate_utf8(
            stdout,
            maximum=preview_maximum,
        )
        stderr_preview, stderr_publication_truncated = _truncate_utf8(
            stderr,
            maximum=preview_maximum,
        )
        # Terminal recovery can re-bound a preview that was already shortened.
        # Preserve that evidence even when this pass does not cut more bytes.
        stdout_publication_truncated |= bool(original.get("stdout_projection_truncated"))
        stderr_publication_truncated |= bool(original.get("stderr_projection_truncated"))
        projected = dict(original)
        projected.update(
            {
                "stdout": stdout_preview,
                "stderr": stderr_preview,
                "stdout_encoding": _command_output_preview_encoding(
                    _command_output_encoding(original, "stdout"), stdout_publication_truncated
                ),
                "stderr_encoding": _command_output_preview_encoding(
                    _command_output_encoding(original, "stderr"), stderr_publication_truncated
                ),
                "stdout_truncated": bool(projected.get("stdout_runner_truncated"))
                or stdout_publication_truncated,
                "stderr_truncated": bool(projected.get("stderr_runner_truncated"))
                or stderr_publication_truncated,
                "stdout_projection_truncated": stdout_publication_truncated,
                "stderr_projection_truncated": stderr_publication_truncated,
                "result_publication_ceiling_applied": True,
            }
        )
        content = _model_content(
            headline=headline,
            stdout=stdout_preview,
            stdout_encoding=_command_output_encoding(projected, "stdout"),
            stderr=stderr_preview,
            stderr_encoding=_command_output_encoding(projected, "stderr"),
            truncated=(projected["stdout_truncated"] or projected["stderr_truncated"]),
        )
        if not cut_output:
            projected["recovered_output_omitted"] = True
            content += "\n\nThe recovered output is larger than this tool returns and was omitted."
        return ToolResult(
            content=content,
            structured=projected,
            artifacts=list(result.artifacts),
            is_error=result.is_error,
        )

    lower = 0
    upper = authority.max_model_output_bytes
    # A zero-byte preview omits each stream rather than cutting it.
    bounded = candidate(0)
    if _tool_result_publication_bytes(bounded) > maximum and headline != rebuilt_headline:
        headline = rebuilt_headline
        bounded = candidate(0)
    if _tool_result_publication_bytes(bounded) > maximum:
        return _minimal_publication_ceiling_result(authority, maximum=maximum)
    if not cut_output:
        return bounded
    while lower < upper:
        midpoint = (lower + upper + 1) // 2
        attempted = candidate(midpoint)
        if _tool_result_publication_bytes(attempted) <= maximum:
            lower = midpoint
            bounded = attempted
        else:
            upper = midpoint - 1
    return bounded


def _minimal_publication_ceiling_result(
    authority: CodingCommandAuthority,
    *,
    maximum: int,
) -> ToolResult:
    """Fail closed when receipt metadata alone cannot fit the admitted ceiling."""

    result = ToolResult(
        structured={
            "schema": RUN_COMMAND_RESULT_SCHEMA,
            "status": "partial",
            "error": "result_publication_ceiling_exceeded",
            "selector": authority.selector,
            "result_publication_max_bytes": maximum,
        },
        is_error=True,
    )
    if _tool_result_publication_bytes(result) <= maximum:
        return result
    result = ToolResult(
        structured={"error": "result_publication_ceiling_exceeded"},
        is_error=True,
    )
    if _tool_result_publication_bytes(result) <= maximum:
        return result
    return ToolResult(is_error=True)


async def _store_output_artifact(
    ctx: ToolContext,
    *,
    authority: CodingCommandAuthority,
    content: bytes,
    content_sha256: str,
) -> tuple[str, dict[str, object] | None]:
    artifact_store = ctx.artifact_store
    if artifact_store is None:
        return "unavailable", None
    artifact_id = None
    if ctx.idempotency_key is not None:
        identity = sha256(
            b"cayu-structured-command-output-v1\0"
            + ctx.session_id.encode("utf-8")
            + b"\0"
            + ctx.idempotency_key.encode("utf-8")
            + b"\0"
            + authority.selector.encode("utf-8")
        ).hexdigest()[:32]
        artifact_id = f"art_{identity}"
    try:
        artifact = await artifact_store.put_bytes(
            content,
            artifact_id=artifact_id,
            filename=f"command-{authority.selector}-output.json",
            content_type="application/json",
            scope=ArtifactScope.SESSION,
            session_id=ctx.session_id,
            agent_name=ctx.agent_name,
            environment_name=ctx.environment_name,
            metadata={
                "operation": "run_command",
                "selector": authority.selector,
                "selector_fingerprint": authority.fingerprint,
                "content_sha256": content_sha256,
                "result_schema": RUN_COMMAND_RESULT_SCHEMA,
            },
        )
    except Exception:
        return "failed", None
    if type(artifact) is not ArtifactMetadata:
        return "failed", None
    return "stored", artifact.model_dump(mode="json")


def _command_headline(
    selector: str,
    structured: Mapping[str, object],
    *,
    unexpected_paths: Sequence[str] = (),
) -> str:
    """Say in one line what happened, including why a command did not succeed."""

    status = structured.get("status")
    if status == "nonzero":
        headline = (
            f"Command selector {selector!r} settled with exit code {structured.get('exit_code')}."
        )
        try:
            ended_by = CommandEndedBy.model_validate(structured.get("ended_by"))
        except ValidationError:
            return headline
        return f"{headline} {ended_by.sentence}"
    headline = f"Command selector {selector!r} {status}."
    explanation = _command_error_explanation(structured, unexpected_paths)
    return headline if explanation is None else f"{headline} {explanation}"


def _command_error_explanation(
    structured: Mapping[str, object],
    unexpected_paths: Sequence[str],
) -> str | None:
    error = structured.get("error")
    if error != "unexpected_workspace_mutation":
        return _COMMAND_ERROR_EXPLANATIONS.get(error) if type(error) is str else None
    evidence: Any = structured.get("workspace_mutation_evidence")
    count = evidence.get("unexpected_path_count") if isinstance(evidence, dict) else None
    if type(count) is not int or count < 1:
        count = None
    noun = "workspace path" if count == 1 else "workspace paths"
    changed = (
        f"the command changed {noun}" if count is None else f"the command changed {count} {noun}"
    )
    if structured.get("effect") == "read_only":
        explanation = f"this selector is read-only and {changed}"
    else:
        explanation = f"{changed} outside this selector's mutation scope"
    named = [
        path
        for path in unexpected_paths
        if len(path) <= _MODEL_CONTENT_MAX_PATH_CHARS and path.isprintable()
    ][:_MODEL_CONTENT_MAX_NAMED_PATHS]
    if named:
        explanation += ": " + ", ".join(named)
        remaining = (len(unexpected_paths) if count is None else count) - len(named)
        if remaining > 0:
            explanation += f" and {remaining} more"
    exit_code = structured.get("exit_code")
    if structured.get("process_status") in {"succeeded", "nonzero"} and type(exit_code) is int:
        connector = "but" if structured.get("exit_code_admitted") is True else "and"
        return f"The process exited with code {exit_code}, {connector} {explanation}."
    return explanation[0].upper() + explanation[1:] + "."


def _model_content(
    *,
    headline: str,
    stdout: str,
    stderr: str,
    stdout_encoding: str,
    stderr_encoding: str,
    truncated: bool,
) -> str:
    sections = [headline]
    if stdout.strip():
        sections.append(f"{_command_output_label('stdout', stdout_encoding)}:\n{stdout.strip()}")
    if stderr.strip():
        sections.append(f"{_command_output_label('stderr', stderr_encoding)}:\n{stderr.strip()}")
    if truncated:
        sections.append("Command output was truncated; inspect retained artifact evidence.")
    return "\n\n".join(sections)


__all__ = [
    "RUN_COMMAND_RESULT_SCHEMA",
    "STRUCTURED_COMMAND_TOOL_POLICY_SCHEMA",
    "RunCommandTool",
    "StructuredCommandToolPolicy",
]
