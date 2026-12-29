from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from itertools import islice
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, TypeVar, cast

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_json_value,
    require_durable_clean_nonblank,
    require_durable_text,
)
from cayu.artifacts.base import ArtifactMetadata, ArtifactScope
from cayu.environments._dependency_install import (
    confirm_toolchain_dependencies,
    dependency_failure_status,
    prepare_toolchain_dependencies,
)
from cayu.environments.coding_toolchains import (
    CodingToolchainError,
    CodingToolchainProfile,
    ensure_coding_toolchain_runner_admission,
    owned_coding_toolchain_profile,
)
from cayu.environments.docker_toolchains import (
    DockerCodingToolchainProfile,
)
from cayu.runners.base import (
    ExecCommand,
    Runner,
    RunnerExecutionError,
    runner_workspace_mutation_settlement,
)
from cayu.runtime.execution_identity import (
    ExecutionProfileBehaviorIdentity,
    copy_execution_profile_behavior_identity,
)
from cayu.tools._errors import structured_invalid_arguments, tool_argument_validation
from cayu.tools._terminal_bounds import (
    DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
    MAX_TOOL_TERMINAL_PAYLOAD_BYTES,
    bounded_terminal_result,
    call_payload_bound,
    json_payload_bytes,
    spec_with_terminal_payload_bound,
    tool_result_fits,
)
from cayu.tools.base import (
    DurableToolRecovery,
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
)
from cayu.tools.commands import (
    DEFAULT_OUTPUT_LIMIT_BYTES,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_OUTPUT_LIMIT_BYTES,
    MAX_TIMEOUT_SECONDS,
    CommandPolicy,
    CommandPolicyDecision,
    CommandPolicyResult,
    CommandRequest,
    ExecCommandTool,
    _command_output_encoding,
    _command_output_label,
    _command_output_preview_encoding,
)
from cayu.tools.display import ToolDisplay
from cayu.tools.structured_commands import (
    _RECOVERY_EVIDENCE_HEADROOM_BYTES,
    RunCommandTool,
    _argv_digest,
    _bind_durable_runner_operation,
    _capture_workspace_command_manifest,
    _CommandJournalError,
    _start_command_journal,
    _timing_evidence,
    _WorkspaceManifestError,
)
from cayu.workspaces.revisions import (
    WorkspaceRevisionObservation,
    WorkspaceRevisionObservationLimits,
    WorkspaceRevisionObservationStatus,
    observe_deterministic_workspace,
)

if TYPE_CHECKING:
    from cayu.workspaces.base import Workspace

NAMED_CHECK_DECLARATION_BEHAVIOR_VERSION = "1"
# Names the fields of a result and of its stored output record, not where a preview is
# cut. It is part of the agent's execution profile and of the stored record, so a new
# value stops sessions of earlier releases from resuming and their records from matching.
RUN_CHECK_RESULT_PROJECTION_VERSION = "5"
DEFAULT_CHECK_MODEL_OUTPUT_BYTES = 16_000
# Room for the timing fields a completed result gains after projection, and for
# the command identities a journaled toolchain result gains.
_RUN_CHECK_COMPLETION_BYTES = 1024
_RUN_CHECK_JOURNAL_FIELD_BYTES = 4096
# RunCheckTool accepts max_model_output_bytes up to its own
# max_terminal_payload_bytes; this is the largest any bound can be.
MAX_CHECK_MODEL_OUTPUT_BYTES = MAX_TOOL_TERMINAL_PAYLOAD_BYTES
MAX_NAMED_CHECKS = 128
MAX_NAMED_CHECK_NAME_BYTES = 128
MAX_NAMED_CHECK_DESCRIPTION_BYTES = 4 * 1024
MAX_NAMED_CHECK_ARGV_ENTRIES = 64
MAX_NAMED_CHECK_ARGV_ENTRY_BYTES = 4 * 1024
MAX_NAMED_CHECK_ARGV_BYTES = 32 * 1024
MAX_NAMED_CHECK_EXECUTABLE_REQUIREMENTS = 32

_OUTPUT_TRUNCATION_MARKER = "\n[check output preview truncated]"
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True, init=False)
class NamedCheck:
    """Immutable application-owned declaration for one bounded process check."""

    name: str
    description: str
    timeout_s: int
    max_output_bytes: int
    execution_profile_identity: ExecutionProfileBehaviorIdentity
    required_executables: tuple[str, ...]
    _argv: tuple[str, ...]

    def __init__(
        self,
        *,
        name: str,
        description: str,
        command: ExecCommand,
        timeout_s: int = DEFAULT_TIMEOUT_SECONDS,
        max_output_bytes: int = DEFAULT_OUTPUT_LIMIT_BYTES,
        execution_profile_identity: ExecutionProfileBehaviorIdentity,
        required_executables: Iterable[str] = (),
    ) -> None:
        owned_name = require_durable_clean_nonblank(name, "name")
        if len(owned_name.encode("utf-8")) > MAX_NAMED_CHECK_NAME_BYTES:
            raise ValueError(f"name must not exceed {MAX_NAMED_CHECK_NAME_BYTES} bytes.")
        owned_description = require_durable_clean_nonblank(description, "description")
        if len(owned_description.encode("utf-8")) > MAX_NAMED_CHECK_DESCRIPTION_BYTES:
            raise ValueError(
                f"description must not exceed {MAX_NAMED_CHECK_DESCRIPTION_BYTES} bytes."
            )
        if type(command) is not ExecCommand:
            raise TypeError("command must be an exact ExecCommand instance.")
        if command.kind != "process" or command.argv is None or command.shell is not None:
            raise ValueError("Named checks require an exact process-form command.")
        argv = tuple(command.argv)
        _validate_argv(argv)
        owned_timeout = _bounded_positive_int(
            timeout_s,
            field_name="timeout_s",
            maximum=MAX_TIMEOUT_SECONDS,
        )
        owned_output_limit = _bounded_positive_int(
            max_output_bytes,
            field_name="max_output_bytes",
            maximum=MAX_OUTPUT_LIMIT_BYTES,
        )
        owned_identity = copy_execution_profile_behavior_identity(execution_profile_identity)
        if owned_identity is None:
            raise TypeError(
                "execution_profile_identity must be an ExecutionProfileBehaviorIdentity."
            )
        executables = _validated_executable_requirements(required_executables)
        executables.add(argv[0])
        if len(executables) > MAX_NAMED_CHECK_EXECUTABLE_REQUIREMENTS:
            raise ValueError(
                "required_executables must contain at most "
                f"{MAX_NAMED_CHECK_EXECUTABLE_REQUIREMENTS} entries."
            )
        object.__setattr__(self, "name", owned_name)
        object.__setattr__(self, "description", owned_description)
        object.__setattr__(self, "timeout_s", owned_timeout)
        object.__setattr__(self, "max_output_bytes", owned_output_limit)
        object.__setattr__(self, "execution_profile_identity", owned_identity)
        object.__setattr__(self, "required_executables", tuple(sorted(executables)))
        object.__setattr__(self, "_argv", argv)

    @property
    def command(self) -> ExecCommand:
        """Return a detached command so callers cannot mutate the declaration."""

        return ExecCommand.process(*self._argv)

    @property
    def profile_fingerprint(self) -> str:
        """Return the stable secret-free fingerprint for this declaration."""

        return (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(self._profile_material(), "named_check")
            ).hexdigest()
        )

    def _profile_material(self) -> dict[str, object]:
        command_sha256 = sha256(
            canonical_durable_json_bytes(list(self._argv), "named_check.command")
        ).hexdigest()
        return {
            "declaration_behavior_version": NAMED_CHECK_DECLARATION_BEHAVIOR_VERSION,
            "name": self.name,
            "description": self.description,
            "command_kind": "process",
            "command_sha256": f"sha256:{command_sha256}",
            "timeout_s": self.timeout_s,
            "max_output_bytes": self.max_output_bytes,
            "required_executables": list(self.required_executables),
            "execution_profile_identity": self.execution_profile_identity.model_dump(mode="json"),
        }


class _RunCheckRecoveryCommandTool(RunCommandTool):
    """Structured-command recovery adapter for the named-check argument shape."""

    def _resolve_arguments(self, args: dict):
        if type(args) is dict and set(args) == {"check"}:
            check = args["check"]
            if type(check) is str:
                args = {"selector": check}
        return super()._resolve_arguments(args)

    def __init__(self, *, toolchain_profile: CodingToolchainProfile, owner: RunCheckTool) -> None:
        self._profile = owned_coding_toolchain_profile(toolchain_profile)
        self._authorities = {item.selector: item for item in self._profile.named_check_authorities}
        # Journaled and recovered results fit the owning run_check's bound.
        self.spec = self.spec.model_copy(
            update={
                "name": "run_check",
                "max_terminal_payload_bytes": owner.spec.max_terminal_payload_bytes,
            }
        )
        self._owner = owner
        Tool.__init__(self, self.spec)

    async def _project_result(self, ctx, **kwargs):
        owner = self._owner
        workspace = ctx.workspace
        workspace_id = None if workspace is None else getattr(workspace, "id", None)
        workspace_observation = None
        if workspace is not None and type(workspace_id) is str and workspace_id == ctx.workspace_id:
            workspace_observation = await observe_deterministic_workspace(
                cast("Workspace", workspace),
                observer="cayu-run-check-recovery",
                limits=owner._workspace_observation_limits,
            )
        check = owner._checks_by_name[kwargs["authority"].selector]
        result = await owner._project_result(
            ctx,
            check=check,
            raw_result=kwargs["raw_result"],
            workspace_observation=workspace_observation,
        )
        # Fitted like a live result, so recovery never cuts it afterwards.
        result = await owner._fit_projected_result(
            ctx,
            check=check,
            raw_result=kwargs["raw_result"],
            workspace_observation=workspace_observation,
            projected=result,
        )
        authority = kwargs["authority"]
        result = owner._attach_toolchain_evidence(owner._checks_by_name[authority.selector], result)
        return result.model_copy(
            update={
                "structured": {
                    **(result.structured or {}),
                    "selector": authority.selector,
                    "selector_fingerprint": authority.fingerprint,
                    "toolchain_profile_fingerprint": self._profile.fingerprint,
                    "argv_sha256": _argv_digest(kwargs["command_argv"]),
                    "duration_ms": kwargs["timing"].get("duration_ms"),
                }
            }
        )


class RunCheckTool(Tool, DurableToolRecovery):
    """Run one application-owned check selected by its finite public name."""

    runs_in_place = True
    spec = ToolSpec(
        display=ToolDisplay(verb="Ran", noun="check"),
        name="run_check",
        description="Run one application-defined bounded check by name.",
        parallel_safe=False,
        effect=ToolEffect.EXTERNAL,
        workspace_mutation=True,
        input_schema={
            "type": "object",
            "properties": {"check": {"type": "string", "enum": []}},
            "required": ["check"],
            "additionalProperties": False,
        },
    )

    def __init__(
        self,
        *,
        checks: Iterable[NamedCheck],
        command_policy: CommandPolicy,
        max_model_output_bytes: int = DEFAULT_CHECK_MODEL_OUTPUT_BYTES,
        toolchain_profile: CodingToolchainProfile | None = None,
        workspace_observation_limits: WorkspaceRevisionObservationLimits | None = None,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        if isinstance(checks, str | bytes):
            raise TypeError("checks must be an iterable of NamedCheck declarations.")
        owned_checks = _bounded_iterable_snapshot(
            checks,
            field_name="checks",
            maximum=MAX_NAMED_CHECKS,
        )
        if not owned_checks:
            raise ValueError("checks must contain at least one NamedCheck declaration.")
        if any(type(check) is not NamedCheck for check in owned_checks):
            raise TypeError("checks entries must be exact NamedCheck declarations.")
        names = [check.name for check in owned_checks]
        if len(names) != len(set(names)):
            raise ValueError("checks must not contain duplicate names.")
        if not isinstance(command_policy, CommandPolicy):
            raise TypeError("command_policy must implement CommandPolicy.")
        bounded_spec = spec_with_terminal_payload_bound(
            type(self).spec,
            max_terminal_payload_bytes,
            default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
        )
        # The model previews follow the result bound they are fitted into.
        terminal_bound = bounded_spec.max_terminal_payload_bytes
        assert terminal_bound is not None
        owned_model_limit = _bounded_positive_int(
            max_model_output_bytes,
            field_name="max_model_output_bytes",
            maximum=terminal_bound,
        )
        if owned_model_limit < len(_OUTPUT_TRUNCATION_MARKER.encode("utf-8")):
            raise ValueError("max_model_output_bytes is too small for the truncation marker.")
        ordered_checks = tuple(sorted(owned_checks, key=lambda item: item.name))
        owned_toolchain = (
            None if toolchain_profile is None else owned_coding_toolchain_profile(toolchain_profile)
        )
        if owned_toolchain is not None:
            for check in ordered_checks:
                authority = owned_toolchain.command_authority(
                    check.name,
                    exposure="named_check",
                )
                if authority is None:
                    raise ValueError("Every named check must have a matching toolchain authority.")
                if (
                    authority.command_argv() != tuple(check.command.argv or ())
                    or authority.timeout_seconds != check.timeout_s
                    or authority.max_output_bytes != check.max_output_bytes
                ):
                    raise ValueError(
                        "Named check command and bounds must match its toolchain authority."
                    )
        schema = copy_json_value(type(self).spec.input_schema, "run_check.input_schema")
        schema["properties"]["check"]["enum"] = [check.name for check in ordered_checks]
        executables = sorted(
            {executable for check in ordered_checks for executable in check.required_executables}
        )
        requirements = tuple(
            sorted(
                (
                    ToolExecutionRequirement(
                        name=f"executable_{index}",
                        alternatives=(ToolExecutableRequirement(executable=executable),),
                    )
                    for index, executable in enumerate(executables)
                ),
                key=lambda requirement: requirement.name,
            )
        )
        super().__init__(
            bounded_spec.model_copy(
                update={"input_schema": schema, "execution_requirements": requirements}
            )
        )
        self._checks = ordered_checks
        self._checks_by_name = {check.name: check for check in ordered_checks}
        self._command_policy = command_policy
        self._executor = ExecCommandTool(policy=command_policy)
        self._max_model_output_bytes = owned_model_limit
        self._toolchain_profile = owned_toolchain
        self._recovery_tool = (
            None
            if owned_toolchain is None
            else _RunCheckRecoveryCommandTool(toolchain_profile=owned_toolchain, owner=self)
        )
        if (
            workspace_observation_limits is not None
            and type(workspace_observation_limits) is not WorkspaceRevisionObservationLimits
        ):
            raise TypeError(
                "workspace_observation_limits must be WorkspaceRevisionObservationLimits or None."
            )
        self._workspace_observation_limits = (
            workspace_observation_limits or WorkspaceRevisionObservationLimits()
        )

    async def inspect_durable_tool_call(
        self, *, identity: DurableToolRecoveryIdentity, load_operation, observe_receipt
    ) -> bool:
        if self._recovery_tool is None:
            return False
        return await self._recovery_tool.inspect_durable_tool_call(
            identity=identity, load_operation=load_operation, observe_receipt=observe_receipt
        )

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
        if self._recovery_tool is None:
            return None
        return await self._recovery_tool.reconcile_durable_tool_call(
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
            started=started,
            load_operation=load_operation,
            recovery_authority=recovery_authority,
        )

    @property
    def checks(self) -> tuple[NamedCheck, ...]:
        """Return immutable named declarations in canonical name order."""

        return self._checks

    @property
    def command_policy(self) -> CommandPolicy:
        """Return the mandatory defense-in-depth command policy."""

        return self._command_policy

    @property
    def toolchain_profile(self) -> CodingToolchainProfile | None:
        if self._toolchain_profile is None:
            return None
        return owned_coding_toolchain_profile(self._toolchain_profile)

    def _execution_profile_material(self) -> dict[str, object]:
        """Return complete built-in behavior inputs; policy is profiled separately."""

        material: dict[str, object] = {
            "result_projection_version": RUN_CHECK_RESULT_PROJECTION_VERSION,
            "max_model_output_bytes": self._max_model_output_bytes,
            "workspace_observation_limits": self._workspace_observation_limits.model_dump(
                mode="json"
            ),
            "checks": [check._profile_material() for check in self._checks],
        }
        if self._toolchain_profile is not None:
            material["toolchain_profile_fingerprint"] = self._toolchain_profile.fingerprint
            if type(self._toolchain_profile) is not DockerCodingToolchainProfile:
                material["toolchain_admission"] = "cayu.coding_toolchain_evidence_policy.v1"
        return material

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        with tool_argument_validation():
            if type(args) is not dict:
                raise ValueError("Tool arguments must be an object.")
            if set(args) != {"check"}:
                raise ValueError("Tool arguments must contain only the required `check` field.")
            check_name = args.get("check")
            if type(check_name) is not str:
                raise ValueError("Tool argument `check` must be a string.")
            check = self._checks_by_name.get(check_name)
            if check is None:
                raise ValueError("Tool argument `check` must name a declared check.")
        started_ns = perf_counter_ns()
        dependency_sensitive = False
        installed_dependencies: str | None = None

        if self._toolchain_profile is not None:
            runner_failure = await ensure_coding_toolchain_runner_admission(
                ctx.runner, profile=self._toolchain_profile
            )
            if runner_failure is not None:
                return self._complete_result(
                    check,
                    ToolResult(
                        content=(
                            f"Check {check.name!r} requires the exact admitted "
                            f"{_toolchain_label(self._toolchain_profile)}."
                        ),
                        structured={
                            **_base_error_evidence(check, status="toolchain_unavailable"),
                            "error": runner_failure,
                        },
                        is_error=True,
                    ),
                    started_ns=started_ns,
                )
            if ctx.workspace is None:
                return self._complete_result(
                    check,
                    ToolResult(
                        content=f"Check {check.name!r} requires an active admitted workspace.",
                        structured={
                            **_base_error_evidence(check, status="toolchain_unavailable"),
                            "error": "workspace_unavailable",
                        },
                        is_error=True,
                    ),
                    started_ns=started_ns,
                )
            authority = self._toolchain_profile.command_authority(
                check.name,
                exposure="named_check",
            )
            if authority is None:  # pragma: no cover - constructor invariant
                raise AssertionError("Named check toolchain authority was lost.")
            dependency_sensitive = authority.dependency_sensitive
            if dependency_sensitive:
                try:
                    installed_dependencies = await prepare_toolchain_dependencies(
                        self._toolchain_profile,
                        cast("Workspace", ctx.workspace),
                        cast("Runner", ctx.runner),
                    )
                except CodingToolchainError as exc:
                    return self._complete_result(
                        check,
                        _toolchain_dependency_failure_result(check, exc),
                        started_ns=started_ns,
                    )

            runner_failure = await ensure_coding_toolchain_runner_admission(
                ctx.runner, profile=self._toolchain_profile
            )
            if runner_failure is not None:
                return self._complete_result(
                    check,
                    ToolResult(
                        content=(
                            f"Check {check.name!r} admission changed before dispatch; "
                            "no check was run."
                        ),
                        structured={
                            **_base_error_evidence(check, status="toolchain_unavailable"),
                            "error": runner_failure,
                        },
                        is_error=True,
                    ),
                    started_ns=started_ns,
                )

        journal = None
        command_argv = tuple(check.command.argv or ())
        if self._toolchain_profile is not None:
            if authority.command_argv() != command_argv:
                raise AssertionError("Named check authority does not match its declaration.")
            workspace_for_journal = ctx.workspace
            if workspace_for_journal is None:  # pragma: no cover - guarded above
                raise AssertionError("Named check workspace disappeared before journaling.")
            try:
                before_manifest = await _capture_workspace_command_manifest(workspace_for_journal)
                journal = await _start_command_journal(
                    ctx,
                    profile=self._toolchain_profile,
                    authority=authority,
                    command_argv=command_argv,
                    working_directory=authority.default_working_directory,
                    timeout_seconds=check.timeout_s,
                    output_mode="summary",
                    before_manifest=before_manifest,
                    tool_name="run_check",
                )
                if journal is not None:
                    _bind_durable_runner_operation(
                        ctx.runner,
                        journal,
                    )
                    await journal.mark_dispatching()
            except _CommandJournalError:
                return self._complete_result(
                    check,
                    ToolResult(
                        content="Named check durable dispatch evidence was unavailable.",
                        structured={
                            **_base_error_evidence(check, status="toolchain_unavailable"),
                            "error": "durable_command_journal_unavailable",
                        },
                        is_error=True,
                    ),
                    started_ns=started_ns,
                )
            except _WorkspaceManifestError:
                return self._complete_result(
                    check,
                    ToolResult(
                        content="Named check requires a complete workspace observation before dispatch.",
                        structured={
                            **_base_error_evidence(check, status="toolchain_unavailable"),
                            "error": "workspace_observation_unavailable",
                        },
                        is_error=True,
                    ),
                    started_ns=started_ns,
                )

            runner_failure = await ensure_coding_toolchain_runner_admission(
                ctx.runner, profile=self._toolchain_profile
            )
            if runner_failure is not None:
                result = self._complete_result(
                    check,
                    ToolResult(
                        content=(
                            f"Check {check.name!r} admission changed at dispatch; no check was run."
                        ),
                        structured={
                            **_base_error_evidence(check, status="toolchain_unavailable"),
                            "error": runner_failure,
                            "workspace_mutation_settlement": "complete",
                            "cleanup_uncertain": False,
                        },
                        is_error=True,
                    ),
                    started_ns=started_ns,
                )
                return await self._finish_durable_result(journal, result)

        try:
            process_started_at = datetime.now(UTC)
            raw_result = await self._executor._execute_resolved_command(
                ctx,
                command=check.command,
                cwd=None,
                canonical_cwd=None,
                env=None,
                timeout_s=check.timeout_s,
                stdin=None,
                max_output_bytes=check.max_output_bytes,
                policy_source=self,
                include_runner_evidence=True,
            )
        except RunnerExecutionError as exc:
            result = self._complete_result(
                check,
                _execution_failure_result(check, exc),
                started_ns=started_ns,
            )
            return await self._finish_durable_result(journal, result)
        except TypeError as exc:
            if str(exc) != "Runner returned invalid result type.":
                raise
            result = self._complete_result(
                check,
                _malformed_execution_result(check),
                started_ns=started_ns,
            )
            return await self._finish_durable_result(journal, result)
        if journal is not None:
            try:
                await journal.checkpoint_runner_terminal(
                    raw_result,
                    timing=_timing_evidence(process_started_at, datetime.now(UTC)),
                )
            except _CommandJournalError:
                result = self._complete_result(
                    check,
                    ToolResult(
                        content="Named check runner terminal evidence was not durably settled.",
                        structured={
                            **_base_error_evidence(check, status="ambiguous"),
                            "error": "durable_runner_terminal_unsettled",
                            "reconstruction_required": True,
                        },
                        is_error=True,
                    ),
                    started_ns=started_ns,
                )
                return await self._finish_durable_result(journal, result)
        workspace_observation: WorkspaceRevisionObservation | None = None
        workspace = ctx.workspace
        workspace_id = None if workspace is None else getattr(workspace, "id", None)
        if workspace is not None and type(workspace_id) is str and workspace_id == ctx.workspace_id:
            workspace_observation = await observe_deterministic_workspace(
                cast("Workspace", workspace),
                observer="cayu-run-check",
                limits=self._workspace_observation_limits,
            )
        try:
            projected = await self._project_result(
                ctx,
                check=check,
                raw_result=raw_result,
                workspace_observation=workspace_observation,
            )
            # Fitted before journaling, so a recovered result fits as the live one does.
            projected = await self._fit_projected_result(
                ctx,
                check=check,
                raw_result=raw_result,
                workspace_observation=workspace_observation,
                projected=projected,
            )
            if (
                dependency_sensitive
                and self._toolchain_profile is not None
                and workspace is not None
                and projected.structured is not None
                and projected.structured.get("workspace_mutation_settlement")
                in {"complete", "runner_quiescent"}
            ):
                try:
                    await confirm_toolchain_dependencies(
                        self._toolchain_profile,
                        cast("Workspace", workspace),
                        cast("Runner", ctx.runner),
                        prepared=installed_dependencies,
                        observation=workspace_observation,
                    )
                except CodingToolchainError as exc:
                    projected = _toolchain_dependency_failure_result(
                        check,
                        exc,
                        result=projected,
                    )
            if installed_dependencies is not None and projected.structured is not None:
                projected = projected.model_copy(
                    update={
                        "structured": {
                            **projected.structured,
                            "dependency_inputs_sha256": installed_dependencies,
                        }
                    }
                )
            result = self._complete_result(check, projected, started_ns=started_ns)
            return await self._finish_durable_result(journal, result)
        except TypeError as exc:
            if str(exc) != "Runner returned invalid result type.":
                raise
            result = self._complete_result(
                check,
                _malformed_execution_result(check),
                started_ns=started_ns,
            )
            return await self._finish_durable_result(journal, result)

    async def _finish_durable_result(self, journal, result: ToolResult) -> ToolResult:
        if journal is None or self._recovery_tool is None:
            return result
        structured = {} if result.structured is None else dict(result.structured)
        structured.update(
            {
                "selector": journal.record["selector"],
                "selector_fingerprint": journal.record["selector_fingerprint"],
                "toolchain_profile_fingerprint": journal.record["toolchain_profile_fingerprint"],
                "argv_sha256": journal.record["argv_sha256"],
            }
        )
        result = result.model_copy(update={"structured": structured})
        return await self._recovery_tool._finish_durable_result(journal, result)

    def _complete_result(
        self,
        check: NamedCheck,
        result: ToolResult,
        *,
        started_ns: int,
    ) -> ToolResult:
        """Attach complete bounded timing and optional toolchain authority evidence."""

        structured = {} if result.structured is None else dict(result.structured)
        structured["duration_ms"] = max(0, (perf_counter_ns() - started_ns) // 1_000_000)
        completed = result.model_copy(update={"structured": structured})
        return self._attach_toolchain_evidence(check, completed)

    def _attach_toolchain_evidence(
        self,
        check: NamedCheck,
        result: ToolResult,
    ) -> ToolResult:
        if self._toolchain_profile is None:
            return result
        authority = self._toolchain_profile.command_authority(
            check.name,
            exposure="named_check",
        )
        if authority is None:  # pragma: no cover - constructor invariant
            raise AssertionError("Named check toolchain authority was lost.")
        return result.model_copy(
            update={
                "structured": {
                    **({} if result.structured is None else dict(result.structured)),
                    **self._toolchain_profile.evidence(),
                    "toolchain_command_authority_fingerprint": authority.fingerprint,
                }
            }
        )

    async def _fit_projected_result(
        self,
        ctx: ToolContext,
        *,
        check: NamedCheck,
        raw_result: ToolResult,
        workspace_observation: WorkspaceRevisionObservation | None,
        projected: ToolResult,
    ) -> ToolResult:
        """Shorten the output previews until the result fits the terminal bound.

        A toolchain-backed result is journaled, and recovered under the
        toolchain publication ceiling, so it fits that ceiling with room for
        the fields recovery adds.

        The previews are cut like ``max_model_output_bytes`` cuts them, so the
        encoding and truncation fields stay accurate and the complete output
        stays in the output artifact.
        """

        bound = call_payload_bound(self, ctx)
        if self._recovery_tool is not None:
            bound = (
                self._recovery_tool._publication_ceiling_within(bound)
                - _RECOVERY_EVIDENCE_HEADROOM_BYTES
            )
        if bound is None:
            return projected
        # Room for the timing, toolchain and journal evidence added afterwards.
        bound -= _RUN_CHECK_COMPLETION_BYTES
        if self._toolchain_profile is not None:
            bound -= _RUN_CHECK_JOURNAL_FIELD_BYTES + json_payload_bytes(
                self._toolchain_profile.evidence()
            )
        structured = projected.structured
        if tool_result_fits(projected, bound) or structured is None or "stdout" not in structured:
            return projected
        stored_output: dict[str, Any] = {}
        limit = self._max_model_output_bytes
        minimum = len(_OUTPUT_TRUNCATION_MARKER.encode("utf-8")) + 1
        while limit > minimum:
            limit = max(minimum, limit // 2)
            projected = await self._project_result(
                ctx,
                check=check,
                raw_result=raw_result,
                workspace_observation=workspace_observation,
                preview_limit=limit,
                stored_output=stored_output,
            )
            if tool_result_fits(projected, bound):
                break
        return projected

    async def _project_result(
        self,
        ctx: ToolContext,
        *,
        check: NamedCheck,
        raw_result: ToolResult,
        workspace_observation: WorkspaceRevisionObservation | None,
        preview_limit: int | None = None,
        stored_output: dict[str, Any] | None = None,
    ) -> ToolResult:
        if preview_limit is None:
            preview_limit = self._max_model_output_bytes
        structured = raw_result.structured
        error = None if structured is None else structured.get("error")
        if error == "command_denied":
            return _policy_result(check, raw_result, status="policy_denied")
        if error == "command_approval_required":
            return _policy_result(check, raw_result, status="approval_required")
        if error == "runner_unavailable" or structured is None:
            return _runner_unavailable_result(check, raw_result)

        stdout = _required_result_text(structured, "stdout")
        stderr = _required_result_text(structured, "stderr")
        stdout_encoding = _command_output_encoding(structured, "stdout")
        stderr_encoding = _command_output_encoding(structured, "stderr")
        stdout_preview, stdout_projection_truncated = _truncate_utf8(
            stdout,
            maximum=preview_limit,
        )
        stderr_preview, stderr_projection_truncated = _truncate_utf8(
            stderr,
            maximum=preview_limit,
        )
        stdout_runner_truncated = _required_result_bool(structured, "stdout_truncated")
        stderr_runner_truncated = _required_result_bool(structured, "stderr_truncated")
        timed_out = _required_result_bool(structured, "timed_out")
        cancelled = _required_result_bool(structured, "cancelled")
        exit_code = _required_result_int(structured, "exit_code")
        runner_artifacts = _result_artifacts(structured)
        output_record = canonical_durable_json_bytes(
            {
                "schema_version": RUN_CHECK_RESULT_PROJECTION_VERSION,
                "check": check.name,
                "check_profile_fingerprint": check.profile_fingerprint,
                "stdout": stdout,
                "stderr": stderr,
                "stdout_encoding": stdout_encoding,
                "stderr_encoding": stderr_encoding,
                "stdout_runner_truncated": stdout_runner_truncated,
                "stderr_runner_truncated": stderr_runner_truncated,
            },
            "check_output",
        )
        output_sha256 = "sha256:" + sha256(output_record).hexdigest()
        output_artifact: dict[str, object] | None = None
        artifact_status = "not_needed"
        if stdout_projection_truncated or stderr_projection_truncated:
            if stored_output is not None and "status" in stored_output:
                # A refit reuses the artifact an earlier projection stored.
                artifact_status = stored_output["status"]
                output_artifact = stored_output["artifact"]
            else:
                artifact_status, output_artifact = await _store_output_artifact(
                    ctx,
                    check=check,
                    content=output_record,
                    content_sha256=output_sha256,
                )
                if stored_output is not None:
                    stored_output.update(status=artifact_status, artifact=output_artifact)
        artifacts = list(runner_artifacts)
        if output_artifact is not None:
            artifacts.append(output_artifact)
        status = (
            "timed_out"
            if timed_out
            else "cancelled"
            if cancelled
            else "passed"
            if exit_code == 0
            else "failed"
        )
        mutation_settlement = _required_mutation_settlement(structured)
        cleanup_complete = mutation_settlement in {"complete", "runner_quiescent"}
        workspace_observation_complete = (
            type(workspace_observation) is WorkspaceRevisionObservation
            and workspace_observation.status is WorkspaceRevisionObservationStatus.SUPPORTED
            and workspace_observation.path_scope == "complete"
            and workspace_observation.revision is not None
        )
        workspace_observation_required = ctx.workspace is not None
        if (
            status == "passed"
            and workspace_observation_required
            and not workspace_observation_complete
        ):
            status = "partial"
        if status not in {"cancelled", "timed_out"}:
            if mutation_settlement == "deferred":
                status = "partial"
            elif mutation_settlement == "uncertain":
                status = "ambiguous"
        projected = {
            "check": check.name,
            "check_profile_fingerprint": check.profile_fingerprint,
            "status": status,
            "exit_code": exit_code,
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
            "stdout_bytes": _optional_result_nonnegative_int(structured, "stdout_bytes"),
            "stderr_bytes": _optional_result_nonnegative_int(structured, "stderr_bytes"),
            "timed_out": timed_out,
            "cancelled": cancelled,
            "timeout_s": check.timeout_s,
            "max_output_bytes": check.max_output_bytes,
            "required_executables": list(check.required_executables),
            "output_sha256": output_sha256,
            "output_artifact_status": artifact_status,
            "workspace_mutation_settlement": mutation_settlement,
            "workspace_observation_status": (
                "unavailable"
                if workspace_observation is None
                else workspace_observation.status.value
            ),
            "workspace_observation_detail_code": (
                None if workspace_observation is None else workspace_observation.detail_code
            ),
            "workspace_revision": (
                None if not workspace_observation_complete else workspace_observation.revision
            ),
            "cleanup_uncertain": mutation_settlement in {"deferred", "uncertain"},
            "artifacts": artifacts,
        }
        if mutation_settlement == "deferred":
            projected["error"] = "workspace_cleanup_deferred"
        elif mutation_settlement == "uncertain":
            projected["error"] = "workspace_cleanup_uncertain"
        elif workspace_observation_required and not workspace_observation_complete:
            projected["error"] = "workspace_observation_incomplete"
        return ToolResult(
            content=_model_content(
                check=check,
                status=status,
                exit_code=exit_code,
                stdout=stdout_preview,
                stdout_encoding=_command_output_encoding(projected, "stdout"),
                stderr=stderr_preview,
                stderr_encoding=_command_output_encoding(projected, "stderr"),
                stdout_truncated=stdout_runner_truncated or stdout_projection_truncated,
                stderr_truncated=stderr_runner_truncated or stderr_projection_truncated,
            ),
            structured=projected,
            artifacts=artifacts,
            is_error=(
                timed_out
                or cancelled
                or not cleanup_complete
                or (workspace_observation_required and not workspace_observation_complete)
            ),
        )


def _validate_argv(argv: tuple[str, ...]) -> None:
    if not argv:
        raise ValueError("Named check process commands require non-empty argv.")
    if len(argv) > MAX_NAMED_CHECK_ARGV_ENTRIES:
        raise ValueError(
            f"command argv must contain at most {MAX_NAMED_CHECK_ARGV_ENTRIES} entries."
        )
    total_bytes = 0
    for entry in argv:
        if type(entry) is not str:
            raise TypeError("command argv entries must be strings.")
        require_durable_text(entry, "command argv entry")
        size = len(entry.encode("utf-8"))
        if size > MAX_NAMED_CHECK_ARGV_ENTRY_BYTES:
            raise ValueError(
                f"command argv entries must not exceed {MAX_NAMED_CHECK_ARGV_ENTRY_BYTES} bytes."
            )
        total_bytes += size
    if total_bytes > MAX_NAMED_CHECK_ARGV_BYTES:
        raise ValueError(f"command argv must not exceed {MAX_NAMED_CHECK_ARGV_BYTES} bytes.")


def _validated_executable_requirements(values: Iterable[str]) -> set[str]:
    if isinstance(values, str | bytes):
        raise TypeError("required_executables must be an iterable of strings.")
    snapshot = _bounded_iterable_snapshot(
        values,
        field_name="required_executables",
        maximum=MAX_NAMED_CHECK_EXECUTABLE_REQUIREMENTS,
    )
    executables: set[str] = set()
    for value in snapshot:
        executable = require_durable_clean_nonblank(value, "required_executables item")
        if len(executable.encode("utf-8")) > MAX_NAMED_CHECK_ARGV_ENTRY_BYTES:
            raise ValueError(
                "required_executables entries must not exceed "
                f"{MAX_NAMED_CHECK_ARGV_ENTRY_BYTES} bytes."
            )
        executables.add(executable)
    return executables


def _bounded_iterable_snapshot(
    values: Iterable[_T],
    *,
    field_name: str,
    maximum: int,
) -> tuple[_T, ...]:
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise TypeError(f"{field_name} must be an iterable.") from exc
    snapshot = tuple(islice(iterator, maximum + 1))
    if len(snapshot) > maximum:
        raise ValueError(f"{field_name} must contain at most {maximum} entries.")
    return snapshot


def _bounded_positive_int(value: int, *, field_name: str, maximum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")
    if value > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}.")
    return value


def _required_result_text(structured: Mapping[str, object], field_name: str) -> str:
    value = structured.get(field_name)
    if type(value) is not str:
        raise TypeError("Runner returned invalid result type.")
    return value


def _required_result_bool(structured: Mapping[str, object], field_name: str) -> bool:
    value = structured.get(field_name)
    if type(value) is not bool:
        raise TypeError("Runner returned invalid result type.")
    return value


def _required_result_int(structured: Mapping[str, object], field_name: str) -> int:
    value = structured.get(field_name)
    if type(value) is not int:
        raise TypeError("Runner returned invalid result type.")
    return value


def _optional_result_nonnegative_int(
    structured: Mapping[str, object],
    field_name: str,
) -> int | None:
    value = structured.get(field_name)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise TypeError("Runner returned invalid result type.")
    return value


def _required_mutation_settlement(structured: Mapping[str, object]) -> str:
    value = structured.get("workspace_mutation_settlement")
    if type(value) is not str or value not in {
        "complete",
        "runner_quiescent",
        "deferred",
        "uncertain",
    }:
        raise TypeError("Runner returned invalid result type.")
    return value


def _result_artifacts(structured: Mapping[str, object]) -> list[dict]:
    value = structured.get("artifacts", [])
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise TypeError("Runner returned invalid result type.")
    return copy_json_value(list(value), "artifacts")


def _truncate_utf8(value: str, *, maximum: int) -> tuple[str, bool]:
    """Keep the start and the end of ``value`` around a marker, within ``maximum`` bytes.

    Test runners print what they collected first and which tests failed last.
    """

    encoded = value.encode("utf-8")
    if len(encoded) <= maximum:
        return value, False
    # One more byte for the line break between the marker and the end.
    kept = max(0, maximum - len(_OUTPUT_TRUNCATION_MARKER.encode("utf-8")) - 1)
    head = encoded[: kept - kept // 2].decode("utf-8", errors="ignore").rstrip()
    if kept < 2:
        return head + _OUTPUT_TRUNCATION_MARKER, True
    tail = encoded[-(kept // 2) :].decode("utf-8", errors="ignore").lstrip("\r\n")
    return f"{head}{_OUTPUT_TRUNCATION_MARKER}\n{tail}", True


async def _store_output_artifact(
    ctx: ToolContext,
    *,
    check: NamedCheck,
    content: bytes,
    content_sha256: str,
) -> tuple[str, dict[str, object] | None]:
    artifact_store = ctx.artifact_store
    if artifact_store is None:
        return "unavailable", None
    artifact_id = None
    if ctx.idempotency_key is not None:
        identity = sha256(
            b"cayu-check-output-v1\0"
            + ctx.session_id.encode("utf-8")
            + b"\0"
            + ctx.idempotency_key.encode("utf-8")
            + b"\0"
            + check.name.encode("utf-8")
        ).hexdigest()[:32]
        artifact_id = f"art_{identity}"
    try:
        artifact = await artifact_store.put_bytes(
            content,
            artifact_id=artifact_id,
            filename=f"check-{check.name}-output.json",
            content_type="application/json",
            scope=ArtifactScope.SESSION,
            session_id=ctx.session_id,
            agent_name=ctx.agent_name,
            environment_name=ctx.environment_name,
            metadata={
                "operation": "run_check",
                "check": check.name,
                "check_profile_fingerprint": check.profile_fingerprint,
                "content_sha256": content_sha256,
                "result_projection_version": RUN_CHECK_RESULT_PROJECTION_VERSION,
            },
        )
    except Exception:
        return "failed", None
    if type(artifact) is not ArtifactMetadata:
        return "failed", None
    return "stored", artifact.model_dump(mode="json")


def _model_content(
    *,
    check: NamedCheck,
    status: str,
    exit_code: int,
    stdout: str,
    stderr: str,
    stdout_encoding: str,
    stderr_encoding: str,
    stdout_truncated: bool,
    stderr_truncated: bool,
) -> str:
    first = (
        f"Check {check.name!r} {status}."
        if status in {"passed", "failed"}
        else f"Check {check.name!r} {status.replace('_', ' ')}."
    )
    if status == "failed":
        first = f"{first[:-1]} with exit code {exit_code}."
    sections = [first]
    if stdout.strip():
        sections.append(f"{_command_output_label('stdout', stdout_encoding)}:\n{stdout.strip()}")
    if stderr.strip():
        sections.append(f"{_command_output_label('stderr', stderr_encoding)}:\n{stderr.strip()}")
    if stdout_truncated or stderr_truncated:
        sections.append("Check output was truncated; inspect the structured artifact evidence.")
    return "\n\n".join(sections)


def _base_error_evidence(check: NamedCheck, *, status: str) -> dict[str, object]:
    return {
        "check": check.name,
        "check_profile_fingerprint": check.profile_fingerprint,
        "status": status,
        "timeout_s": check.timeout_s,
        "max_output_bytes": check.max_output_bytes,
        "required_executables": list(check.required_executables),
    }


def _toolchain_label(profile: CodingToolchainProfile) -> str:
    return "Docker toolchain" if type(profile) is DockerCodingToolchainProfile else "toolchain"


def _toolchain_dependency_failure_result(
    check: NamedCheck,
    exc: CodingToolchainError,
    *,
    result: ToolResult | None = None,
) -> ToolResult:
    status = dependency_failure_status(exc.code)
    structured = (
        _base_error_evidence(check, status=status)
        if result is None or result.structured is None
        else dict(result.structured)
    )
    structured.update(
        {
            "status": status,
            "error": exc.code,
            "dependency_path_count": exc.path_count,
            "dependency_paths_fingerprint": exc.paths_fingerprint,
        }
    )
    return ToolResult(
        content=str(exc),
        structured=structured,
        artifacts=[] if result is None else result.artifacts,
        is_error=True,
    )


def _policy_result(check: NamedCheck, raw_result: ToolResult, *, status: str) -> ToolResult:
    structured = {
        **_base_error_evidence(check, status=status),
        **({} if raw_result.structured is None else dict(raw_result.structured)),
    }
    return ToolResult(
        content=f"Check {check.name!r} was refused. {raw_result.content}",
        structured=structured,
        artifacts=raw_result.artifacts,
        is_error=True,
    )


def _runner_unavailable_result(check: NamedCheck, raw_result: ToolResult) -> ToolResult:
    structured = {
        **_base_error_evidence(check, status="runner_unavailable"),
        **({} if raw_result.structured is None else dict(raw_result.structured)),
    }
    return ToolResult(
        content=f"Check {check.name!r} could not run. {raw_result.content}",
        structured=structured,
        artifacts=raw_result.artifacts,
        is_error=True,
    )


def _execution_failure_result(check: NamedCheck, exc: RunnerExecutionError) -> ToolResult:
    mutation_settlement = runner_workspace_mutation_settlement(result=None, error=exc)
    return ToolResult(
        content=f"Check {check.name!r} failed at the runner execution boundary.",
        structured={
            **_base_error_evidence(check, status="execution_failed"),
            "error": "runner_execution_failed",
            "diagnostic": copy_json_value(exc.diagnostic, "diagnostic"),
            "workspace_mutation_settlement": mutation_settlement,
            "cleanup_uncertain": mutation_settlement in {"deferred", "uncertain"},
        },
        artifacts=exc.artifacts,
        is_error=True,
    )


def _malformed_execution_result(check: NamedCheck) -> ToolResult:
    return ToolResult(
        content=f"Check {check.name!r} returned malformed runner evidence.",
        structured={
            **_base_error_evidence(check, status="malformed_execution"),
            "error": "malformed_runner_result",
        },
        is_error=True,
    )


def named_checks_from_toolchain(
    profile: CodingToolchainProfile,
    *,
    identities: Mapping[str, ExecutionProfileBehaviorIdentity] | None = None,
    identity_prefix: str = "cayu.named_check",
) -> tuple[NamedCheck, ...]:
    """Declare one ``NamedCheck`` per named-check authority of a toolchain profile.

    Each check runs its authority's exact argv with its timeout and output
    bound, so it passes ``RunCheckTool``'s match against the profile. A check
    takes its identity from ``identities`` by name; one without an entry gets
    ``<identity_prefix>.<name>`` versioned by the authority's fingerprint, so
    changing the authority changes the identity.
    """

    owned = owned_coding_toolchain_profile(profile)
    supplied = {} if identities is None else dict(identities)
    checks: list[NamedCheck] = []
    for authority in owned.named_check_authorities:
        identity = supplied.get(authority.selector) or ExecutionProfileBehaviorIdentity(
            name=f"{identity_prefix}.{authority.selector}",
            behavior_version="1",
            implementation_version=authority.fingerprint,
        )
        checks.append(
            NamedCheck(
                name=authority.selector,
                description=authority.description,
                command=ExecCommand.process(*authority.command_argv()),
                timeout_s=authority.timeout_seconds,
                max_output_bytes=authority.max_output_bytes,
                execution_profile_identity=identity,
            )
        )
    unknown = sorted(set(supplied) - {check.name for check in checks})
    if unknown:
        raise ValueError(
            "identities name checks the toolchain profile doesn't declare: " + ", ".join(unknown)
        )
    if not checks:
        raise ValueError("The toolchain profile declares no named-check authorities.")
    return tuple(checks)


class ExactNamedCheckCommandPolicy(CommandPolicy):
    """Allow exactly the declared checks' process argv and timeouts, nothing else.

    The defense-in-depth policy ``RunCheckTool`` requires: a request passes
    only as one declared check's argv and timeout, run in ``workspace_path``
    with no working-directory override, environment or stdin.
    """

    def __init__(
        self,
        checks: Iterable[NamedCheck],
        *,
        workspace_path: str = "/workspace",
        execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None,
    ) -> None:
        owned_checks = tuple(checks)
        if not owned_checks or any(type(check) is not NamedCheck for check in owned_checks):
            raise TypeError("checks must be one or more exact NamedCheck declarations.")
        path = require_durable_clean_nonblank(workspace_path, "workspace_path")
        if not path.startswith("/"):
            raise ValueError("workspace_path must be an absolute guest path.")
        allowed = sorted(
            {(tuple(check.command.argv or ()), check.timeout_s) for check in owned_checks}
        )
        self._allowed = frozenset(allowed)
        self._workspace_path = path
        if execution_profile_identity is None:
            material = {
                "workspace_path": path,
                "allowed": [[list(argv), timeout] for argv, timeout in allowed],
            }
            execution_profile_identity = ExecutionProfileBehaviorIdentity(
                name="cayu.exact_named_check_command_policy",
                behavior_version="1",
                implementation_version="sha256:"
                + sha256(
                    canonical_durable_json_bytes(material, "exact_named_check_policy")
                ).hexdigest(),
            )
        owned_identity = copy_execution_profile_behavior_identity(execution_profile_identity)
        if owned_identity is None:
            raise TypeError(
                "execution_profile_identity must be an ExecutionProfileBehaviorIdentity."
            )
        self._identity = owned_identity

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return self._identity

    async def evaluate(self, ctx: ToolContext, request: CommandRequest) -> CommandPolicyResult:
        del ctx
        command = request.command
        exact = (
            command.kind == "process"
            and command.shell is None
            and command.argv is not None
            and (tuple(command.argv), request.timeout_s) in self._allowed
            and request.cwd is None
            and request.canonical_cwd == self._workspace_path
            and request.env is None
            and request.stdin is None
        )
        return CommandPolicyResult(
            decision=CommandPolicyDecision.ALLOW if exact else CommandPolicyDecision.DENY,
            reason=None if exact else "Command is not an exact declared named check.",
        )
