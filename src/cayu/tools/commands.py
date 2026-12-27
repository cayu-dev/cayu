from __future__ import annotations

import asyncio
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from inspect import isawaitable
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cayu._validation import (
    copy_json_value,
    require_clean_nonblank,
    require_nonblank,
    require_unicode_scalar_text,
)
from cayu.runners import ExecCommand, ExecResult, RunnerUnavailableError
from cayu.runners._cleanup import runner_cancellation_failure
from cayu.runners.base import (
    CommandEndedBy,
    RunnerWorkspaceMutationSettlement,
    _clear_preflight_traceback_frames,
    _CommandValidationModel,
    runner_execution_error,
    runner_workspace_mutation_settlement,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.tools._errors import structured_invalid_arguments, tool_argument_validation
from cayu.tools._invocation_lifetime import run_time_left_for_call
from cayu.tools._operation_boundary import (
    await_invocation_cancellation_checkpoint,
    await_invocation_operation,
)
from cayu.tools._redaction import active_secret_redactor_snapshot, record_ambiguous_secret_output
from cayu.tools._runner import InvocationRunnerHandle
from cayu.tools._terminal_bounds import (
    DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
    MAX_TOOL_TERMINAL_PAYLOAD_BYTES,
    bounded_terminal_result,
    call_payload_bound,
    cut_text_to_json_bytes,
    json_string_body_bytes,
    prefix_within_json_bytes,
    spec_with_terminal_payload_bound,
    tool_result_fits,
)
from cayu.tools.base import (
    _COMMAND_POLICY_DENIAL_SOURCE,
    _POLICY_DENIAL_TEXT_MAX_BYTES,
    Tool,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
    _bound_policy_denial_result,
)
from cayu.tools.display import ToolDisplay
from cayu.tools.process_diagnostics import (
    DEFAULT_MAX_COMMAND_TIMEOUT_SECONDS,
    MAX_COMMAND_TIMEOUT_SECONDS,
    ProcessCommandCapabilities,
    ProcessCommandDiagnostic,
)

DEFAULT_OUTPUT_LIMIT_BYTES = 50_000
# The largest per-stream capture any exec_command may allow. A tool allows at
# most its own max_terminal_payload_bytes per stream, since its result is fitted
# to that bound anyway.
MAX_OUTPUT_LIMIT_BYTES = MAX_TOOL_TERMINAL_PAYLOAD_BYTES
DEFAULT_TIMEOUT_SECONDS = 60
# A command the run's time limit would cut off gets a shorter timeout, leaving
# the runner up to this long (at most half the time left) to stop it and return
# its output before the runtime stops the call.
_RUN_TIME_STOP_MARGIN_SECONDS = 5.0
# ExecCommandTool(max_timeout_seconds=...) raises the default up to the maximum.
DEFAULT_MAX_TIMEOUT_SECONDS = DEFAULT_MAX_COMMAND_TIMEOUT_SECONDS
MAX_TIMEOUT_SECONDS = MAX_COMMAND_TIMEOUT_SECONDS


def _safe_env_name(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= 128
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) is not None
    )


class CommandPolicyDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    # Refuses the command inline from ExecCommandTool's own seam (an error ToolResult). This does NOT
    # create a durable approval checkpoint — for real pause/resume HITL use
    # `ToolPolicyDecision.REQUIRE_APPROVAL`. Named/valued distinctly so neither surface collides.
    REQUIRE_COMMAND_APPROVAL = "require_command_approval"


class CommandRequest(_CommandValidationModel):
    """Exec request evaluated by a :class:`CommandPolicy`.

    ``cwd`` preserves the original requested value for audit and backward
    compatibility. ``canonical_cwd`` is the active runner's resolved working
    directory and is the value execution will receive. The canonical field is
    optional only so policy metadata serialized before it was introduced can
    still be loaded; :class:`ExecCommandTool` always supplies it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    command: ExecCommand
    cwd: str | None = None
    canonical_cwd: str | None = None
    env: dict[str, str] | None = None
    timeout_s: int
    stdin: str | None = None

    @field_validator("command")
    @classmethod
    def copy_command(cls, value: ExecCommand) -> ExecCommand:
        if type(value) is not ExecCommand:
            raise TypeError("CommandRequest.command must be an ExecCommand.")
        return ExecCommand.model_validate(value.model_dump(mode="python"))


class CommandPolicyResult(BaseModel):
    """Authorization decision for one exec_command invocation."""

    model_config = ConfigDict(extra="forbid")

    decision: CommandPolicyDecision
    reason: str | None = None
    process_diagnostic: ProcessCommandDiagnostic | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    denied_env_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    allowed_env_names: tuple[str, ...] | None = Field(
        default=None, max_length=64, exclude_if=lambda value: value is None
    )
    allowed_env_names_truncated: bool = Field(default=False, exclude_if=lambda value: not value)

    @field_validator("denied_env_name")
    @classmethod
    def validate_denied_env_name(cls, value: str | None) -> str | None:
        if (
            value is not None
            and value not in {"<invalid-or-oversized-name>", "<withheld-name>"}
            and not _safe_env_name(value)
        ):
            raise ValueError("denied_env_name must be a bounded environment identifier")
        return value

    @field_validator("allowed_env_names")
    @classmethod
    def validate_allowed_env_names(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is not None and any(not _safe_env_name(name) for name in value):
            raise ValueError("allowed_env_names must contain bounded environment identifiers")
        return value

    @field_validator("reason")
    @classmethod
    def validate_optional_reason(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_nonblank(value, info.field_name)


class CommandPolicy(ABC):
    """Authorizes exec_command requests before they reach the runner.

    With a policy, ``ExecCommandTool`` resolves the requested ``cwd`` through
    the active runner and runs the selected backend's side-effect-free preflight
    before evaluation, then supplies both the requested and canonical forms. An
    allowed command executes with that same canonical value. Without a policy
    the model-controlled command, ``cwd``, and ``env`` pass straight to the
    runner. Hosts that need an allow/deny/approval seam attach a policy via
    ``ExecCommandTool(policy=...)``.
    """

    @property
    def process_capabilities(self) -> ProcessCommandCapabilities | None:
        """Optional public capability snapshot; discovery never grants authority."""
        return None

    @property
    def allowed_environment_names(self) -> tuple[str, ...] | None:
        """Optional name-only discovery; None means this policy does not declare a list."""
        return None

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        """Return a stable application declaration, or ``None`` when non-portable."""

        return None

    @abstractmethod
    async def evaluate(self, ctx: ToolContext, request: CommandRequest) -> CommandPolicyResult:
        """Return whether this command may execute."""


class ExecCommandTool(Tool):
    """Run a process or explicit shell command with the environment's runner.

    It mutates the workspace, so each call first records a workspace observation
    intent. In an environment that resolves secrets dynamically (a factory that
    doesn't declare ``secret_resolution_scope = "static"``, or an environment with
    a vault or credential proxy) that record needs the session store's public
    authority alias keyring. Without one, Cayu refuses the pairing at registration
    (concrete environments) or before the session's first model call (factories);
    declare the factory static or configure a persistent keyring (see
    ``docs/environment-factories.md``). Tests
    on ``CayuApp()`` don't catch this: its default in-memory store makes its own key.
    """

    runs_in_place = True
    spec = ToolSpec(
        display=ToolDisplay(verb="Ran", noun="command"),
        name="exec_command",
        # Runs commands with side effects; never overlaps other tools in a round.
        parallel_safe=False,
        effect=ToolEffect.EXTERNAL,
        workspace_mutation=True,
        description="Execute a process or explicit shell command with the active runner.",
        input_schema={
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["process", "shell"],
                },
                "argv": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "pattern": r"\S",
                    },
                    "minItems": 1,
                },
                "shell": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": r"\S",
                },
                "cwd": {"type": "string"},
                "env": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                },
                "timeout_s": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": DEFAULT_MAX_TIMEOUT_SECONDS,
                    "default": DEFAULT_TIMEOUT_SECONDS,
                },
                "stdin": {"type": "string"},
                "max_output_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
                    "default": DEFAULT_OUTPUT_LIMIT_BYTES,
                },
            },
            "description": (
                "Use kind='process' with argv, or kind='shell' with shell. "
                "Do not provide both argv and shell. When kind is omitted it "
                "is inferred from whichever of argv or shell is provided."
            ),
        },
    )

    def _execution_profile_material(self) -> dict[str, object]:
        """Return Cayu-owned behavior inputs; command policy is profiled separately."""

        material: dict[str, object] = {}
        # A timeout that's hit changes the result, so a set one is pinned; the
        # default is left out so a Cayu release can change it without a new identity.
        if self._default_timeout_seconds != DEFAULT_TIMEOUT_SECONDS:
            material["default_timeout_seconds"] = self._default_timeout_seconds
        # Added only when raised, so existing execution profiles keep their identity.
        if self._max_timeout_seconds != DEFAULT_MAX_TIMEOUT_SECONDS:
            material["max_timeout_seconds"] = self._max_timeout_seconds
        return material

    def __init__(
        self,
        spec: ToolSpec | None = None,
        *,
        policy: CommandPolicy | None = None,
        default_timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_terminal_payload_bytes: int | None = None,
        max_timeout_seconds: int | None = None,
    ) -> None:
        if policy is not None and not isinstance(policy, CommandPolicy):
            raise TypeError("ExecCommandTool policy must implement CommandPolicy.")
        capabilities = None if policy is None else policy.process_capabilities
        if max_timeout_seconds is None:
            # A policy that admits longer commands raises the tool's ceiling too.
            max_timeout_seconds = max(
                DEFAULT_MAX_TIMEOUT_SECONDS,
                0 if capabilities is None else capabilities.max_timeout_s,
            )
        if (
            isinstance(max_timeout_seconds, bool)
            or not isinstance(max_timeout_seconds, int)
            or not 1 <= max_timeout_seconds <= MAX_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"max_timeout_seconds must be an integer between 1 and {MAX_TIMEOUT_SECONDS}"
            )
        if (
            isinstance(default_timeout_seconds, bool)
            or not isinstance(default_timeout_seconds, int)
            or not 1 <= default_timeout_seconds <= max_timeout_seconds
        ):
            raise ValueError(
                f"default_timeout_seconds must be an integer between 1 and {max_timeout_seconds}"
            )
        base_spec = type(self).spec if spec is None else spec
        bounded_spec = spec_with_terminal_payload_bound(
            base_spec,
            max_terminal_payload_bytes,
            default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
        )
        output_maximum = bounded_spec.max_terminal_payload_bytes
        assert output_maximum is not None
        schema = base_spec.input_schema
        schema["properties"]["timeout_s"]["default"] = default_timeout_seconds
        schema["properties"]["timeout_s"]["maximum"] = max_timeout_seconds
        schema["properties"]["max_output_bytes"]["maximum"] = output_maximum
        names = None if policy is None else policy.allowed_environment_names
        if names is not None:
            safe_names = tuple(name for name in names if _safe_env_name(name))[:64]
            schema["properties"]["env"]["description"] = (
                "Configured policy environment names (values are never disclosed): "
                + json.dumps(safe_names)
                + (
                    ". List truncated; policy still validates every override."
                    if len(safe_names) != len(names)
                    or (
                        policy is not None
                        and policy.process_capabilities is not None
                        and policy.process_capabilities.environment_names_withheld
                    )
                    else ". The policy still validates values and execution authority."
                )
            )
        if capabilities is not None:
            schema["description"] = (
                "Effective process policy capabilities (unpublished names and cwd paths are withheld): "
                + capabilities.model_dump_json()
            )
        super().__init__(bounded_spec.model_copy(update={"input_schema": schema}))
        self._policy = policy
        self._default_timeout_seconds = default_timeout_seconds
        self._max_timeout_seconds = max_timeout_seconds
        self._max_output_bytes = output_maximum

    @property
    def command_policy(self) -> CommandPolicy | None:
        """Return the enforcing command policy, if one is configured."""

        return self._policy

    @property
    def runner_stop_settles_call(self) -> bool:
        # A cancelled call has only its runner command in flight.
        return True

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        runner = _require_runner(ctx)
        if runner is None:
            return ToolResult(
                content="No runner configured for this tool call.",
                is_error=True,
            )
        with tool_argument_validation():
            max_output_bytes = _optional_limited_int(
                args,
                "max_output_bytes",
                default=DEFAULT_OUTPUT_LIMIT_BYTES,
                maximum=self._max_output_bytes,
            )
            timeout_s = _optional_limited_int(
                args,
                "timeout_s",
                default=self._default_timeout_seconds,
                maximum=self._max_timeout_seconds,
            )
            command = _command_from_args(args)
            cwd = _optional_string(args, "cwd")
            if cwd is not None:
                _validate_command_text(cwd, "cwd")
            env = _optional_env(args)
            stdin = _optional_string(args, "stdin", allow_blank=True)
            if stdin is not None:
                require_unicode_scalar_text(stdin, "stdin")
            canonical_cwd = runner.resolve_cwd(cwd)
        requested_timeout_s = timeout_s
        # Fit before the policy sees the request, and again at dispatch below.
        fitted = _fit_timeout_to_run_time(ctx, timeout_s)
        if isinstance(fitted, ToolResult):
            return fitted
        timeout_s = fitted
        return await self._execute_resolved_command(
            ctx,
            command=command,
            cwd=cwd,
            canonical_cwd=canonical_cwd,
            env=env,
            timeout_s=timeout_s,
            requested_timeout_s=requested_timeout_s,
            stdin=stdin,
            max_output_bytes=max_output_bytes,
            policy_source=self,
            include_runner_evidence=False,
            max_result_bytes=call_payload_bound(self, ctx),
        )

    async def _execute_resolved_command(
        self,
        ctx: ToolContext,
        *,
        command: ExecCommand,
        cwd: str | None,
        canonical_cwd: str | None,
        env: dict[str, str] | None,
        timeout_s: int,
        stdin: str | None,
        max_output_bytes: int,
        policy_source: object,
        include_runner_evidence: bool,
        max_result_bytes: int | None = None,
        requested_timeout_s: int | None = None,
    ) -> ToolResult:
        """Execute one owned request through the canonical command boundary.

        Built-in tools with a narrower model-facing contract use this method
        after resolving their application-owned command. Argument parsing stays
        with the caller, while runner selection, canonical cwd validation,
        preflight, command policy, execution, and result validation remain one
        implementation.
        """

        runner = _require_runner(ctx)
        if runner is None:
            return ToolResult(
                content="No runner configured for this tool call.",
                is_error=True,
            )
        if canonical_cwd is None:
            canonical_cwd = runner.resolve_cwd(cwd)
        if self._policy is not None:
            preflight_runner = _require_runner_preflight(runner)
            preflight_failure: Exception | None = None
            try:
                await _run_command_preflight(
                    preflight_runner,
                    command,
                    cwd=canonical_cwd,
                    env=env,
                    timeout_s=timeout_s,
                    stdin=stdin,
                    output_limit_bytes=max_output_bytes,
                )
            except Exception as exc:
                preflight_failure = exc
            if preflight_failure is not None:
                caller_cancellation = await await_invocation_cancellation_checkpoint()
                if caller_cancellation is not None:
                    raise caller_cancellation from preflight_failure
                if isinstance(preflight_failure, RunnerUnavailableError):
                    return _runner_unavailable_result(preflight_failure)
                raise preflight_failure from None
            verdict = await self._policy.evaluate(
                ctx,
                CommandRequest(
                    command=command,
                    cwd=cwd,
                    canonical_cwd=canonical_cwd,
                    env=env,
                    timeout_s=timeout_s,
                    stdin=stdin,
                ),
            )
            if type(verdict) is not CommandPolicyResult:
                raise TypeError("Command policy must return a CommandPolicyResult.")
            if verdict.decision is not CommandPolicyDecision.ALLOW:
                return _policy_refusal_result(verdict, ctx=ctx, source=policy_source)
            cwd = canonical_cwd
        if requested_timeout_s is not None:
            # exec_command's own request: preflight and policy took time too.
            fitted = _fit_timeout_to_run_time(ctx, timeout_s)
            if isinstance(fitted, ToolResult):
                return fitted
            timeout_s = fitted
        else:
            requested_timeout_s = timeout_s
        try:
            result = await runner.exec(
                command,
                cwd=cwd,
                env=env,
                timeout_s=timeout_s,
                stdin=stdin,
                output_limit_bytes=max_output_bytes,
            )
        except RunnerUnavailableError as exc:
            return _runner_unavailable_result(exc)
        result = _require_exec_result(result)
        mutation_settlement = runner_workspace_mutation_settlement(result=result, error=None)
        stdout, stdout_encoding = _portable_command_output(result.stdout)
        stderr, stderr_encoding = _portable_command_output(result.stderr)
        exec_result = result

        def build(streams: dict[str, _CommandStream]) -> ToolResult:
            out, err = streams["stdout"], streams["stderr"]
            content = _command_content(
                stdout=out.text,
                stderr=err.text,
                exit_code=exec_result.exit_code,
                timed_out=exec_result.timed_out,
                cancelled=exec_result.cancelled,
                timeout_s=timeout_s,
                requested_timeout_s=requested_timeout_s,
                stdout_truncated=out.truncated,
                stderr_truncated=err.truncated,
                mutation_settlement=mutation_settlement,
                ended_by=exec_result.ended_by,
            )
            encoded_streams = [
                name
                for name, stream in streams.items()
                if stream.encoding in ("json-string", "json-string-preview")
            ]
            if encoded_streams:
                content = f"[JSON string encoding: {', '.join(encoded_streams)}]\n{content}"
            structured = {
                "stdout": out.text,
                "stderr": err.text,
                "stdout_encoding": out.encoding,
                "stderr_encoding": err.encoding,
                "stdout_bytes": exec_result.stdout_bytes,
                "stderr_bytes": exec_result.stderr_bytes,
                "stdout_truncated": out.truncated,
                "stderr_truncated": err.truncated,
                "exit_code": exec_result.exit_code,
                "timed_out": exec_result.timed_out,
                "cancelled": exec_result.cancelled,
                "artifacts": copy_json_value(exec_result.artifacts, "artifacts"),
            }
            if exec_result.ended_by is not None:
                structured["ended_by"] = exec_result.ended_by.model_dump(mode="json")
            if timeout_s < requested_timeout_s:
                structured["timeout_s"] = timeout_s
                structured["requested_timeout_s"] = requested_timeout_s
            if include_runner_evidence:
                structured.update(
                    {
                        "workspace_mutation_settlement": mutation_settlement,
                    }
                )
            return ToolResult(
                content=content,
                structured=structured,
                artifacts=exec_result.artifacts,
                is_error=exec_result.timed_out or exec_result.cancelled,
            )

        streams = {
            "stdout": _CommandStream(stdout, stdout_encoding, result.stdout_truncated),
            "stderr": _CommandStream(stderr, stderr_encoding, result.stderr_truncated),
        }
        built = build(streams)
        if max_result_bytes is None:
            return built
        # Judge and cut only text redacted with the current registry: the
        # runtime redacts before enforcing the bound, a placeholder can be
        # longer than its secret, and a cut must never split a secret.
        snapshot = active_secret_redactor_snapshot(ctx)
        if snapshot.redactor.has_values:
            streams = {
                name: _CommandStream(
                    snapshot.redactor.redact_text(stream.text),
                    stream.encoding,
                    stream.truncated,
                )
                for name, stream in streams.items()
            }
            if tool_result_fits(build(streams), max_result_bytes):
                # The runtime redacts the published result itself.
                return built
        elif tool_result_fits(built, max_result_bytes):
            return built
        fitted = _fit_command_streams(build, streams, max_result_bytes)
        if fitted is None:
            return built
        record_ambiguous_secret_output(ctx, snapshot)
        return fitted


def _process_diagnostic_content(prefix: str, diagnostic: ProcessCommandDiagnostic) -> str:
    """Fit public name lists to the text budget without dropping correction limits."""
    prefix += (
        " "
        + diagnostic.correction_hint
        + " Do not replay suppressed arguments from transcript history.\n"
    )
    snapshot = diagnostic.model_dump(mode="json")
    capabilities = snapshot["capabilities"]
    name_fields = ("allowed_executables", "approval_required_executables", "allowed_env_names")
    while True:
        content = prefix + json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
        if len(content.encode("utf-8")) <= _POLICY_DENIAL_TEXT_MAX_BYTES:
            return content
        populated = [field for field in name_fields if capabilities[field]]
        if not populated:
            # Arbitrary custom-policy reasons remain subject to the ordinary bound.
            return content
        largest = max(populated, key=lambda field: len(json.dumps(capabilities[field])))
        capabilities[largest].pop()
        snapshot["capability_names_truncated"] = True


def _policy_refusal_result(
    verdict: CommandPolicyResult,
    *,
    ctx: ToolContext,
    source: object,
) -> ToolResult:
    if verdict.decision is CommandPolicyDecision.DENY:
        content = "Command denied by policy."
        error = "command_denied"
    else:
        content = "Command requires approval before it can run."
        error = "command_approval_required"
    reason = verdict.reason or content
    if verdict.reason is not None:
        content = f"{content} {verdict.reason}"
    if verdict.process_diagnostic is not None:
        # Providers may serialize only content, omitting structured tool data.
        content = _process_diagnostic_content(content, verdict.process_diagnostic)
    raw_result = ToolResult(
        content=content,
        structured={
            "error": error,
            "recovery_instruction": (
                "Choose a command permitted by the configured command policy, or ask the "
                "application operator to authorize the required capability. Do not retry "
                "suppressed arguments from transcript history."
            ),
            **(
                {
                    "process_diagnostic": verdict.process_diagnostic.model_dump(mode="json"),
                    "recovery_instruction": verdict.process_diagnostic.correction_hint
                    + " Do not replay suppressed arguments from transcript history.",
                }
                if verdict.process_diagnostic is not None
                else {}
            ),
            "decision": str(verdict.decision),
            "reason": verdict.reason,
            **(
                {"allowed_env_names_truncated": True} if verdict.allowed_env_names_truncated else {}
            ),
            **(
                {"denied_env_name": verdict.denied_env_name}
                if verdict.denied_env_name is not None
                else {}
            ),
            **(
                {"allowed_env_names": list(verdict.allowed_env_names)}
                if verdict.allowed_env_names is not None
                else {}
            ),
        },
        is_error=True,
    )
    ctx._record_policy_denial(
        source=source,
        denied_by=_COMMAND_POLICY_DENIAL_SOURCE,
        decision=verdict.decision.value,
        reason=reason,
        result=raw_result,
    )
    return _bound_policy_denial_result(raw_result)


def _command_from_args(args: dict) -> ExecCommand:
    argv = args.get("argv")
    shell = args.get("shell")
    if argv is not None and shell is not None:
        raise ValueError("Tool arguments `argv` and `shell` cannot both be provided.")
    kind = args.get("kind")
    if kind is None:
        if argv is not None:
            kind = "process"
        elif shell is not None:
            kind = "shell"
        else:
            raise ValueError("Tool arguments must include `argv` or `shell`.")
    if kind == "process":
        if shell is not None:
            raise ValueError("Tool argument `shell` cannot be provided when kind is `process`.")
        if argv is None:
            raise ValueError("Tool argument `argv` is required when kind is `process`.")
        if type(argv) is not list:
            raise ValueError("Tool argument `argv` must be a list.")
        for item in argv:
            if type(item) is not str:
                raise ValueError("Tool argument `argv` entries must be strings.")
            _validate_command_text(item, "argv entry")
            # The tool's schema says so too, but admission leaves this check here.
            if not item.strip():
                raise ValueError("Tool argument `argv` entries must not be blank.")
        return ExecCommand.process(*argv)
    if kind == "shell":
        if argv is not None:
            raise ValueError("Tool argument `argv` cannot be provided when kind is `shell`.")
        if shell is None:
            raise ValueError("Tool argument `shell` is required when kind is `shell`.")
        if type(shell) is not str:
            raise ValueError("Tool argument `shell` must be a string.")
        _validate_command_text(shell, "shell")
        return ExecCommand.bash(shell)
    raise ValueError("Tool argument `kind` must be `process` or `shell`.")


def _optional_string(
    args: dict,
    key: str,
    *,
    allow_blank: bool = False,
) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError(f"Tool argument `{key}` must be a string.")
    if allow_blank:
        return value
    return require_nonblank(value, key)


def _optional_limited_int(
    args: dict,
    key: str,
    *,
    default: int,
    maximum: int,
) -> int:
    value = args.get(key, default)
    if type(value) is not int:
        raise ValueError(f"Tool argument `{key}` must be an integer.")
    if value <= 0:
        raise ValueError(f"Tool argument `{key}` must be greater than zero.")
    if value > maximum:
        raise ValueError(f"Tool argument `{key}` must be at most {maximum}.")
    return value


def _optional_env(args: dict) -> dict[str, str] | None:
    value = args.get("env")
    if value is None:
        return None
    if type(value) is not dict:
        raise ValueError("Tool argument `env` must be an object.")
    copied: dict[str, str] = {}
    for key, item in value.items():
        if type(key) is not str:
            raise ValueError("Tool argument `env` keys must be strings.")
        key = require_clean_nonblank(key, "env key")
        _validate_command_text(key, "env key")
        if "=" in key or "\n" in key or "\r" in key:
            raise ValueError(
                "Tool argument `env key` must not contain '=', carriage returns, or newlines."
            )
        if type(item) is not str:
            raise ValueError("Tool argument `env` values must be strings.")
        _validate_command_text(item, "env value")
        if "\n" in item or "\r" in item:
            raise ValueError(
                "Tool argument `env value` must not contain carriage returns or newlines."
            )
        copied[key] = item
    return copied


def _validate_command_text(value: str, field_name: str) -> None:
    require_unicode_scalar_text(value, field_name)
    if "\0" in value:
        raise ValueError(f"Tool argument `{field_name}` must not contain NUL characters.")


@runtime_checkable
class _CommandRunnerHandle(Protocol):
    async def exec(self, command: ExecCommand, **kwargs) -> object: ...

    def resolve_cwd(self, cwd: str | None = None) -> str: ...


@runtime_checkable
class _CommandPreflightHandle(Protocol):
    def preflight_exec(self, command: ExecCommand, **kwargs) -> object: ...


def _require_runner(ctx: ToolContext) -> _CommandRunnerHandle | None:
    if ctx.runner is None:
        return None
    if not isinstance(ctx.runner, _CommandRunnerHandle):
        raise TypeError("Tool context runner must support command execution and cwd resolution.")
    return ctx.runner


def _require_runner_preflight(runner: _CommandRunnerHandle) -> _CommandPreflightHandle:
    if not isinstance(runner, _CommandPreflightHandle):
        raise TypeError("Policy-enabled command runners must support command preflight.")
    return runner


async def _run_command_preflight(
    runner: _CommandPreflightHandle,
    command: ExecCommand,
    *,
    cwd: str | None,
    env: dict[str, str] | None,
    timeout_s: int | None,
    stdin: str | None,
    output_limit_bytes: int | None,
) -> None:
    """Run one policy preflight without surrendering caller cancellation."""

    if type(runner) is InvocationRunnerHandle:
        await _run_invocation_command_preflight(
            runner,
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        return

    async def operation(
        preflight_runner: _CommandPreflightHandle = runner,
        owned_command: ExecCommand = command,
        owned_cwd: str | None = cwd,
        owned_env: dict[str, str] | None = env,
        owned_timeout_s: int | None = timeout_s,
        owned_stdin: str | None = stdin,
        owned_output_limit_bytes: int | None = output_limit_bytes,
    ) -> object:
        result = preflight_runner.preflight_exec(
            owned_command,
            cwd=owned_cwd,
            env=owned_env,
            timeout_s=owned_timeout_s,
            stdin=owned_stdin,
            output_limit_bytes=owned_output_limit_bytes,
        )
        if isawaitable(result):
            result = await result
        if result is not None:
            raise TypeError("Command runner preflight must return None.")
        return None

    pending = await_invocation_operation(operation)
    del operation
    outcome = await pending
    del pending
    failure = outcome.error
    caller_cancellation = outcome.cancellation
    del outcome
    if failure is not None:
        _clear_preflight_traceback_frames(failure)
        failure.__traceback__ = None
    del runner, command, cwd, env, timeout_s, stdin, output_limit_bytes
    if caller_cancellation is not None:
        secondary_failure = (
            runner_cancellation_failure(failure)
            if isinstance(failure, asyncio.CancelledError)
            else failure
        )
        del failure
        raise caller_cancellation from secondary_failure
    if isinstance(failure, asyncio.CancelledError):
        safe_failure = runner_execution_error(failure, adapter="unknown")
        del failure
        raise safe_failure from None
    if failure is not None:
        raise failure from None


async def _run_invocation_command_preflight(
    runner: InvocationRunnerHandle,
    command: ExecCommand,
    *,
    cwd: str | None,
    env: dict[str, str] | None,
    timeout_s: int | None,
    stdin: str | None,
    output_limit_bytes: int | None,
) -> None:
    """Preserve the invocation handle's redaction-aware cancellation boundary."""

    invocation_failure: BaseException | None = None
    result: object | None = None
    try:
        result = runner.preflight_exec(
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        if isawaitable(result):
            result = await result
        if result is not None:
            raise TypeError("Command runner preflight must return None.")
    except BaseException as error:
        invocation_failure = error
    if invocation_failure is None:
        return
    _clear_preflight_traceback_frames(invocation_failure)
    invocation_failure.__traceback__ = None
    published_failure = invocation_failure
    del runner, command, cwd, env, timeout_s, stdin, output_limit_bytes
    del invocation_failure, result
    raise published_failure


def _runner_unavailable_result(exc: RunnerUnavailableError) -> ToolResult:
    return ToolResult(
        content=str(exc),
        structured={
            "error": "runner_unavailable",
            "diagnostic": copy_json_value(exc.diagnostic, "diagnostic"),
        },
        artifacts=exc.artifacts,
        is_error=True,
    )


@dataclass(frozen=True, slots=True)
class _CommandStream:
    text: str
    encoding: str
    truncated: bool


def _cut_command_stream(stream: _CommandStream, max_bytes: int) -> _CommandStream:
    """Shorten one captured stream to ``max_bytes`` of escaped JSON text.

    Text keeps its start and end around a marker. A JSON string literal keeps
    its start, marked as a preview, so it is never mistaken for a complete one.
    """

    if json_string_body_bytes(stream.text) <= max_bytes:
        return stream
    if stream.encoding == "text":
        return _CommandStream(cut_text_to_json_bytes(stream.text, max_bytes), "text", True)
    return _CommandStream(
        prefix_within_json_bytes(stream.text, max_bytes),
        _command_output_preview_encoding("json-string", True),
        True,
    )


def _fit_command_streams(
    build: Callable[[dict[str, _CommandStream]], ToolResult],
    streams: dict[str, _CommandStream],
    max_bytes: int,
) -> ToolResult | None:
    """Cut stdout and stderr to the largest common size whose result fits ``max_bytes``."""

    low, high = 0, max(json_string_body_bytes(stream.text) for stream in streams.values())
    fitted: ToolResult | None = None
    while low <= high:
        cap = (low + high) // 2
        candidate = build({name: _cut_command_stream(s, cap) for name, s in streams.items()})
        if tool_result_fits(candidate, max_bytes):
            fitted, low = candidate, cap + 1
        else:
            high = cap - 1
    return fitted


def _require_exec_result(result: object) -> ExecResult:
    if type(result) is not ExecResult:
        raise TypeError("Runner returned invalid result type.")
    return result


def _portable_command_output(text: str) -> tuple[str, str]:
    """Encode captured text after runner redaction, before durable validation.

    JSON string syntax is unambiguous even for literal backslashes. Expansion
    is bounded by six times the captured UTF-8 bytes plus two quotes. Runners
    own capture limits and decoding; this representation does not recover bytes
    already replaced by a runner's UTF-8 decoder.
    """

    if "\0" in text or any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        return json.dumps(text, ensure_ascii=True), "json-string"
    return text, "text"


def _command_output_encoding(structured: Mapping[str, object], stream: str) -> str:
    # Older durable results contain ordinary text without encoding metadata.
    encoding = structured.get(f"{stream}_encoding", "text")
    if encoding not in ("text", "json-string", "json-string-preview"):
        raise TypeError("Runner returned invalid output encoding.")
    return str(encoding)


def _command_output_preview_encoding(encoding: str, truncated: bool) -> str:
    if truncated and encoding == "json-string":
        return "json-string-preview"
    return encoding


def _command_output_label(stream: str, encoding: str) -> str:
    if encoding == "json-string":
        return f"{stream} (JSON string)"
    if encoding == "json-string-preview":
        return f"{stream} (JSON string preview; not a complete JSON literal)"
    return stream


def _fit_timeout_to_run_time(ctx: ToolContext, timeout_s: int) -> int | ToolResult:
    """Shorten ``timeout_s`` so the runner stops the command before the run's limit does.

    Returns the timeout to use, or the refusal when too little time is left.
    """

    run_time_left = run_time_left_for_call(ctx)
    if run_time_left is None:
        return timeout_s
    fitted_timeout_s = math.floor(
        run_time_left - min(_RUN_TIME_STOP_MARGIN_SECONDS, run_time_left / 2)
    )
    if fitted_timeout_s < 1:
        return _run_time_exhausted_result(run_time_left)
    return min(timeout_s, fitted_timeout_s)


def _run_time_exhausted_result(run_time_left: float) -> ToolResult:
    """Refuse a command the run's time limit would stop before it could run."""

    return ToolResult(
        content=(
            f"Command not run: the run's time limit stops this call in "
            f"{max(run_time_left, 0.0):.1f} seconds, too little to run a command."
        ),
        structured={"error": "run_time_exhausted"},
        is_error=True,
    )


def _command_content(
    *,
    stdout: str,
    stderr: str,
    exit_code: int,
    timed_out: bool,
    cancelled: bool,
    timeout_s: int,
    stdout_truncated: bool,
    stderr_truncated: bool,
    mutation_settlement: RunnerWorkspaceMutationSettlement,
    requested_timeout_s: int,
    ended_by: CommandEndedBy | None = None,
) -> str:
    output = stdout.strip()
    error = stderr.strip()
    suffix = ""
    if stdout_truncated or stderr_truncated:
        suffix = "\n\n[output truncated]"
    # Only positively completed runner cleanup is reported as a stop.
    stop = {
        "complete": " The command was stopped.",
        "runner_quiescent": (
            " The command was stopped by removing its sandbox, so this environment "
            "cannot run more commands."
        ),
    }.get(mutation_settlement, "")
    if timed_out:
        shortened = (
            f" (shortened from {requested_timeout_s} seconds to fit the run's time limit)"
            if timeout_s < requested_timeout_s
            else ""
        )
        reason = f"Command timed out after {timeout_s} seconds{shortened}.{stop}"
        if output and error:
            return f"{reason}\n\nstdout:\n{output}\n\nstderr:\n{error}{suffix}"
        if output:
            return f"{reason}\n\nstdout:\n{output}{suffix}"
        if error:
            return f"{reason}\n\nstderr:\n{error}{suffix}"
        return f"{reason}{suffix}"
    if cancelled:
        reason = f"Command was cancelled.{stop}"
        if output and error:
            return f"{reason}\n\nstdout:\n{output}\n\nstderr:\n{error}{suffix}"
        if output:
            return f"{reason}\n\nstdout:\n{output}{suffix}"
        if error:
            return f"{reason}\n\nstderr:\n{error}{suffix}"
        return f"{reason}{suffix}"
    if exit_code != 0:
        reason = f"Command exited with code {exit_code}."
        if ended_by is not None:
            reason = f"{ended_by.sentence} {reason}"
        if output and error:
            return f"{reason}\n\nstdout:\n{output}\n\nstderr:\n{error}{suffix}"
        if output:
            return f"{reason}\n\nstdout:\n{output}{suffix}"
        if error:
            return f"{reason}\n\nstderr:\n{error}{suffix}"
        return f"{reason}{suffix}"
    if output and error:
        return f"stdout:\n{output}\n\nstderr:\n{error}{suffix}"
    if output:
        return f"{output}{suffix}"
    if error:
        return f"{error}{suffix}"
    return f"Command exited with code {exit_code}.{suffix}"
