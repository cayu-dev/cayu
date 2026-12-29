from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from cayu._exception_state import exception_state
from cayu._task_wait import CapturedAwaitableOutcome, capture_owned_task_outcome
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    canonical_durable_json_bytes,
    require_durable_nonblank,
)
from cayu._work_areas import HostFolder, WorkArea
from cayu.credentials import CredentialMode, CredentialModeInput, normalize_credential_mode
from cayu.runners._secrets import (
    merge_secret_env_values,
    normalize_runner_secret_env,
    redact_exec_result,
    resolved_secret_redactor,
    validate_secret_env_collisions,
)
from cayu.runners._subprocess import (
    SubprocessCommand,
    _local_cleanup_artifact,
    copy_runner_env,
    merge_runner_env_overrides,
    remove_runner_env,
    run_subprocess,
    validate_binary_input_stream,
    validate_binary_output_stream,
    validate_output_limit,
    validate_runner_env_remove,
    validate_stdin,
    validate_timeout,
)
from cayu.runners._supervised_command import SupervisedCommand, command_notes
from cayu.runners.base import (
    DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ExecCommand,
    ExecResult,
    Runner,
    RunnerBinaryStreamCapability,
    RunnerClosedError,
    _clean_runner_preflight,
    _clear_preflight_traceback_frames,
    _contains_runner_fatal_signal,
    attach_cancellation_artifacts,
    copy_exec_command,
    runner_workspace_mutation_settlement,
)
from cayu.vaults.base import SecretEnv, SecretRef, SecretResolver, resolve_secret_env
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.environments.admission import (
        ExecutionAdmissionCandidate,
        ExecutionCapabilityEvidence,
        ExecutionRequirements,
    )

# Non-secret operational host variables forwarded when inherit_env is False so
# commands still resolve binaries and locale without seeing arbitrary host
# secrets (API keys, tokens, cloud credentials).
SAFE_LOCAL_ENV_KEYS = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TZ",
    # Windows equivalents.
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
)


def _durable_stat_number(value: int) -> int | str:
    """A stat number as durable JSON accepts it.

    Device and inode numbers are unsigned 64-bit; some filesystems (Amazon EFS, for
    one) hand out inodes above the signed 64-bit range durable JSON allows. Those
    are kept as decimal text, and every smaller number stays an integer, so existing
    identities don't change.
    """

    return value if value <= MAX_DURABLE_JSON_INTEGER else str(value)


class LocalRunner(Runner, RunnerBinaryStreamCapability):
    """Executes local commands with cwd restricted under one root.

    This is not a sandbox. Commands still run with the permissions of the
    current OS user and can access absolute paths allowed by the OS.

    Host environment inheritance is fail-closed: by default commands see only
    a minimal operational base env (``SAFE_LOCAL_ENV_KEYS``) plus explicit
    per-call ``env``, so host secrets are not leaked into agent commands.
    Pass ``inherit_env=True`` to opt in to the full host environment.
    Declared ``secret_env`` entries are resolved through ``secret_resolver``
    at exec time and their values are redacted from captured output.
    """

    isolation = "local"

    def _execution_profile_material(self) -> dict[str, object] | None:
        """Return portable configuration when no host-local behavior is inherited."""

        # Inherited host state and arbitrary credential resolvers are executable
        # inputs whose behavior Cayu cannot reproduce across processes.
        if self.inherit_env or self.secret_env:
            return None
        # The root's absolute path says where this host keeps the files, not
        # what a command does; the files themselves are never part of the identity.
        return {
            "inherit_env": False,
            "credential_mode": self.credential_mode.value,
            "allow_raw_secret_env": self._allow_raw_secret_env,
        }

    def execution_capability_evidence(self) -> ExecutionCapabilityEvidence:
        """Declare the local-process boundary without representing it as isolation."""

        from cayu.environments.admission import (
            ExecutionCapabilityClaim,
            ExecutionCapabilityEvidence,
        )

        unsupported = {
            "untrusted_code_isolation": "local_process_isolation_unsupported",
            "real_credential_non_possession": "local_credential_boundary_unsupported",
            "deny_by_default_network": "local_network_boundary_unsupported",
            "brokered_egress": "local_network_boundary_unsupported",
            "guest_privilege_containment": "local_privilege_boundary_unsupported",
            "unprivileged_guest": "local_privilege_boundary_unsupported",
            "host_filesystem_isolation": "local_host_filesystem_boundary_unsupported",
            "read_only_host_inputs": "local_host_filesystem_boundary_unsupported",
            "reconnect": "reconnect_unsupported",
        }
        return ExecutionCapabilityEvidence(
            subject="local",
            claims=(
                ExecutionCapabilityClaim.available("confirmed_cancellation"),
                ExecutionCapabilityClaim.available("confirmed_cleanup"),
                *(
                    ExecutionCapabilityClaim.unsupported(
                        capability,
                        reason_code=reason_code,
                        remediation_code=(
                            "select_reconnectable_execution"
                            if capability == "reconnect"
                            else "select_isolated_execution"
                        ),
                    )
                    for capability, reason_code in unsupported.items()
                ),
            ),
        )

    def execution_admission_candidate(self) -> ExecutionAdmissionCandidate:
        """Expose the local runner's explicit non-isolation evidence to Cayu."""

        from cayu.environments.admission import ExecutionAdmissionCandidate

        return ExecutionAdmissionCandidate(
            candidate="local",
            evidence=self.execution_capability_evidence(),
        )

    def execution_admission_candidate_for(
        self,
        requirements: ExecutionRequirements,
    ) -> ExecutionAdmissionCandidate:
        """Observe availability in this local workload's own execution namespace."""
        from cayu.environments.admission import (
            ExecutionAdmissionCandidate,
            ExecutionCapabilityEvidence,
            ExecutionExecutableEvidence,
            ExecutionRequirements,
            ExecutionToolRequirementEvidence,
        )

        requirements = ExecutionRequirements.model_validate(
            requirements.model_dump(mode="python", warnings=False)
        )
        candidate = self.execution_admission_candidate()
        if not requirements.executable_names():
            return candidate
        assert candidate.evidence is not None
        self._ensure_exec_open()
        observed_at = datetime.now(UTC)
        root_stat = self.root.stat()
        # LocalRunner deliberately forwards these operational values even when
        # inherit_env is false. Resolve relative PATH components against the
        # workload root, not the controller process's working directory.
        search_path = os.pathsep.join(
            str(Path(entry) if Path(entry).is_absolute() else self.root / entry)
            for entry in os.environ.get("PATH", os.defpath).split(os.pathsep)
        )
        fingerprint = (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(
                    {
                        # Native capability evidence retains its own identity
                        # when composed with local executable observations.
                        "candidate_environment_fingerprint": candidate.evidence.environment_fingerprint,
                        "root": str(self.root),
                        "device": _durable_stat_number(root_stat.st_dev),
                        "inode": _durable_stat_number(root_stat.st_ino),
                        "path": search_path,
                        "platform": os.name,
                        "pathext": os.environ.get("PATHEXT"),
                    },
                    "local_execution_identity",
                )
            ).hexdigest()
        )
        probes = {probe.executable: probe for probe in requirements.executable_probes()}
        secret_search_path = any(name.upper() in {"PATH", "PATHEXT"} for name in self.secret_env)
        claims = []
        for executable in requirements.executable_names():
            probe = probes.get(executable)
            unverified = (
                probe is not None and probe.probe_arguments is not None
            ) or secret_search_path
            lookup = (
                str(self.root / executable)
                if not os.path.isabs(executable) and os.path.dirname(executable)
                else executable
            )
            found = False if unverified else shutil.which(lookup, path=search_path) is not None
            claims.append(
                ExecutionExecutableEvidence(
                    executable=executable,
                    state="unverified"
                    if unverified
                    else "live_verified"
                    if found
                    else "unavailable",
                    observed_at=observed_at if found else None,
                    valid_until=observed_at + timedelta(seconds=300) if found else None,
                    requirement_fingerprint=None if probe is None else probe.fingerprint,
                    reason_code=None
                    if found
                    else "probe_unverified"
                    if unverified
                    else "executable_unavailable",
                    remediation_code=None if found else "verify_executable",
                )
            )
        evidence = ExecutionCapabilityEvidence.model_validate(
            {
                **candidate.evidence.model_dump(mode="python", warnings=False),
                "environment_fingerprint": fingerprint,
                "tool_requirements": ExecutionToolRequirementEvidence(
                    environment_fingerprint=fingerprint,
                    executables=tuple(claims),
                ),
            }
        )
        return ExecutionAdmissionCandidate(candidate=candidate.candidate, evidence=evidence)

    async def collect_execution_admission_candidate_for(
        self,
        requirements: ExecutionRequirements,
    ) -> ExecutionAdmissionCandidate:
        return self.execution_admission_candidate_for(requirements)

    def __init__(
        self,
        root: str | Path,
        *,
        inherit_env: bool = False,
        secret_env: Sequence[SecretEnv] | Mapping[str, SecretRef] = (),
        secret_resolver: SecretResolver | None = None,
        credential_mode: CredentialModeInput = CredentialMode.RAW_ENV,
        allow_raw_secret_env: bool = True,
    ) -> None:
        if not isinstance(root, str | PathLike):
            raise TypeError("LocalRunner root must be a string or Path.")
        if not isinstance(inherit_env, bool):
            raise TypeError("LocalRunner inherit_env must be a bool.")
        root_path = Path(root).expanduser().resolve()
        if not root_path.exists():
            raise FileNotFoundError(f"Runner root does not exist: {root_path}")
        if not root_path.is_dir():
            raise NotADirectoryError(f"Runner root is not a directory: {root_path}")
        self.root = root_path
        self.inherit_env = inherit_env
        self.credential_mode = normalize_credential_mode(credential_mode)
        self._allow_raw_secret_env = allow_raw_secret_env
        case_sensitive_env = _local_environment_names_case_sensitive()
        self.secret_env, self.secret_resolver = normalize_runner_secret_env(
            secret_env,
            secret_resolver,
            credential_mode=self.credential_mode,
            allow_raw_secret_env=allow_raw_secret_env,
            case_sensitive_env_names=case_sensitive_env,
        )
        self._active_execs: set[asyncio.Task[CapturedAwaitableOutcome[ExecResult]]] = set()

    async def close(self) -> None:
        if self._closed:
            return
        active = getattr(self, "_active_execs", None)
        if not active and self._terminal_lifecycle_task is None:
            self._close_exec("runner finalization has started")
            self._closed = True
            return
        await self._settle_terminal_lifecycle(
            self._stop_active_execs,
            action="close",
            timeout_s=None,
        )

    async def _stop_active_execs(self) -> None:
        active = getattr(self, "_active_execs", None)
        if not active:
            return
        while snapshot := tuple(active):
            for task in snapshot:
                task.cancel()
            await asyncio.gather(*snapshot, return_exceptions=True)
            for task in snapshot:
                active.discard(task)
                if task.cancelled():
                    continue
                if task.exception() is not None:
                    self._poison_exec("local command cleanup could not be confirmed")
                    continue
                outcome = task.result()
                if (
                    outcome.error is not None
                    and runner_workspace_mutation_settlement(result=None, error=outcome.error)
                    == "uncertain"
                ) or (
                    outcome.result is not None
                    and runner_workspace_mutation_settlement(result=outcome.result, error=None)
                    == "uncertain"
                ):
                    self._poison_exec("local command cleanup could not be confirmed")

    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        operation = self._exec(
            command,
            output_redactor=SecretRedactor(),
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        del command, cwd, env, env_remove, timeout_s, stdin, output_limit_bytes
        return await operation

    async def exec_redacted(
        self,
        command: ExecCommand,
        *,
        redactor: SecretRedactor,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        if not isinstance(redactor, SecretRedactor):
            raise TypeError("LocalRunner redactor must be a SecretRedactor.")
        operation = self._exec(
            command,
            output_redactor=redactor,
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        del command, redactor, cwd, env, env_remove, timeout_s, stdin, output_limit_bytes
        return await operation

    async def exec_stream(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
        stdout_limit_bytes: int | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        if stdin is None and stdout is None:
            raise ValueError("LocalRunner exec_stream requires binary stdin or stdout.")
        operation = self._exec(
            command,
            output_redactor=SecretRedactor(),
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=None,
            output_limit_bytes=output_limit_bytes,
            stdin_stream=stdin,
            stdout_stream=stdout,
            stdout_limit_bytes=stdout_limit_bytes,
        )
        del command, cwd, env, env_remove, timeout_s, stdin, stdout, output_limit_bytes
        return await operation

    @_clean_runner_preflight
    def preflight_exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> None:
        """Validate Local's complete environment ownership contract."""

        prepared = self._prepare_exec_request(
            command,
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        del prepared

    def _prepare_exec_request(
        self,
        command: ExecCommand,
        *,
        cwd: str | None,
        env: dict[str, str] | None,
        env_remove: tuple[str, ...],
        timeout_s: int | None,
        stdin: str | None,
        output_limit_bytes: int | None,
    ) -> tuple[
        SubprocessCommand,
        str,
        dict[str, str],
        tuple[str, ...],
        dict[str, SecretRef],
        SecretResolver | None,
        int | None,
        str | None,
        int | None,
        bool,
    ]:
        """Own one complete Local request before secret-state consultation."""

        if type(command) is not ExecCommand:
            raise TypeError("LocalRunner command must be an ExecCommand.")
        self._ensure_exec_open()
        case_sensitive_env = _local_environment_names_case_sensitive()
        working_dir = self.resolve_cwd(cwd)
        environment = copy_runner_env(
            env,
            inherit_env=self.inherit_env,
            case_sensitive=case_sensitive_env,
        )
        validated_env_remove = validate_runner_env_remove(env_remove)
        timeout = validate_timeout(timeout_s)
        standard_input = validate_stdin(stdin)
        output_limit = validate_output_limit(output_limit_bytes)
        subprocess_command = _subprocess_command(command)
        if not self.inherit_env:
            safe_host_env = copy_runner_env(
                _safe_host_env(),
                inherit_env=False,
                case_sensitive=case_sensitive_env,
            )
            environment = merge_runner_env_overrides(
                safe_host_env,
                environment,
                case_sensitive=case_sensitive_env,
            )
        declared_secret_env, secret_resolver = normalize_runner_secret_env(
            self.secret_env,
            self.secret_resolver,
            credential_mode=self.credential_mode,
            allow_raw_secret_env=self._allow_raw_secret_env,
            case_sensitive_env_names=case_sensitive_env,
        )
        validate_secret_env_collisions(
            environment,
            declared_secret_env,
            case_sensitive=case_sensitive_env,
        )
        return (
            subprocess_command,
            working_dir,
            environment,
            validated_env_remove,
            declared_secret_env,
            secret_resolver,
            timeout,
            standard_input,
            output_limit,
            case_sensitive_env,
        )

    async def _exec(
        self,
        command: ExecCommand,
        *,
        output_redactor: SecretRedactor,
        cwd: str | None,
        env: dict[str, str] | None,
        env_remove: tuple[str, ...],
        timeout_s: int | None,
        stdin: str | None,
        output_limit_bytes: int | None,
        stdin_stream: BinaryIO | None = None,
        stdout_stream: BinaryIO | None = None,
        stdout_limit_bytes: int | None = None,
    ) -> ExecResult:
        binary_input = validate_binary_input_stream(stdin_stream)
        binary_output = validate_binary_output_stream(stdout_stream)
        if binary_input is not None and stdin is not None:
            raise ValueError("LocalRunner accepts either text stdin or binary stdin, not both.")
        if binary_output is None and stdout_limit_bytes is not None:
            raise ValueError("LocalRunner stdout_limit_bytes requires binary stdout.")
        if stdout_limit_bytes is not None:
            validate_output_limit(stdout_limit_bytes)
        try:
            (
                subprocess_command,
                working_dir,
                environment,
                validated_env_remove,
                declared_secret_env,
                secret_resolver,
                timeout,
                standard_input,
                output_limit,
                case_sensitive_env,
            ) = self._prepare_exec_request(
                command,
                cwd=cwd,
                env=env,
                env_remove=env_remove,
                timeout_s=timeout_s,
                stdin=stdin,
                output_limit_bytes=output_limit_bytes,
            )
        except BaseException as error:
            _clear_preflight_traceback_frames(error)
            if isinstance(error, RunnerClosedError):
                attach_cancellation_artifacts(error, [_local_cleanup_artifact(True)])
            subprocess_command = None
            working_dir = ""
            environment = {}
            validated_env_remove = ()
            declared_secret_env = {}
            secret_resolver = None
            standard_input = None
            cwd = None
            env = None
            env_remove = ()
            stdin = None
            del output_redactor
            raise
        finally:
            del command
        env = None
        stdin = None
        resolved_secrets = (
            await resolve_secret_env(declared_secret_env, secret_resolver)
            if declared_secret_env and secret_resolver is not None
            else {}
        )
        try:
            self._ensure_exec_open()
        except RunnerClosedError as closed_error:
            environment = {}
            resolved_secrets = {}
            attach_cancellation_artifacts(closed_error, [_local_cleanup_artifact(True)])
            raise
        environment = merge_secret_env_values(environment, resolved_secrets)
        environment = remove_runner_env(
            environment,
            validated_env_remove,
            case_sensitive=case_sensitive_env,
        )
        invocation_redactor = resolved_secret_redactor(resolved_secrets).merged_with(
            output_redactor
        )
        notes = command_notes.get()
        supervised = (
            None
            if notes is None
            else SupervisedCommand(
                subprocess_command.argv or ["/bin/sh", "-c", subprocess_command.shell or ""],
                environment,
                notes,
            )
        )
        subprocess_run = run_subprocess(
            subprocess_command,
            supervised=supervised,
            cwd=working_dir,
            env=environment,
            timeout_s=timeout,
            stdin=standard_input,
            stdin_stream=binary_input,
            stdout_stream=binary_output,
            stdout_limit_bytes=stdout_limit_bytes,
            output_limit_bytes=output_limit,
            output_redactor=invocation_redactor,
            report_cleanup=True,
        )
        # Transfer the raw environment into the subprocess coroutine before
        # crossing an await; this frame must not retain it on cancellation.
        environment = {}

        async def _run_tracked() -> ExecResult:
            with nullcontext() if supervised is None else supervised:
                try:
                    self._ensure_exec_open()
                except RunnerClosedError as error:
                    subprocess_run.close()
                    attach_cancellation_artifacts(error, [_local_cleanup_artifact(True)])
                    raise
                return await subprocess_run

        def _finish_exec_task(
            task: asyncio.Task[CapturedAwaitableOutcome[ExecResult]],
        ) -> None:
            self._active_execs.discard(task)
            if task.cancelled():
                subprocess_run.close()
                if supervised is not None:
                    supervised.__exit__(None, None, None)

        try:
            exec_task = asyncio.create_task(capture_owned_task_outcome(_run_tracked))
        except BaseException:
            subprocess_run.close()
            if supervised is not None:
                supervised.__exit__(None, None, None)
            raise
        self._active_execs.add(exec_task)
        exec_task.add_done_callback(_finish_exec_task)
        caller_cancellation: asyncio.CancelledError | None = None
        try:
            while not exec_task.done():
                try:
                    await asyncio.wait((exec_task,))
                except asyncio.CancelledError as exc:
                    if caller_cancellation is None:
                        caller_cancellation = exc
                    exec_task.cancel()
        finally:
            if not exec_task.done():
                exec_task.cancel()
            else:
                _finish_exec_task(exec_task)

        outcome: CapturedAwaitableOutcome[ExecResult] | None = (
            None if exec_task.cancelled() else exec_task.result()
        )
        if caller_cancellation is not None:
            resolved_secrets = {}
            child_error = None if outcome is None else outcome.error
            if child_error is not None and _contains_runner_fatal_signal(child_error):
                raise child_error
            if outcome is None:
                artifacts: object = [_local_cleanup_artifact(True)]
            elif child_error is not None:
                artifacts = exception_state(child_error, "artifacts")
            else:
                assert outcome.result is not None
                completed_settlement = runner_workspace_mutation_settlement(
                    result=outcome.result, error=None
                )
                if completed_settlement == "uncertain":
                    self._close_exec("local command cleanup could not be confirmed")
                artifacts = outcome.result.artifacts or (
                    [_local_cleanup_artifact(True)] if completed_settlement == "complete" else None
                )
            if isinstance(artifacts, list):
                attach_cancellation_artifacts(
                    caller_cancellation, cast("list[dict[str, Any]]", artifacts)
                )
            if (
                runner_workspace_mutation_settlement(result=None, error=caller_cancellation)
                == "uncertain"
            ):
                if self._closing or self._closed:
                    self._poison_exec("local command cleanup could not be confirmed")
                else:
                    self._close_exec("local command cleanup could not be confirmed")
            if child_error is not None:
                if not isinstance(child_error, asyncio.CancelledError):
                    raise caller_cancellation from child_error
                if child_error.__cause__ is not None and caller_cancellation.__cause__ is None:
                    raise caller_cancellation from child_error.__cause__
            raise caller_cancellation

        if outcome is None:
            resolved_secrets = {}
            if self._closing or self._closed:
                closed_error = RunnerClosedError("LocalRunner is closed.")
                attach_cancellation_artifacts(closed_error, [_local_cleanup_artifact(True)])
                raise closed_error
            cancelled_error = asyncio.CancelledError()
            attach_cancellation_artifacts(cancelled_error, [_local_cleanup_artifact(True)])
            raise cancelled_error

        if outcome.error is not None:
            resolved_secrets = {}
            child_error = outcome.error
            if isinstance(child_error, asyncio.CancelledError) and (self._closing or self._closed):
                artifacts = exception_state(child_error, "artifacts")
                if (
                    runner_workspace_mutation_settlement(result=None, error=child_error)
                    == "uncertain"
                ):
                    self._poison_exec("local command cleanup could not be confirmed")
                closed_error = RunnerClosedError("LocalRunner is closed.")
                if isinstance(artifacts, list):
                    attach_cancellation_artifacts(
                        closed_error, cast("list[dict[str, Any]]", artifacts)
                    )
                raise closed_error
            if runner_workspace_mutation_settlement(result=None, error=child_error) == "uncertain":
                self._close_exec("local command cleanup could not be confirmed")
            raise child_error

        assert outcome.result is not None
        result = outcome.result
        if runner_workspace_mutation_settlement(result=result, error=None) == "uncertain":
            self._close_exec("local command cleanup could not be confirmed")
        return redact_exec_result(result, resolved_secrets)

    def _work_areas(self) -> tuple[WorkArea, ...]:
        return (HostFolder(self.root),)

    def resolve_cwd(self, cwd: str | None = None) -> str:
        root_value = require_durable_nonblank(os.fspath(self.root), "root")
        root = Path(root_value)
        if not root.is_absolute():
            raise ValueError("LocalRunner root must be an absolute path.")
        root = root.resolve()
        if not root.exists():
            raise FileNotFoundError(f"Runner root does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Runner root is not a directory: {root}")
        if cwd is None:
            return str(root)
        cwd = require_durable_nonblank(cwd, "cwd")
        candidate = Path(cwd)
        if candidate.is_absolute():
            resolved = candidate.resolve()
            outside_message = "Runner cwd is outside the runner root."
        else:
            resolved = (root / candidate).resolve()
            outside_message = "Runner cwd escapes the runner root."
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(outside_message) from exc
        if not resolved.exists():
            raise FileNotFoundError(f"Runner cwd does not exist: {cwd}")
        if not resolved.is_dir():
            raise NotADirectoryError(f"Runner cwd is not a directory: {cwd}")
        return str(resolved)


def _safe_host_env() -> dict[str, str]:
    return {key: os.environ[key] for key in SAFE_LOCAL_ENV_KEYS if key in os.environ}


def _local_environment_names_case_sensitive() -> bool:
    return os.name != "nt"


def _subprocess_command(command: ExecCommand) -> SubprocessCommand:
    try:
        owned_command = copy_exec_command(command)
    finally:
        del command
    if owned_command.kind == "process":
        if owned_command.argv is None:
            raise ValueError("Process commands require argv.")
        return SubprocessCommand(argv=owned_command.argv)
    if owned_command.shell is None:
        raise ValueError("Shell commands require a script.")
    return SubprocessCommand(shell=owned_command.shell)
