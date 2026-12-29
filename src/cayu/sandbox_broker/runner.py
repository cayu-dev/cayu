"""Run commands and file operations in a brokered sandbox through the broker's API."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import posixpath
import re
import secrets
import tarfile
import tempfile
import zlib
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any, BinaryIO, Protocol, TypeVar, cast

from cayu._task_wait import run_thread_to_completion
from cayu._validation import canonical_durable_json_bytes, require_clean_nonblank
from cayu.environments._dependency_install import CodingDependencyInstaller
from cayu.environments.admission import (
    ExecutionAdmissionCandidate,
    ExecutionCapabilityClaim,
    ExecutionCapabilityEvidence,
    ExecutionExecutableEvidence,
    ExecutionToolRequirementEvidence,
)
from cayu.environments.bindings import _SYNC_GIT_MODE_TAR_OWNER as SYNC_GIT_MODE_TAR_OWNER
from cayu.runners._admission_probes import EXECUTABLE_AVAILABILITY_SCRIPT
from cayu.runners._cleanup import _cleanup_artifact
from cayu.runners._subprocess import (
    copy_runner_env,
    remove_runner_env,
    validate_output_limit,
    validate_stdin,
    validate_timeout,
)
from cayu.runners.base import (
    DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ExecCommand,
    ExecResult,
    Runner,
    RunnerClosedError,
    RunnerCommandRecord,
    RunnerExecutionAdmissionObserver,
    RunnerInteractiveProcess,
    RunnerInteractiveProcessCapability,
    RunnerSystemExecutionMode,
    attach_cancellation_artifacts,
    copy_exec_command,
)
from cayu.sandbox_broker.client import (
    _BUSY_RETRY_PAUSES,
    _BUSY_RETRY_SECONDS,
    _HANDOVER_WAIT_SECONDS,
    JSON_OUTPUT_EXPANSION,
    MAX_ARCHIVE_PATHS,
    MAX_COMMAND_ARGUMENT_BYTES,
    MAX_COMMAND_OUTPUT_BYTES,
    MAX_COMMAND_STDIN_BYTES,
    MAX_STDIO_CHUNK_BYTES,
    MAX_WAIT_SECONDS,
    MIN_COMMAND_OUTPUT_BYTES,
    SandboxArchiveTooLargeError,
    SandboxBrokerClient,
    SandboxBrokerError,
    SandboxBrokerRefusedError,
    SandboxBrokerUnavailableError,
    SandboxBusyError,
    SandboxCommand,
    SandboxCopy,
    SandboxCopyFailedError,
    SandboxGuarantees,
    SandboxHandoverError,
    SandboxLeaseLostError,
    SandboxNotFoundError,
    SandboxNotReadyError,
    SandboxRecord,
    SandboxStagedCopies,
    _CopyInDispatch,
    validate_command_id,
    validate_command_shape,
)
from cayu.sandbox_broker.lease import SandboxLeaseKeeper
from cayu.workspaces import RunnerWorkspace
from cayu.workspaces._tar import tar_archive_size_bound
from cayu.workspaces.base import TarStreamReadResult

__all__ = [
    "BROKERED_SANDBOX_CANDIDATE",
    "BrokeredSandboxRunner",
    "BrokeredSandboxWorkspace",
    "sandbox_capability_claims",
]

_T = TypeVar("_T")
BROKERED_SANDBOX_ROOT = "/workspace"
#: Admission candidate and evidence subject for brokered sandboxes.
BROKERED_SANDBOX_CANDIDATE = "cayu-cloud-sandbox"
_START_RECOVERY_SECONDS = 120.0
_POLL_RECOVERY_GRACE_SECONDS = 120.0
#: How long an abandoned command's stop is confirmed for, counted once its start has
#: answered. A request still in flight at the end may finish (it is bounded by the
#: client's request timeout), and a cancel that answers late gets one confirming read.
_CANCEL_SETTLE_SECONDS = 30.0
# How often a retained sandbox is looked up while waiting for it to be destroyed,
# and how long past its lease an unanswered lookup still waits for the broker.
_DESTROYED_POLL_SECONDS = 30.0
_LAPSE_CLOCK_GRACE_SECONDS = 300.0
_DEFAULT_TIMEOUT_SECONDS = 300
# A command without a timeout runs until this long before the sandbox's end of
# life by the Agent's clock. The broker checks the timeout against its own,
# later and possibly skewed, clock and refuses one past the remaining lifetime.
_LIFETIME_CLOCK_MARGIN_SECONDS = 60
#: What a command stopped by a handover adds to its stderr. Taking a sandbox over stops
#: every command the earlier broker started, so the command no longer runs.
_HANDOVER_NOTICE = (
    "The broker serving this sandbox changed while the command ran, and the command was "
    "stopped. It may have run, partly or fully: check its effects before running it again."
)
# How the broker refuses a timeout past the sandbox's remaining lifetime.
_REMAINING_LIFETIME_REFUSAL = re.compile(r"remaining lifetime \((\d+) seconds\)")
_ADMISSION_PROBE_TIMEOUT_SECONDS = 10
_SHA256_IDENTITY = re.compile(r"sha256:[0-9a-f]{64}\Z")
#: What a staged copy of one file may take beyond the file: its tar headers and padding.
STAGED_FILE_OVERHEAD_BYTES = 64 * 1024


def sandbox_capability_claims(
    guarantees: SandboxGuarantees | None,
    *,
    egress_mode: str,
    declared: bool,
) -> tuple[ExecutionCapabilityClaim, ...]:
    """Map Cloud's sandbox guarantees onto Runtime execution capabilities.

    ``declared`` builds pre-create claims from the configuration; otherwise a
    capability is ``available`` only when the sandbox record carries the
    guarantee items of one of its backings, and ``unsupported`` when it doesn't.

    ``host_filesystem_isolation`` is backed by ``own_kernel`` (guarantees
    version 3: a virtual machine or a user-space kernel such as gVisor) or by
    ``untrusted_code_isolation``, which a version 2 virtual machine record
    carries without ``own_kernel``. ``untrusted_code_isolation`` is backed only
    by its own item, which Cloud sets only on a virtual machine.

    ``deny_by_default_network`` follows the record's egress guarantee:

    - from guarantees version 2 on, the ``egress_deny_by_default`` item (with
      ``egress_only_via_broker``) backs it. Cloud sets that item on ``none``
      sandboxes, which have no path out, and on ``allowlist`` sandboxes, which
      reach only their listed hosts through Cloud's logging proxy with no
      credential added;
    - a version 1 record backs it only for ``egress_mode="none"``, with
      ``egress_only_via_broker``, so an ``allowlist`` record without the
      version 2 item fails closed.

    ``public_web`` reaches the open internet through a proxy that logs but
    denies nothing, so it never backs ``deny_by_default_network``, whatever
    its record says. Pre-create (``declared``) claims declare it for ``none``
    and ``allowlist``; the record must then prove it. No record backs
    ``brokered_egress``, which needs a Runtime policy broker in the network
    path, nor ``deny_by_default_network`` for ``agent_broker`` egress, whose
    denials are the Agent's own broker's: ``CloudAgentBrokerEgressAdapter``
    claims both from that broker and its own preflight, never from the record.
    """

    items = set() if guarantees is None or guarantees.version < 1 else set(guarantees.items)
    # Each capability's alternative backings; the record must carry every item of one.
    backing: dict[str, tuple[tuple[str, ...], ...]] = {
        "untrusted_code_isolation": (("untrusted_code_isolation",),),
        "host_filesystem_isolation": (("own_kernel",), ("untrusted_code_isolation",)),
        "real_credential_non_possession": (("no_provider_credentials",),),
        "guest_privilege_containment": (("unprivileged_commands",),),
        "unprivileged_guest": (("unprivileged_commands",),),
    }
    if egress_mode != "public_web":
        if declared:
            if egress_mode in ("none", "allowlist"):
                backing["deny_by_default_network"] = ((),)
        elif guarantees is not None and guarantees.version >= 2:
            backing["deny_by_default_network"] = (
                ("egress_only_via_broker", "egress_deny_by_default"),
            )
        elif egress_mode == "none":
            backing["deny_by_default_network"] = (("egress_only_via_broker",),)
    claims: list[ExecutionCapabilityClaim] = []
    for capability, alternatives in backing.items():
        if declared:
            claims.append(ExecutionCapabilityClaim.declared(capability))
        elif any(items.issuperset(required) for required in alternatives):
            claims.append(ExecutionCapabilityClaim.available(capability))
        else:
            claims.append(
                ExecutionCapabilityClaim.unsupported(
                    capability,
                    reason_code="sandbox_guarantee_missing",
                    remediation_code="select_guaranteed_sandbox",
                )
            )
    if egress_mode == "public_web":
        claims.append(
            ExecutionCapabilityClaim.unsupported(
                "deny_by_default_network",
                reason_code="sandbox_egress_public_web",
                remediation_code="select_no_egress",
            )
        )
    elif "deny_by_default_network" not in backing:
        # An allowlist (or a mode this Runtime doesn't know) on a record without
        # the version 2 egress item: nothing proves the network is denied.
        claims.append(
            ExecutionCapabilityClaim.unsupported(
                "deny_by_default_network",
                reason_code="sandbox_guarantee_missing",
                remediation_code="select_guaranteed_sandbox",
            )
        )
    claims.append(
        ExecutionCapabilityClaim.unsupported(
            "brokered_egress",
            reason_code="sandbox_egress_unbrokered",
            remediation_code="select_brokered_egress",
        )
    )
    # Cancellation is confirmed by the broker or the sandbox is destroyed, and
    # destroy is the cleanup; neither depends on a guarantee item.
    for capability in ("confirmed_cancellation", "confirmed_cleanup"):
        claims.append(
            ExecutionCapabilityClaim.declared(capability)
            if declared
            else ExecutionCapabilityClaim.available(capability)
        )
    claims.append(
        ExecutionCapabilityClaim.unsupported(
            "reconnect",
            reason_code="reconnect_unsupported",
            remediation_code="select_reconnectable_execution",
        )
    )
    return tuple(claims)


class BrokeredSandboxRunner(Runner):
    """A ``Runner`` over one brokered sandbox, operated only through the broker API.

    Each command starts under a fresh ``command_id`` and is polled until it
    finishes, so its length is bounded only by its timeout and the sandbox's
    lifetime (a command without a timeout may run until a minute before the
    sandbox's maximum lifetime, by the Agent's clock; a broker that names a
    shorter remaining lifetime when it refuses the timeout is asked once more
    with that number). A dropped connection is recovered by replaying the same id,
    which the broker never runs twice. A command cancelled by its caller is
    cancelled in the sandbox; only if the broker can't confirm it stopped is
    the runner's exec path closed for good. ``exec(command_id=...)`` names the
    command, to come back to it: see ``exec``. Bounds that can't be met (stdin
    over 1 MiB, argv over 256 KiB, env over 1,000 variables or 256 KiB) are
    refused, and output is captured up to 2 MiB per stream as the broker
    encodes it in JSON (fewer raw bytes when the output is full of control characters or
    non-ASCII text). Each argv argument and each env ``NAME=value`` is limited
    to 131,071 bytes. The broker takes no empty or blank argv argument, so one is
    refused before the command is sent; pass it inside ``ExecCommand.bash``.

    ``close`` stops lease renewal and destroys the sandbox. If the destroy call
    fails, the sandbox is no longer renewed and the broker destroys it when its
    lease lapses; ``close`` can be retried.

    ``toolchain_profile_fingerprint`` and ``toolchain_executables`` bind the
    runner to one coding toolchain profile: its admission evidence then names
    that profile and carries live probes of those executables, which
    ``refresh_execution_admission`` renews in this exact sandbox. Command
    tools holding the same profile admit the runner through that evidence.
    """

    isolation = BROKERED_SANDBOX_CANDIDATE
    default_cwd = BROKERED_SANDBOX_ROOT
    system_execution_mode: RunnerSystemExecutionMode = "shared"
    max_exec_output_bytes = MAX_COMMAND_OUTPUT_BYTES
    max_exec_stdin_bytes = MAX_COMMAND_STDIN_BYTES

    def __init__(
        self,
        client: SandboxBrokerClient,
        sandbox: SandboxRecord,
        *,
        lease_keeper: SandboxLeaseKeeper | None = None,
        destroy_on_close: bool = True,
        poll_wait_seconds: int = MAX_WAIT_SECONDS,
        toolchain_profile_fingerprint: str | None = None,
        toolchain_executables: Sequence[str] = (),
        env_overlay: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(client, SandboxBrokerClient):
            raise TypeError("BrokeredSandboxRunner requires a SandboxBrokerClient.")
        if not isinstance(sandbox, SandboxRecord):
            raise TypeError("BrokeredSandboxRunner requires the sandbox's SandboxRecord.")
        if sandbox.status != "ready":
            raise ValueError("BrokeredSandboxRunner requires a ready sandbox.")
        if lease_keeper is not None and lease_keeper.sandbox_id != sandbox.id:
            raise ValueError("The lease keeper belongs to a different sandbox.")
        if type(destroy_on_close) is not bool:
            raise TypeError("destroy_on_close must be a bool.")
        if type(poll_wait_seconds) is not int or not 0 <= poll_wait_seconds <= MAX_WAIT_SECONDS:
            raise ValueError(f"poll_wait_seconds must be from 0 to {MAX_WAIT_SECONDS}.")
        if toolchain_profile_fingerprint is not None and (
            type(toolchain_profile_fingerprint) is not str
            or _SHA256_IDENTITY.fullmatch(toolchain_profile_fingerprint) is None
        ):
            raise ValueError("toolchain_profile_fingerprint must be a lowercase SHA-256 identity.")
        executables = tuple(toolchain_executables)
        if executables and toolchain_profile_fingerprint is None:
            raise ValueError("toolchain_executables require toolchain_profile_fingerprint.")
        if any(type(item) is not str or not item for item in executables):
            raise ValueError("toolchain_executables must be nonempty strings.")
        self._client = client
        self.sandbox = sandbox
        # Added to every command's environment, over the caller's own values.
        self._env_overlay = copy_runner_env(dict(env_overlay or {}), inherit_env=False)
        self.lease_keeper = lease_keeper
        self.destroy_on_close = destroy_on_close
        self.poll_wait_seconds = poll_wait_seconds
        self.toolchain_profile_fingerprint = toolchain_profile_fingerprint
        #: What this sandbox has installed for a ``repository_locks`` toolchain
        #: profile, set by the factory; None for every other session.
        self.dependency_installer: CodingDependencyInstaller | None = None
        self.toolchain_executables = tuple(sorted(set(executables)))
        self._toolchain_evidence: tuple[ExecutionExecutableEvidence, ...] = ()
        self._toolchain_refresh_lock = asyncio.Lock()
        self._destroyed = False
        # Abandoned commands whose stop the broker hasn't confirmed yet.
        self._cancellations_settling = 0
        # Starts not answered yet, in the order they were asked. After a busy answer they line
        # up: only the first asks the broker again.
        self._starts: list[asyncio.Event] = []
        self._starts_lined_up = 0
        # Callers waiting for each of this runner's commands (not interactive ones), and when
        # the last of them ended: each command gives its place in the sandbox back.
        self._running: Counter[str] = Counter()
        self._command_ended_at = 0.0
        self._command_ended = asyncio.Event()

    @property
    def sandbox_id(self) -> str:
        return self.sandbox.id

    @property
    def broker(self) -> SandboxBrokerClient:
        return self._client

    @property
    def resource_key(self) -> tuple[object, ...]:
        settings = self._client.settings
        return (
            BROKERED_SANDBOX_CANDIDATE,
            settings.api_url,
            settings.application_id,
            self.sandbox.id,
        )

    def output_secret_values_present(self) -> bool:
        # Cayu places nothing secret in a brokered sandbox's environment beyond
        # an overlay its owner gave the runner.
        return bool(self._env_overlay)

    def _command_env(
        self, env: dict[str, str] | None, env_remove: tuple[str, ...] = ()
    ) -> dict[str, str]:
        environment = remove_runner_env(copy_runner_env(env, inherit_env=False), env_remove)
        environment.update(self._env_overlay)
        return environment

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
        super().preflight_exec(
            command,
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        owned = copy_exec_command(command)
        environment = self._command_env(env, env_remove)
        validate_command_shape(_argv(owned), environment, validate_stdin(stdin))
        self._timeout_seconds(validate_timeout(timeout_s))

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
        command_id: str | None = None,
    ) -> ExecResult:
        """Run ``command`` and return its result.

        ``command_id`` names it in the sandbox, so that a process that lost its place can
        come back: the same id with the same command waits for the first run and returns its
        result, from this runner or a new one over the same sandbox, and never runs it again.
        The same command means the same argv, ``cwd``, environment, ``stdin`` and
        ``timeout_s``, which it therefore needs; another one under a used id is refused
        (``SandboxBrokerRefusedError``, code ``command_id_conflict``). So is one whose
        ``output_limit_bytes`` asks the broker for another limit; where two limits ask for
        the same, each caller's own cuts what it gets back.
        A command a handover stopped stays stopped: run it again under another id.

        Cancelling the caller of a named command, or failing to reach the broker about it,
        leaves it running: it ends at its own timeout or with the sandbox. Without
        ``command_id`` a cancelled command is stopped in the sandbox.
        """

        self._ensure_exec_open()
        if command_id is not None:
            validate_command_id(command_id)
            if timeout_s is None:
                raise ValueError("A command with a command_id needs a timeout_s.")
        owned = copy_exec_command(command)
        working_dir = self.resolve_cwd(cwd)
        environment = self._command_env(env, env_remove)
        standard_input = validate_stdin(stdin)
        argv = _argv(owned)
        validate_command_shape(argv, environment, standard_input)
        timeout = validate_timeout(timeout_s)
        # A named command may have started already, when more of the lifetime was left. The
        # broker checks the timeout of one it doesn't know.
        named = command_id is not None and timeout is not None
        timeout_seconds = timeout if named else self._timeout_seconds(timeout)
        limit = validate_output_limit(output_limit_bytes)
        requested_limit = MAX_COMMAND_OUTPUT_BYTES if limit is None else limit
        # The broker measures each stream as encoded in its JSON response, where
        # a byte can take up to six; ask for enough to return the caller's raw
        # limit, then cut to it here.
        broker_limit = min(
            MAX_COMMAND_OUTPUT_BYTES,
            max(MIN_COMMAND_OUTPUT_BYTES, requested_limit * JSON_OUTPUT_EXPANSION),
        )
        relative_cwd = posixpath.relpath(working_dir, BROKERED_SANDBOX_ROOT)
        self._require_lease()
        if command_id is None:
            command_id = f"cayu-{secrets.token_hex(16)}"
        dispatch = _Dispatch(named=named, default_timeout=timeout is None)
        try:
            finished = await self._run(
                command_id,
                argv,
                dispatch,
                cwd=None if relative_cwd == "." else relative_cwd,
                env=environment,
                timeout_seconds=timeout_seconds,
                stdin=standard_input,
                output_limit_bytes=broker_limit,
            )
        except asyncio.CancelledError as cancellation:
            if named:
                dispatch.release()
                raise
            settled = await self._settle_cancelled(command_id, dispatch)
            attach_cancellation_artifacts(
                cancellation, [_kill_receipt("completed" if settled else "failed")]
            )
            raise
        except (SandboxNotReadyError, SandboxNotFoundError) as error:
            raise self._lease_lost(error) from None
        handed_over = _stopped_by_handover(finished)
        if finished.status == "failed" and not handed_over:
            raise self._lease_lost(None, command=finished)
        stdout, stdout_cut = _bounded_text(finished.stdout, requested_limit)
        stderr, stderr_cut = _bounded_text(
            _with_handover_notice(finished.stderr) if handed_over else finished.stderr,
            requested_limit,
        )
        # The sandbox is still there: a handover stops the command and the runner goes on.
        killed = handed_over or finished.status in {"timed_out", "cancelled"}
        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=finished.exit_code if finished.exit_code is not None else -1,
            timed_out=finished.status == "timed_out",
            cancelled=handed_over or finished.status == "cancelled",
            # The broker reports these only once every process in the command's
            # group has stopped, which is the settlement workspace fencing needs.
            artifacts=[_kill_receipt("completed")] if killed else [],
            stdout_truncated=finished.stdout_truncated or stdout_cut,
            stderr_truncated=finished.stderr_truncated or stderr_cut,
            ended_by=finished.ended_by,
            runner_command=RunnerCommandRecord(
                id=command_id,
                accepted_at=finished.started_at,
                started_at=finished.dispatched_at,
                finished_at=finished.finished_at,
            ),
        )

    @property
    def staged_copies(self) -> SandboxStagedCopies | None:
        """What the sandbox offers for staged copies, or None when no files can be copied."""

        return self.sandbox.staged_copies

    def _admit_copy(self) -> None:
        self._ensure_exec_open()
        self._require_lease()

    async def copy_in(
        self,
        source: bytes | BinaryIO,
        *,
        size: int | None = None,
        sha256: str | None = None,
        path: str | None = None,
    ) -> SandboxCopy:
        """Extract a tar under ``/workspace/<path>``; see ``SandboxBrokerClient.copy_in``.

        ``source`` is bytes or a binary stream of any size the sandbox's staged copies take.
        Only a stream that can't seek needs its ``size`` and ``sha256``.
        """

        self._admit_copy()
        dispatch = _CopyInDispatch()
        try:
            return await self._client.copy_in(
                self.sandbox.id,
                source,
                size=size,
                sha256=sha256,
                path=path,
                _dispatch=dispatch,
                _admit=self._admit_copy,
            )
        except (SandboxNotReadyError, SandboxNotFoundError) as error:
            raise self._lease_lost(error) from None
        except SandboxCopyFailedError as error:
            if error.code == "sandbox_not_ready":
                raise self._lease_lost(error) from None
            raise
        finally:
            if dispatch.mutation_possible and not dispatch.settled:
                self._poison_exec("the broker did not confirm staged workspace extraction stopped")

    async def copy_out(
        self,
        sink: BinaryIO,
        *,
        max_bytes: int | None = None,
        paths: Sequence[str] = (),
        excludes: Sequence[str] = (),
        copy_id: str | None = None,
    ) -> SandboxCopy:
        """Write a tar of ``paths`` to ``sink``; see ``SandboxBrokerClient.copy_out``.

        Without ``max_bytes`` the tar may be as large as the sandbox's staged copies take.
        """

        self._admit_copy()
        if max_bytes is None and self.staged_copies is not None:
            max_bytes = self.staged_copies.max_bytes
        try:
            return await self._client.copy_out(
                self.sandbox.id,
                sink,
                max_bytes=max_bytes,
                paths=paths,
                excludes=excludes,
                copy_id=copy_id,
                _admit=self._admit_copy,
            )
        except (SandboxNotReadyError, SandboxNotFoundError) as error:
            raise self._lease_lost(error) from None
        except SandboxCopyFailedError as error:
            if error.code == "sandbox_not_ready":
                raise self._lease_lost(error) from None
            raise

    async def refresh(self) -> SandboxRecord:
        self.sandbox = await self._client.get(self.sandbox.id)
        return self.sandbox

    def interactive_process_capability(self) -> RunnerInteractiveProcessCapability | None:
        """Interactive commands through the broker, each stopped with its whole process tree.

        The broker runs each one in its own PID namespace and reports it ended only
        once every process in it has exited, so ``runner_agent_launch`` can run a
        vendor CLI here. Stdio crosses the broker as offset-addressed requests.
        ``None`` unless the sandbox record says the broker runs interactive
        commands (``interactive_commands``); a broker that doesn't refuses them.
        """

        if not self.sandbox.interactive_commands:
            return None
        return _BrokeredInteractiveProcessCapability(self)

    # Admission --------------------------------------------------------------

    def execution_admission_candidate(self) -> ExecutionAdmissionCandidate:
        return _admission_candidate(self, self._toolchain_evidence)

    async def refresh_execution_admission(self) -> None:
        """Probe the bound toolchain's executables again in this exact sandbox."""

        if not self.toolchain_executables:
            return
        from cayu.environments.admission import ExecutionRequirements

        async with self._toolchain_refresh_lock:
            observer = _BrokeredAdmissionObserver(
                self,
                ExecutionRequirements.trusted(required_executables=self.toolchain_executables),
            )
            candidate = await observer.collect()
            tool_requirements = candidate.evidence.tool_requirements
            self._toolchain_evidence = (
                () if tool_requirements is None else tool_requirements.executables
            )

    async def collect_execution_admission_candidate(self) -> ExecutionAdmissionCandidate:
        await self.refresh_execution_admission()
        return self.execution_admission_candidate()

    def execution_admission_observer(self, requirements):
        if not requirements.executable_names():
            return super().execution_admission_observer(requirements)
        return _BrokeredAdmissionObserver(self, requirements)

    def execution_admission_candidate_for(self, requirements):
        if not requirements.executable_names():
            return self.execution_admission_candidate()
        return _BrokeredAdmissionObserver(self, requirements).snapshot()

    # Lifecycle --------------------------------------------------------------

    async def close(self) -> None:
        if self._closed:
            return
        self._close_exec("BrokeredSandboxRunner is closed")
        failure: Exception | None = None
        try:
            if self.lease_keeper is not None:
                await self.lease_keeper.stop()
        finally:
            # Stopping can be cancelled while it waits for a pool report, and deletion
            # still follows. A failed deletion is kept, not raised here, so it cannot
            # replace that cancellation, and it leaves the runner open for another try.
            if self.destroy_on_close and not self._destroyed:
                try:
                    with contextlib.suppress(SandboxNotFoundError):
                        self.sandbox = await self._client.destroy(self.sandbox.id)
                    self._destroyed = True
                except Exception as error:
                    failure = error
            if failure is None:
                # Closed before a cancellation goes on, so detach() cannot hand out
                # the stopped keeper of a destroyed sandbox.
                self._closed = True
        if failure is not None:
            raise failure

    def detach(self) -> SandboxLeaseKeeper | None:
        """Close this runner without destroying its sandbox, and return its lease keeper.

        The keeper goes on renewing the lease, so a new ``BrokeredSandboxRunner``
        over the same sandbox and keeper can take the sandbox over. This runner
        runs nothing more, and closing it later destroys nothing. It refuses,
        leaving the runner as it was, when the sandbox isn't fit to hand on:
        the runner is closed, its lease was lost, or a command's cleanup or
        cancellation is unsettled.
        """

        if self._closed or self._closing:
            raise RunnerClosedError("BrokeredSandboxRunner is closed.")
        if (
            self._exec_poisoned
            or self._command_cleanups_pending
            or self._cancellations_settling
            or self._loss_reason is not None
        ):
            raise RuntimeError("BrokeredSandboxRunner's sandbox is in an unknown state.")
        keeper = self.lease_keeper
        if keeper is not None and keeper.lost is not None:
            raise RuntimeError("BrokeredSandboxRunner's lease was lost.")
        self._close_exec("BrokeredSandboxRunner handed its sandbox on")
        self.lease_keeper = None
        self.destroy_on_close = False
        self._closed = True
        return keeper

    async def _await_destroyed(self) -> str:
        """Stop renewing, then return once the sandbox is gone for good, and why.

        Proof is the broker reporting the sandbox ``destroyed`` or ``failed``,
        or not knowing it. While the broker can't be asked, the lease counts
        as lapsed only once the furthest any renewal ever sent could have
        pushed it (an unanswered one included) is past by more than a clock
        margin. Nothing else destroys the sandbox: its lease lapses.
        """

        keeper = self.lease_keeper
        if keeper is not None:
            await keeper.stop()
        while True:
            try:
                record = await self._client.get(self.sandbox.id)
            except SandboxNotFoundError:
                return f"brokered sandbox {self.sandbox.id} no longer exists"
            except SandboxBrokerError:
                record = None
            else:
                self.sandbox = record
                if record.status in {"destroyed", "failed"}:
                    detail = record.destroy_reason or record.status
                    return f"brokered sandbox {record.id} is {record.status} ({detail})"
            expires_at = self._last_lease_expiry()
            now = datetime.now(UTC)
            if (
                record is None
                and expires_at is not None
                and now >= expires_at + timedelta(seconds=_LAPSE_CLOCK_GRACE_SECONDS)
            ):
                return f"brokered sandbox {self.sandbox.id}'s lease lapsed unrenewed"
            delay = _DESTROYED_POLL_SECONDS
            if expires_at is not None and expires_at > now:
                # Look again just after the lease runs out, when the broker destroys it.
                delay = min(delay, (expires_at - now).total_seconds() + 1.0)
            await asyncio.sleep(delay)

    def _last_lease_expiry(self) -> datetime | None:
        expiries = [self.sandbox.lease_expires_at]
        if self.lease_keeper is not None:
            expiries.append(self.lease_keeper.lease_expires_at)
            expiries.append(self.lease_keeper.latest_possible_expiry)
        known = [expiry for expiry in expiries if expiry is not None]
        return max(known) if known else None

    async def _run(
        self, command_id: str, argv: list[str], dispatch: _Dispatch, **options: Any
    ) -> SandboxCommand:
        loop = asyncio.get_running_loop()
        command = await self._start(command_id, argv, dispatch, **options)
        self._running[command_id] += 1
        try:
            # Polls survive a broker outage for as long as the command itself may run.
            deadline = loop.time() + options["timeout_seconds"] + _POLL_RECOVERY_GRACE_SECONDS
            while not command.finished:
                try:
                    command = await self._client.get_command(
                        self.sandbox.id, command_id, wait_seconds=self.poll_wait_seconds
                    )
                except SandboxBrokerUnavailableError:
                    if loop.time() >= deadline:
                        raise
                    await asyncio.sleep(1.0)
            return command
        finally:
            self._running[command_id] -= 1
            if not self._running[command_id]:
                del self._running[command_id]
            self._command_ended_at = loop.time()
            self._command_ended.set()

    async def _start(
        self, command_id: str, argv: list[str], dispatch: _Dispatch, **options: Any
    ) -> SandboxCommand:
        """Start a command, waiting for a place when the sandbox runs as many as it may.

        It waits as long as a command of this runner's runs, since that one ends and gives
        its place back. While only others hold the places (interactive processes, another
        process's commands), it gives up ``_BUSY_RETRY_SECONDS`` after it asked, or after the
        last of this runner's commands ended.
        """

        asked_at = asyncio.get_running_loop().time()
        turn = asyncio.Event()
        self._starts.append(turn)
        try:
            # A command that runs already has its place: its next caller only joins it.
            if not self._starts_lined_up or command_id in self._running:
                try:
                    return await self._start_now(command_id, argv, dispatch, options)
                except SandboxBusyError:
                    pass  # It started nothing; line up.
            self._starts_lined_up += 1
            try:
                # Also behind an earlier start whose first answer is still on its way.
                if self._starts[0] is not turn:
                    await turn.wait()
                return await self._start_first_in_line(
                    command_id, argv, dispatch, options, asked_at=asked_at
                )
            finally:
                self._starts_lined_up -= 1
        finally:
            self._starts.remove(turn)
            if self._starts:
                self._starts[0].set()

    async def _start_first_in_line(
        self,
        command_id: str,
        argv: list[str],
        dispatch: _Dispatch,
        options: dict[str, Any],
        *,
        asked_at: float,
    ) -> SandboxCommand:
        delay, longest_delay = _BUSY_RETRY_PAUSES
        while True:
            # Cleared before asking, so a command that ends meanwhile isn't missed.
            self._command_ended.clear()
            if dispatch.default_timeout and not dispatch.outcome_unknown:
                # Less of the sandbox's lifetime is left than before the wait.
                remaining = min(options["timeout_seconds"], self._timeout_seconds(None))
                options = {**options, "timeout_seconds": remaining}
            try:
                return await self._start_now(command_id, argv, dispatch, options)
            except SandboxBusyError:
                waited_from = max(asked_at, self._command_ended_at)
                now = asyncio.get_running_loop().time()
                if not self._running and now >= waited_from + _BUSY_RETRY_SECONDS:
                    if dispatch.outcome_unknown:
                        await self._settle_cancelled(command_id, dispatch)
                    raise
            # Its own commands hold every place: nothing changes until one of them ends.
            limit = self.sandbox.max_running_commands
            full = limit is not None and len(self._running) >= limit
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(None if full else delay):
                    await self._command_ended.wait()
            delay = min(delay * 2, longest_delay)

    async def _start_now(
        self, command_id: str, argv: list[str], dispatch: _Dispatch, options: dict[str, Any]
    ) -> SandboxCommand:
        """Start a command; ``SandboxBusyError`` when the sandbox has no place for it."""

        loop = asyncio.get_running_loop()
        recovery_deadline = loop.time() + _START_RECOVERY_SECONDS
        handover_deadline = loop.time() + _HANDOVER_WAIT_SECONDS
        delay, longest_delay = _BUSY_RETRY_PAUSES
        lifetime_retried = False
        while True:
            # Every dispatch, retries included, must pass the exec fence: another
            # command may have poisoned the runner while this one waited.
            try:
                self._ensure_exec_open()
                self._require_lease()
            except BaseException:
                if dispatch.outcome_unknown:
                    await self._settle_cancelled(command_id, dispatch)
                raise
            # Each attempt is one HTTP request, run shielded, so every dispatch
            # that may have reached the broker is visible here and a caller's
            # cancellation never hides one.
            attempt = asyncio.ensure_future(
                self._client.start_command(
                    self.sandbox.id, command_id, argv, retry=False, **options
                )
            )
            dispatch.attempt = attempt
            try:
                # Replaying the same id and body returns the command already started.
                return await asyncio.shield(attempt)
            except SandboxHandoverError as error:
                # The sandbox is moving to another broker and this attempt started nothing;
                # ask again once it has, under the same id.
                if loop.time() >= handover_deadline:
                    if dispatch.outcome_unknown:
                        await self._settle_cancelled(command_id, dispatch)
                    raise
                await asyncio.sleep(error.retry_after_s)
                continue
            except SandboxBusyError:
                raise  # This attempt did not start the command.
            except SandboxBrokerRefusedError as error:
                # The broker checks a timeout against the remaining lifetime by
                # its own clock, and only for a command id it has not stored,
                # so this refusal started nothing. Ask once more, for the
                # lifetime it named.
                # Another timeout would be another command under a name the caller keeps.
                once = lifetime_retried or dispatch.named
                remaining = None if once else _refused_remaining_lifetime(error)
                if remaining is not None and remaining < options["timeout_seconds"]:
                    lifetime_retried = True
                    options = {**options, "timeout_seconds": remaining}
                    continue
                # A refused replay says nothing about an earlier attempt that
                # may have started the command, so stop that one first.
                if dispatch.outcome_unknown:
                    await self._settle_cancelled(command_id, dispatch)
                raise
            except SandboxBrokerError as error:
                # Anything but a refusal may follow an applied start: a lost or
                # unparseable answer, or one over the response bound. Only a
                # connection the broker never accepted proves nothing was sent.
                dispatch.outcome_unknown = dispatch.outcome_unknown or (
                    error.outcome_unknown
                    if isinstance(error, SandboxBrokerUnavailableError)
                    else True
                )
                if loop.time() >= recovery_deadline:
                    # Gives up on this command; poisons the runner if it may still run.
                    await self._settle_cancelled(command_id, dispatch)
                    raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, longest_delay)

    async def _cancel_until_finished(self, command_id: str, deadline: float) -> SandboxCommand:
        command = await self._client.cancel_command(self.sandbox.id, command_id)
        # The cancel may answer after the deadline when the broker is slow; it is
        # still read once, so the stop it caused can be confirmed.
        while not command.finished:
            command = await self._client.get_command(
                self.sandbox.id, command_id, wait_seconds=min(5, self.poll_wait_seconds)
            )
            if asyncio.get_running_loop().time() >= deadline:
                break
        return command

    async def _settle_cancelled(self, command_id: str, dispatch: _Dispatch) -> bool:
        """Stop a command the caller abandoned; poison the runner unless the broker confirms.

        Returns whether nothing from this command can still run. A named command is left
        alone: its caller comes back to it.
        """

        if dispatch.named:
            return False

        async def settle() -> bool:
            loop = asyncio.get_running_loop()
            attempt = dispatch.attempt
            if attempt is None:
                return True  # Nothing was ever sent.
            if not attempt.done():
                # Let the in-flight start finish so its outcome is known. It is one
                # request, so the client's request timeout bounds it.
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(
                        asyncio.shield(attempt),
                        self._client.settings.request_timeout_s + _CANCEL_SETTLE_SECONDS,
                    )
            if dispatch.definitively_refused:
                return True  # Every start was definitively refused.
            # The stop gets its whole window however long the start took to answer.
            deadline = loop.time() + _CANCEL_SETTLE_SECONDS
            while loop.time() < deadline:
                try:
                    command = await self._cancel_until_finished(command_id, deadline)
                    return command.finished
                except SandboxNotFoundError:
                    # A start may still be in flight, so absence proves nothing.
                    return False
                except SandboxNotReadyError:
                    # The sandbox is gone; nothing in it keeps running.
                    return True
                except SandboxBrokerError:
                    await asyncio.sleep(1.0)
            return False

        task = asyncio.create_task(settle())
        self._cancellations_settling += 1
        try:
            settled = await asyncio.shield(task)
        except BaseException:
            settled = False
        finally:
            self._cancellations_settling -= 1
        dispatch.cleanup_required = not settled
        if not settled:
            self._poison_exec("the broker could not confirm that an abandoned command stopped")
        return settled

    def _timeout_seconds(self, timeout: int | None) -> int:
        remaining = self._remaining_lifetime_seconds()
        if timeout is None:
            if remaining is None:
                return _DEFAULT_TIMEOUT_SECONDS
            return max(1, remaining - _LIFETIME_CLOCK_MARGIN_SECONDS)
        if remaining is not None and timeout > remaining:
            raise ValueError(
                f"Command timeout of {timeout} seconds exceeds the sandbox's remaining "
                f"lifetime of {remaining} seconds."
            )
        return timeout

    def _remaining_lifetime_seconds(self) -> int | None:
        expires_at = self.sandbox.max_expires_at
        if expires_at is None:
            return None
        return int((expires_at - datetime.now(UTC)).total_seconds())

    def _lease_lost(
        self, error: SandboxBrokerError | None, *, command: SandboxCommand | None = None
    ) -> SandboxLeaseLostError:
        # A sandbox that stopped being ready never becomes ready again, so the
        # runner can't be reopened: poison it, which admission treats as terminal.
        self._record_loss("lease_lost")
        self._poison_exec("the brokered sandbox is no longer ready")
        # Why the broker ended it, when it says: a lost broker worker (a Cloud rollout)
        # reads differently from a lapsed lease or the Agent's own destroy.
        detail = {} if error is None else error.detail
        reason = detail.get("destroy_reason") or detail.get("failure")
        message = "The brokered sandbox is no longer ready."
        if type(reason) is str:
            message = f"The brokered sandbox is no longer ready: the broker ended it ({reason})."
        if command is not None and command.interrupted == "never_started":
            message += " The command never started."
        return SandboxLeaseLostError(
            message,
            status=None if error is None else error.status,
            code=None if error is None else error.code,
            detail=detail,
        )

    def _require_lease(self) -> None:
        keeper = self.lease_keeper
        if keeper is None:
            return
        try:
            keeper.check()
        except SandboxLeaseLostError:
            self._record_loss("lease_lost")
            self._poison_exec("the brokered sandbox's lease was lost")
            raise


class _BrokeredInteractiveProcessCapability(RunnerInteractiveProcessCapability):
    """Interactive processes in one brokered sandbox; the runner keeps its lifecycle."""

    def __init__(self, runner: BrokeredSandboxRunner) -> None:
        self._runner = runner

    async def open_interactive_process(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
        command_id: str | None = None,
    ) -> RunnerInteractiveProcess:
        runner = self._runner
        runner._ensure_exec_open()
        argv = _argv(copy_exec_command(command))
        working_dir = runner.resolve_cwd(cwd)
        environment = runner._command_env(env)
        validate_command_shape(argv, environment, None)
        timeout_seconds = runner._timeout_seconds(validate_timeout(timeout_s))
        relative_cwd = posixpath.relpath(working_dir, BROKERED_SANDBOX_ROOT)
        runner._require_lease()
        resolved_command_id = (
            f"cayu-{secrets.token_hex(16)}"
            if command_id is None
            else require_clean_nonblank(command_id, "command_id")
        )
        dispatch = _Dispatch(default_timeout=timeout_s is None)
        process = _BrokeredInteractiveProcess(
            runner, resolved_command_id, timeout_seconds, dispatch
        )
        try:
            await runner._start(
                resolved_command_id,
                argv,
                dispatch,
                cwd=None if relative_cwd == "." else relative_cwd,
                env=environment,
                timeout_seconds=timeout_seconds,
                interactive=True,
            )
        except asyncio.CancelledError as cancellation:
            if not await runner._settle_cancelled(resolved_command_id, dispatch):
                self.retain_failed_start(cancellation, process)
            raise
        except (SandboxNotReadyError, SandboxNotFoundError) as error:
            lost = runner._lease_lost(error)
            if dispatch.cleanup_required:
                self.retain_failed_start(lost, process)
            raise lost from None
        except BaseException as error:
            # The start gave up without confirming that what it may have started stopped.
            if dispatch.cleanup_required:
                self.retain_failed_start(error, process)
            raise
        process.started = True
        process._deadline = (
            asyncio.get_running_loop().time() + timeout_seconds + _POLL_RECOVERY_GRACE_SECONDS
        )
        return process


class _BrokeredInteractiveProcess(RunnerInteractiveProcess):
    """One interactive command's stdio, addressed by byte offsets through the broker.

    Every stdin write and stdout read names its offset, so a request whose answer was
    lost is sent again without duplicating or losing bytes.
    """

    def __init__(
        self, runner: BrokeredSandboxRunner, command_id: str, timeout_s: int, dispatch: _Dispatch
    ) -> None:
        self._runner = runner
        self._dispatch = dispatch
        self.command_id = command_id
        self.started = False
        # Broker calls keep retrying an outage for as long as the command may run.
        self._deadline = (
            asyncio.get_running_loop().time() + timeout_s + _POLL_RECOVERY_GRACE_SECONDS
        )
        self._stdin_uncertain = False
        self._stdin_offset = 0
        self._stdout_offset = 0
        self._stdin_closed = False
        self._stdout_eof = False
        self._closed = False
        self._interrupted: str | None = None
        self._write_lock = asyncio.Lock()
        self._read_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()

    async def write(self, data: bytes) -> None:
        async with self._write_lock:
            if self._stdin_uncertain:
                raise SandboxBrokerError("Previous stdin delivery is uncertain; close the process.")
            if self._stdin_closed:
                raise BrokenPipeError("Interactive process stdin is closed.")
            data = bytes(data)
            for start in range(0, len(data), MAX_STDIO_CHUNK_BYTES):
                await self._write_chunk(data[start : start + MAX_STDIO_CHUNK_BYTES], eof=False)
                if self._stdin_closed:
                    raise BrokenPipeError("Interactive process stdin is closed.")

    async def close_stdin(self) -> None:
        async with self._write_lock:
            if self._stdin_uncertain:
                raise SandboxBrokerError("Previous stdin delivery is uncertain; close the process.")
            if not self._stdin_closed:
                await self._write_chunk(b"", eof=True)
                self._stdin_closed = True

    async def _write_chunk(self, chunk: bytes, *, eof: bool) -> None:
        runner = self._runner
        try:
            written = await self._call(
                lambda: runner.broker.write_command_stdin(
                    runner.sandbox_id,
                    self.command_id,
                    offset=self._stdin_offset,
                    data=chunk,
                    eof=eof,
                )
            )
        except SandboxNotReadyError:
            # The sandbox is gone, and the process with it.
            self._stdin_closed = True
            return
        except BaseException:
            self._stdin_uncertain = True
            raise
        if written.closed:
            self._stdin_closed = True
            return
        if written.offset != self._stdin_offset + len(chunk):
            self._stdin_uncertain = True
            raise SandboxBrokerError("The broker's stdin offset is inconsistent.")
        self._stdin_offset = written.offset

    async def read(self) -> bytes:
        async with self._read_lock:
            runner = self._runner
            while not self._stdout_eof:
                chunk = await self._call(
                    lambda: runner.broker.read_command_stdout(
                        runner.sandbox_id,
                        self.command_id,
                        offset=self._stdout_offset,
                        wait_seconds=runner.poll_wait_seconds,
                    )
                )
                self._stdout_offset += len(chunk.data)
                self._stdout_eof = chunk.eof
                if chunk.data:
                    return chunk.data
            return b""

    async def wait(self) -> int:
        runner = self._runner
        while True:
            command = await self._call(
                lambda: runner.broker.get_command(
                    runner.sandbox_id, self.command_id, wait_seconds=runner.poll_wait_seconds
                )
            )
            if command.finished:
                break
        if _stopped_by_handover(command):
            self._interrupted = command.interrupted
        elif command.status == "failed":
            raise runner._lease_lost(None, command=command)
        return command.exit_code if command.exit_code is not None else -1

    @property
    def interrupted(self) -> str | None:
        return self._interrupted

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self._stdin_closed = True
            runner = self._runner
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _CANCEL_SETTLE_SECONDS
            while True:
                if not self.started and self._dispatch.definitively_refused:
                    break
                try:
                    command = await runner._cancel_until_finished(self.command_id, deadline)
                    # The broker reports an interactive command ended only once its whole
                    # process tree has exited, or destroys the sandbox.
                    if command.finished:
                        break
                except SandboxNotReadyError:
                    break
                except SandboxNotFoundError:
                    # A start whose answer was lost may still register it.
                    if self.started:
                        break
                except SandboxBrokerError:
                    pass
                if loop.time() >= deadline:
                    raise SandboxBrokerError(
                        "The broker could not confirm that the interactive process tree exited."
                    )
                await asyncio.sleep(1.0)
            self._closed = True

    async def _call(self, request: Callable[[], Awaitable[_T]]) -> _T:
        """One broker request, retried through an outage while the command may still run.

        The offsets make every retry idempotent.
        """

        runner = self._runner
        loop = asyncio.get_running_loop()
        while True:
            runner._require_lease()
            try:
                return await request()
            except SandboxNotFoundError as error:
                raise runner._lease_lost(error) from None
            except SandboxBrokerUnavailableError:
                if loop.time() >= self._deadline:
                    raise
            await asyncio.sleep(1.0)


#: The compression of a tree copied in. Moving bytes into the sandbox is the slow part, so
#: a tree is worth compressing, but it is compressed twice, once to measure it and once to
#: send it. zlib's fastest level already saves most of the bytes, and the few more a higher
#: one saves don't pay for both passes, least of all on a slow CPU.
_GZIP_LEVEL = 1
#: The input the compressor gets at a time, in both passes. The upload reads as much at once.
_GZIP_BLOCK_BYTES = 1024 * 1024


class BrokeredSandboxWorkspace(RunnerWorkspace):
    """``RunnerWorkspace`` whose bulk copies are the sandbox's staged copies.

    File tools run through commands like any runner workspace. Copy-in sends
    the tree as one staged copy, gzip-compressed, after checking every member against the
    workspace's exclusions; copy-back reads the named files in batches, one
    staged copy each, and halves a batch that is more than one copy may carry.
    A sandbox whose record offers no staged copies is refused.
    """

    #: Copy-back spools each batch to a temporary file beside the archive it writes.
    spools_tar_stream = True

    def __init__(self, runner: BrokeredSandboxRunner, **kwargs: Any) -> None:
        if not isinstance(runner, BrokeredSandboxRunner):
            raise TypeError("BrokeredSandboxWorkspace requires a BrokeredSandboxRunner.")
        super().__init__(runner, **kwargs)
        self._brokered_runner = runner

    def tar_stream_writer(self):
        return self

    def bounded_tar_stream_reader(self):
        return self

    async def write_tar_stream(self, source: BinaryIO, *, archive_bytes: int) -> None:
        """Copy the tree in as one staged copy, a gzip tar, after checking every member.

        A seekable source (``SyncBinding`` hands over its sealed, capacity-owned
        archive) is read twice: once to check it and learn the compressed size
        and digest, and once to compress it again as it is uploaded, so no host
        copy is made beside it. Only a source that can't seek is spooled to a
        host temporary file first, uncompressed; that spool is outside any
        ``staging_capacity``. A tree gzip doesn't make smaller goes as it is.
        """

        if isinstance(source, (str, bytes, bytearray, memoryview)) or not callable(
            getattr(source, "read", None)
        ):
            raise TypeError("BrokeredSandboxWorkspace tar source must be a binary stream.")
        if type(archive_bytes) is not int or archive_bytes < 0:
            raise ValueError("BrokeredSandboxWorkspace archive_bytes must be a non-negative int.")
        staged = require_staged_copies(self._brokered_runner.sandbox)
        if source.seekable():
            await self._send_checked(source, archive_bytes, staged, spool=None)
            return
        with tempfile.TemporaryFile() as spool:
            await self._send_checked(source, archive_bytes, staged, spool=spool)

    async def _send_checked(
        self,
        source: BinaryIO,
        archive_bytes: int,
        staged: SandboxStagedCopies,
        *,
        spool: BinaryIO | None,
    ) -> None:
        """Check the archive, writing it to ``spool`` if given, and copy it in from there."""

        archive = source if spool is None else spool
        origin = archive.tell()
        try:
            checked = await run_thread_to_completion(
                self._spool_checked, source, archive_bytes, spool
            )
            archive.seek(origin)
            sent, size, digest = archive, archive_bytes, checked.sha256
            if checked.gzip_bytes < archive_bytes:
                size, digest = checked.gzip_bytes, checked.gzip_sha256
                sent = cast("BinaryIO", _GzipReader(archive, archive_bytes, gzip_bytes=size))
            if size > staged.max_bytes:
                form = "plain" if sent is archive else f"gzip, {archive_bytes} uncompressed"
                raise RuntimeError(
                    f"Workspace archive of {size} bytes as sent ({form}) exceeds the sandbox's "
                    f"staged copy limit (staged_copies.max_bytes) of {staged.max_bytes} bytes."
                )
            # The broker checks the upload against this digest, so a source that
            # changed between the passes is refused rather than extracted.
            await self._brokered_runner.copy_in(sent, size=size, sha256=digest, path=self.cwd)
        finally:
            archive.seek(origin)

    async def read_tar_stream(
        self,
        paths: Sequence[str],
        destination: BinaryIO,
        *,
        max_file_bytes: int | None = None,
        max_total_bytes: int | None = None,
        max_archive_bytes: int | None = None,
    ) -> TarStreamReadResult:
        if isinstance(destination, (str, bytes, bytearray, memoryview)) or not callable(
            getattr(destination, "write", None)
        ):
            raise TypeError("BrokeredSandboxWorkspace tar destination must be a binary stream.")
        requested = tuple(posixpath.normpath(path) for path in paths)
        if len(set(requested)) != len(requested):
            raise ValueError("Workspace tar paths must be unique.")
        for path in requested:
            if posixpath.isabs(path) or path == ".." or path.startswith("../"):
                raise ValueError("Workspace tar paths must be relative.")
            self._require_path_allowed(path)
        staged = require_staged_copies(self._brokered_runner.sandbox)
        budget = _CopyBackBudget(
            per_file=self.default_read_limit_bytes if max_file_bytes is None else max_file_bytes,
            total_limit=max_total_bytes,
        )
        # The most the whole archive may take, which is what ``SyncBinding`` reserves for
        # it, and again for a batch's spool (``spools_tar_stream``).
        content = budget.per_file * len(requested)
        if max_total_bytes is not None:
            content = min(content, max_total_bytes)
        archive_bound = tar_archive_size_bound(content, requested)
        if max_archive_bytes is not None:
            archive_bound = min(archive_bound, max_archive_bytes)
        sink = _CountingWriter(destination, limit=max_archive_bytes)
        with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as archive:
            for batch in _copy_back_batches(requested, prefix=self._copy_prefix):
                await self._stream_batch(batch, archive, budget, staged, archive_bound)
        return TarStreamReadResult(archive_bytes=sink.written)

    @property
    def _copy_prefix(self) -> str:
        """What turns a path of this workspace into one under ``/workspace``."""

        return "" if self.cwd is None else self.cwd.rstrip("/") + "/"

    async def _stream_batch(
        self,
        batch: tuple[str, ...],
        destination: tarfile.TarFile,
        budget: _CopyBackBudget,
        staged: SandboxStagedCopies,
        archive_bound: int,
    ) -> None:
        """Copy one batch into ``destination`` under the transfer limits.

        Each copy is spooled to a temporary file and bounded by the content the
        limits still allow plus its tar framing, and every member is checked
        against the per-file and total limits before its content is read, so
        files grown in the sandbox after the manifest can't make the Agent
        spool or buffer more than the limits allow.

        A spool never holds more than ``archive_bound``, the whole archive's: a
        batch is part of the tree, but ``max_archive_bytes`` or longer names
        (``cwd`` leads them in the sandbox) could take its own bound past that.
        One spool is open at a time, since a refused batch closes its own before
        its halves are read.
        """

        paths = [self._copy_prefix + path for path in batch]
        framing = tar_archive_size_bound(0, paths)
        by_files = budget.per_file * len(batch) + framing
        allowed = (
            by_files if budget.remaining is None else min(by_files, budget.remaining + framing)
        )
        limit = min(staged.max_bytes, allowed, archive_bound)
        with tempfile.TemporaryFile() as spool:
            try:
                copy = await self._brokered_runner.copy_out(spool, max_bytes=limit, paths=paths)
            except SandboxArchiveTooLargeError as error:
                refused_here = error.code != "copy_too_large"
                if refused_here and (error.bytes or 0) > allowed:
                    # The transfer limits stopped it: a file is over its own, or all are together.
                    if allowed == by_files or (error.bytes or 0) > by_files:
                        which = (
                            "Workspace file" if len(batch) == 1 else "One of these workspace files"
                        )
                        raise RuntimeError(
                            f"{which} exceeds max_file_bytes={budget.per_file}: "
                            + ", ".join(batch)[:500]
                        ) from None
                    raise budget.total_exceeded() from None
                # The sandbox's staged copies or the archive's bound stopped it, which
                # fewer files may fit.
                if len(batch) == 1 and refused_here and limit < staged.max_bytes:
                    raise RuntimeError(
                        f"Workspace transfer exceeds its archive limit of {archive_bound} "
                        f"bytes: {batch[0]}"
                    ) from None
                if len(batch) == 1:
                    raise RuntimeError(
                        "Workspace file is larger than the sandbox's staged copies allow "
                        f"({staged.max_bytes} bytes per copy, {staged.sandbox_max_bytes} per "
                        f"sandbox): {batch[0]}"
                    ) from None
            else:
                spool.seek(0)
                # Even when cancelled, the thread has finished with both files before they close.
                await run_thread_to_completion(
                    self._absorb, spool, copy.missing, batch, destination, budget
                )
                return
        middle = len(batch) // 2
        for half in (batch[:middle], batch[middle:]):
            await self._stream_batch(half, destination, budget, staged, archive_bound)

    def _absorb(
        self,
        source: BinaryIO,
        missing: Sequence[str],
        batch: tuple[str, ...],
        destination: tarfile.TarFile,
        budget: _CopyBackBudget,
    ) -> None:
        """Move the batch's files from one broker archive into ``destination``."""

        prefix = self._copy_prefix
        if missing:
            raise FileNotFoundError(
                "Workspace files disappeared before copy-back: " + ", ".join(sorted(missing))[:500]
            )
        wanted = set(batch)
        found: set[str] = set()
        with tarfile.open(fileobj=source, mode="r:") as archive:
            for member in archive:
                name = posixpath.normpath(member.name)
                if prefix and name.startswith(prefix):
                    name = name[len(prefix) :]
                if member.isdir():
                    continue
                if not member.isreg() or name not in wanted or name in found:
                    raise RuntimeError(
                        f"Broker archive returned an unexpected member: {member.name[:200]}"
                    )
                budget.admit(name, member.size)
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"Broker archive member could not be read: {name}")
                info = tarfile.TarInfo(name=name)
                info.size = member.size
                info.mode = 0o755 if member.mode & 0o111 else 0o644
                info.uname = SYNC_GIT_MODE_TAR_OWNER
                destination.addfile(info, extracted)
                found.add(name)
        if found != wanted:
            raise RuntimeError("Broker archive did not return every requested file.")

    def _spool_checked(
        self,
        source: BinaryIO,
        archive_bytes: int,
        spool: BinaryIO | None,
    ) -> _CheckedArchive:
        """Read the archive, checking its members and measuring it plain and compressed.

        With a ``spool`` every byte is written there; without one ``source`` must be
        seekable, and is read again to check what follows its last member.
        """

        origin = source.tell() if spool is None else 0
        limited = _LimitedReader(source, archive_bytes)
        compressed = _GzipMeasure()
        tee = _TeeReader(limited, *([] if spool is None else [spool]), compressed)
        with tarfile.open(fileobj=tee, mode="r|") as incoming:
            for member in incoming:
                name = posixpath.normpath(member.name)
                if (
                    posixpath.isabs(member.name)
                    or name == ".."
                    or name.startswith("../")
                    or not (member.isreg() or member.isdir())
                ):
                    raise ValueError("Workspace archive members must be relative files.")
                if member.isreg():
                    self._require_path_allowed(name)
            parsed_bytes = incoming.offset
            while tee.read(1 << 16):
                pass
        if limited.read_bytes != archive_bytes:
            raise RuntimeError("Workspace archive stream did not match its declared size.")
        # tarfile can stop at a zero block or corrupt header without raising.
        # Readahead may already have read later headers, so inspect from the
        # last parsed member boundary rather than the reader's position.
        rest = spool if spool is not None else source
        rest.seek(origin + parsed_bytes)
        remaining = archive_bytes - parsed_bytes
        while remaining > 0 and (trailing := rest.read(min(1 << 16, remaining))):
            remaining -= len(trailing)
            if any(trailing):
                raise ValueError("Workspace archive has unvalidated trailing content.")
        compressed.finish()
        return _CheckedArchive(
            sha256=tee.hexdigest(),
            gzip_bytes=compressed.size,
            gzip_sha256=compressed.hexdigest(),
        )


@dataclass(frozen=True)
class _CheckedArchive:
    """What an archive's first pass learned: its digest, and its size and digest as gzip."""

    sha256: str
    gzip_bytes: int
    gzip_sha256: str


@dataclass
class _CopyBackBudget:
    per_file: int
    total_limit: int | None
    total: int = 0

    @property
    def remaining(self) -> int | None:
        return None if self.total_limit is None else self.total_limit - self.total

    def total_exceeded(self) -> RuntimeError:
        return RuntimeError(f"Workspace transfer exceeds max_total_bytes={self.total_limit}.")

    def admit(self, path: str, size: int) -> None:
        if size > self.per_file:
            raise RuntimeError(f"Workspace file exceeds max_file_bytes={self.per_file}: {path}")
        if self.remaining is not None and size > self.remaining:
            raise self.total_exceeded()
        self.total += size


class _LimitedReader(io.RawIOBase):
    def __init__(self, source: BinaryIO, limit: int) -> None:
        self._source = source
        self._remaining = limit
        self.read_bytes = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        size = self._remaining if size is None or size < 0 else min(size, self._remaining)
        data = self._source.read(size)
        self._remaining -= len(data)
        self.read_bytes += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


class _Sink(Protocol):
    def write(self, data: bytes, /) -> object: ...


class _TeeReader(io.RawIOBase):
    """Reads through ``source``, hashing every byte and copying it into each of ``sinks``."""

    def __init__(self, source: io.RawIOBase, *sinks: _Sink) -> None:
        self._source = source
        self._sinks = sinks
        self._digest = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        data = self._source.read(size)
        if data:
            for sink in self._sinks:
                sink.write(data)
            self._digest.update(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


class _GzipEncoder:
    """Compresses a stream so that the same bytes in give the same bytes out.

    A deflate implementation may choose differently when its input is cut
    differently, so the input reaches it in blocks of one size however it was
    read. zlib writes the gzip header itself, with no name and a zero mtime.
    """

    def __init__(self) -> None:
        self._deflate = zlib.compressobj(_GZIP_LEVEL, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
        self._pending = bytearray()

    def feed(self, data: bytes) -> bytes:
        self._pending += data
        compressed = bytearray()
        while len(self._pending) >= _GZIP_BLOCK_BYTES:
            compressed += self._deflate.compress(self._pending[:_GZIP_BLOCK_BYTES])
            del self._pending[:_GZIP_BLOCK_BYTES]
        return bytes(compressed)

    def finish(self) -> bytes:
        return self._deflate.compress(self._pending) + self._deflate.flush()


class _GzipMeasure:
    """Learns the size and SHA-256 of what is written to it, compressed, and keeps none of it."""

    def __init__(self) -> None:
        self._encoder = _GzipEncoder()
        self._digest = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes) -> None:
        self._count(self._encoder.feed(data))

    def finish(self) -> None:
        self._count(self._encoder.finish())

    def hexdigest(self) -> str:
        return self._digest.hexdigest()

    def _count(self, compressed: bytes) -> None:
        self.size += len(compressed)
        self._digest.update(compressed)


class _GzipReader(io.RawIOBase):
    """Reads ``archive_bytes`` of ``source``, from where it stands, compressed on the way.

    It seeks only to its start, to be sent again, and then compresses from
    ``source``'s start too. ``gzip_bytes`` is what the first pass measured; a source that
    has changed so that it comes to another size raises instead of ending early or late.
    """

    def __init__(self, source: BinaryIO, archive_bytes: int, *, gzip_bytes: int) -> None:
        self._source = source
        self._origin = source.tell()
        self._archive_bytes = archive_bytes
        self._gzip_bytes = gzip_bytes
        self._restart()

    def _restart(self) -> None:
        self._encoder = _GzipEncoder()
        self._unread = self._archive_bytes
        self._ready = bytearray()
        self._finished = False
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence != io.SEEK_SET or offset != 0:
            raise io.UnsupportedOperation("A compressed archive seeks only to its start.")
        self._source.seek(self._origin)
        self._restart()
        return 0

    def read(self, size: int | None = -1) -> bytes:
        everything = size is None or size < 0
        while not self._finished and (everything or len(self._ready) < size):
            self._compress_more()
        data = bytes(self._ready if everything else self._ready[:size])
        del self._ready[: len(data)]
        self._position += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def _compress_more(self) -> None:
        if self._unread:
            data = self._source.read(min(_GZIP_BLOCK_BYTES, self._unread))
            if not data:
                raise RuntimeError("Workspace archive stream did not match its declared size.")
            self._unread -= len(data)
            self._ready += self._encoder.feed(data)
        else:
            self._ready += self._encoder.finish()
            self._finished = True
        size = self._position + len(self._ready)
        if size > self._gzip_bytes or (self._finished and size != self._gzip_bytes):
            raise RuntimeError("Workspace archive changed while it was being copied in.")


class _CountingWriter(io.RawIOBase):
    def __init__(self, destination: BinaryIO, *, limit: int | None) -> None:
        self._destination = destination
        self._limit = limit
        self.written = 0

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        size = len(data)
        if self._limit is not None and self.written + size > self._limit:
            raise RuntimeError(f"Workspace transfer exceeds max_archive_bytes={self._limit}.")
        self._destination.write(bytes(data))
        self.written += size
        return size


def require_staged_copies(sandbox: SandboxRecord) -> SandboxStagedCopies:
    """The sandbox's staged copies, the only way files move in and out of it."""

    if sandbox.staged_copies is None:
        raise RuntimeError(
            f"Brokered sandbox {sandbox.id} offers no staged copies (its record's staged_copies "
            "is empty), so no files can be copied in or out of it."
        )
    return sandbox.staged_copies


def _refused_remaining_lifetime(error: SandboxBrokerRefusedError) -> int | None:
    """The remaining lifetime a broker named when it refused a command's timeout."""

    if error.status != 422 or error.code != "sandbox_invalid":
        return None
    match = _REMAINING_LIFETIME_REFUSAL.search(str(error))
    if match is None:
        return None
    remaining = int(match.group(1))
    return remaining if remaining >= 1 else None


@dataclass
class _Dispatch:
    """What one command's start attempts sent to the broker."""

    attempt: asyncio.Future[SandboxCommand] | None = None
    outcome_unknown: bool = False
    cleanup_required: bool = False
    # Whether the caller chose the command's id.
    named: bool = False
    # Whether the timeout is what is left of the sandbox's lifetime, not the caller's.
    default_timeout: bool = False

    def release(self) -> None:
        """Let a start still on its way finish with nobody waiting for its answer."""

        if self.attempt is not None:
            self.attempt.add_done_callback(lambda done: done.cancelled() or done.exception())

    @property
    def definitively_refused(self) -> bool:
        attempt = self.attempt
        return (
            not self.outcome_unknown
            and attempt is not None
            and attempt.done()
            and not attempt.cancelled()
            and isinstance(attempt.exception(), (SandboxBrokerRefusedError, SandboxHandoverError))
        )


def _stopped_by_handover(command: SandboxCommand) -> bool:
    """Whether a command ended because another broker took its sandbox over."""

    return command.status == "failed" and command.interrupted == "broker_handover"


def _with_handover_notice(stderr: str) -> str:
    return f"{stderr.rstrip()}\n{_HANDOVER_NOTICE}" if stderr.strip() else _HANDOVER_NOTICE


def _kill_receipt(status: str) -> dict[str, Any]:
    return _cleanup_artifact(
        adapter=BROKERED_SANDBOX_CANDIDATE,
        action="kill_command",
        status=status,
        timeout_s=_CANCEL_SETTLE_SECONDS,
    )


def _copy_back_batches(paths: tuple[str, ...], *, prefix: str) -> list[tuple[str, ...]]:
    """Group paths so each staged copy names at most what one copy out may.

    The broker hands the paths to the sandbox as one process argument, the JSON list
    ``json.dumps`` writes, so the list is held to an argument's bytes as well.
    """

    batches: list[tuple[str, ...]] = []
    current: list[str] = []
    argument_bytes = len("[]")
    for path in paths:
        # A path and the ", " before the next one.
        cost = len(json.dumps(prefix + path)) + len(", ")
        if current and (
            len(current) >= MAX_ARCHIVE_PATHS or argument_bytes + cost > MAX_COMMAND_ARGUMENT_BYTES
        ):
            batches.append(tuple(current))
            current, argument_bytes = [], len("[]")
        current.append(path)
        argument_bytes += cost
    if current:
        batches.append(tuple(current))
    return batches


def _argv(command: ExecCommand) -> list[str]:
    if command.kind == "process" and command.argv is not None:
        return list(command.argv)
    if command.shell is not None:
        return ["/bin/sh", "-c", command.shell]
    raise ValueError("Brokered sandbox commands need argv or a shell script.")


def _bounded_text(text: str, limit: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text, False
    return encoded[:limit].decode("utf-8", errors="ignore"), True


def _fingerprint(runner: BrokeredSandboxRunner) -> str:
    settings = runner.broker.settings
    sandbox = runner.sandbox
    identity: dict[str, Any] = {
        "api_url": settings.api_url,
        "application_id": settings.application_id,
        "sandbox_id": sandbox.id,
        "image": sandbox.image,
        "egress": sandbox.egress.mode,
        "guarantees": None
        if sandbox.guarantees is None
        else sandbox.guarantees.model_dump(mode="json"),
        "root": runner.default_cwd,
    }
    if sandbox.egress.hosts is not None:
        # Only allowlist records carry hosts; the others keep their earlier fingerprint.
        identity["egress_hosts"] = list(sandbox.egress.hosts)
    if sandbox.git is not None and sandbox.git.repositories:
        # Only records with git repositories carry them; the others keep their fingerprint.
        identity["git_repositories"] = list(sandbox.git.repositories)
    if sandbox.npm is not None and sandbox.npm.packages:
        # Likewise for npm packages.
        identity["npm_packages"] = list(sandbox.npm.packages)
    if sandbox.image_identity is not None:
        # Records without an image identity keep their earlier fingerprint.
        identity["image_identity"] = sandbox.image_identity.model_dump(mode="json")
    return (
        "sha256:"
        + sha256(
            canonical_durable_json_bytes(identity, "brokered_sandbox_execution_identity")
        ).hexdigest()
    )


def _admission_candidate(
    runner: BrokeredSandboxRunner,
    executables: tuple[ExecutionExecutableEvidence, ...],
) -> ExecutionAdmissionCandidate:
    fingerprint = _fingerprint(runner)
    sandbox = runner.sandbox
    image_fingerprint = (
        None if sandbox.image_identity is None else sandbox.image_identity.fingerprint
    )
    return ExecutionAdmissionCandidate(
        # The runner's own candidate, so a subclass an adapter admits under its
        # runner kind reports that kind here too.
        candidate=runner.isolation,
        evidence=ExecutionCapabilityEvidence(
            subject=runner.isolation,
            claims=sandbox_capability_claims(
                sandbox.guarantees, egress_mode=sandbox.egress.mode, declared=False
            ),
            environment_fingerprint=fingerprint,
            image_fingerprint=image_fingerprint,
            toolchain_profile_fingerprint=runner.toolchain_profile_fingerprint,
            tool_requirements=ExecutionToolRequirementEvidence(
                environment_fingerprint=fingerprint,
                image_fingerprint=image_fingerprint,
                executables=executables,
            ),
        ),
    )


@dataclass(frozen=True, repr=False)
class _BrokeredAdmissionObserver(RunnerExecutionAdmissionObserver):
    """Probe executables in one exact, ready brokered sandbox.

    The broker's record is read before and after the probes; a different
    sandbox, image or guarantee set fails closed. Probes run through
    ``runner.exec``.
    """

    runner: BrokeredSandboxRunner
    state: dict[str, Any] = field(default_factory=dict)

    def snapshot(self):
        candidate = self.state.get("candidate")
        if candidate is not None and not self.runner.is_closed:
            return candidate
        probes = {probe.executable: probe for probe in self.requirements.executable_probes()}
        return _admission_candidate(
            self.runner,
            tuple(
                ExecutionExecutableEvidence(
                    executable=name,
                    state="declared",
                    requirement_fingerprint=None
                    if name not in probes
                    else probes[name].fingerprint,
                )
                for name in self.requirements.executable_names()
            ),
        )

    async def _observe(self) -> SandboxRecord:
        self.runner._ensure_exec_open()
        record = await self.runner.refresh()
        if record.status != "ready":
            raise SandboxLeaseLostError("Brokered sandbox is not ready for admission.")
        return record

    async def collect(self):
        from cayu.environments.admission import EXECUTION_LIVE_EVIDENCE_MAX_TTL_SECONDS

        self.state.pop("candidate", None)
        observed_at = datetime.now(UTC)
        valid_until = observed_at + timedelta(seconds=EXECUTION_LIVE_EVIDENCE_MAX_TTL_SECONDS)
        initial = await self._observe()
        probes = {probe.executable: probe for probe in self.requirements.executable_probes()}
        claims = []
        for name in self.requirements.executable_names():
            probe = probes.get(name)
            arguments = None if probe is None else probe.probe_arguments
            command = (
                ExecCommand.process(
                    "/bin/sh", "-c", EXECUTABLE_AVAILABILITY_SCRIPT, "cayu-admission", name
                )
                if arguments is None
                else ExecCommand.process(name, *arguments)
            )
            result = await self.runner.exec(
                command,
                timeout_s=_ADMISSION_PROBE_TIMEOUT_SECONDS,
                output_limit_bytes=MIN_COMMAND_OUTPUT_BYTES,
            )
            if result.timed_out or result.cancelled:
                raise SandboxBrokerUnavailableError("Brokered admission probe did not complete.")
            accepted = (0,) if probe is None else probe.accepted_exit_codes
            available = result.exit_code in accepted
            claims.append(
                ExecutionExecutableEvidence(
                    executable=name,
                    state="live_verified" if available else "unavailable",
                    observed_at=observed_at if available else None,
                    valid_until=valid_until if available else None,
                    requirement_fingerprint=None if probe is None else probe.fingerprint,
                    reason_code=None if available else "executable_unavailable",
                    remediation_code=None if available else "install_executable",
                )
            )
        final = await self._observe()
        if (final.id, final.image, final.egress, final.guarantees, final.image_identity) != (
            initial.id,
            initial.image,
            initial.egress,
            initial.guarantees,
            initial.image_identity,
        ):
            raise SandboxLeaseLostError("Brokered sandbox identity changed during admission.")
        candidate = _admission_candidate(self.runner, tuple(claims))
        self.state["candidate"] = candidate
        return candidate

    async def refresh(self):
        await self.collect()
