"""Coding environments in a sandbox brokered by Cayu Cloud.

``BrokeredSandboxCodingEnvironmentFactory`` is the sibling of
``SandboxCodingEnvironmentFactory`` for Agents that must not hold
cloud-provider permissions. Each session asks the broker for its own sandbox
from a catalog image, copies the durable source workspace into it, runs every
file, search, check and command tool through the broker, copies changes back
when the session ends, and destroys the sandbox, or with ``reuse`` keeps it for
the factory's next session. The Agent holds only its broker credential.

It composes the same parts as the direct factory: ``SyncBinding`` for
copy-in and revision-aware copy-back, and a ``RunnerWorkspace`` (here
``BrokeredSandboxWorkspace``) over the sandbox. Like Docker's coding binding,
it commits each copy-in to an ephemeral Git baseline in the sandbox. The broker
client, lease keeper and runner are each usable on their own.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import threading
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal, TypeVar
from uuid import uuid4

from cayu._coding_product_authority import (
    CodingProductSourceCopyAuthority,
    source_copy_authority_from_metadata,
)
from cayu._validation import canonical_durable_json_bytes
from cayu.egress.sandbox_coding import SandboxWorkspaceTransferLimits
from cayu.environments import (
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryOperation,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    EnvironmentSpec,
)
from cayu.environments._cleanup_handoff import keep_cleanup_owners
from cayu.environments._coding_product_evidence import (
    capture_final_git_evidence,
    git_transformed_baseline_paths,
    observe_admitted_copy_in,
    require_no_publishable_ignored_paths,
)
from cayu.environments._copy_back_guard import copy_back_found_settled
from cayu.environments._dependency_install import (
    CodingDependencyInstaller,
    admitted_dependency_paths,
)
from cayu.environments._ephemeral_git import (
    GIT_ENV_REMOVE,
    EphemeralGitBaseline,
    ephemeral_git_baseline,
    initialize_ephemeral_git_baseline,
    sync_bound_tree_size,
)
from cayu.environments._phase_timing import environment_phase_step
from cayu.environments._setup_commands import (
    run_setup_commands,
    setup_command_failure_message,
    setup_commands_sha256,
    validate_setup_command_timeout,
    validated_setup_commands,
)
from cayu.environments._sync_staging import SyncBindingStagingCapacity
from cayu.environments.admission import (
    ExecutionAdmissionCandidate,
    ExecutionCapabilityEvidence,
    ExecutionExecutableEvidence,
    ExecutionRequirements,
    ExecutionToolRequirementEvidence,
)
from cayu.environments.bindings import (
    BoundWorkspace,
    SyncBinding,
    SyncBindingContext,
    SyncCopyBackScope,
    SyncSourceConflictPolicy,
    SyncTargetWorkspacePlan,
    SyncTargetWorkspaceProvisioner,
    WorkspaceSnapshot,
    _should_sync_back,
)
from cayu.environments.coding_toolchains import (
    CodingToolchainError,
    CodingToolchainProfile,
    owned_coding_toolchain_profile,
    run_coding_toolchain_admission_probes,
    verify_local_coding_toolchain_dependencies,
)
from cayu.environments.lifecycle import (
    EnvironmentLifecyclePhase,
    current_environment_lifecycle_progress_reporter,
)
from cayu.environments.repository_toolchains import generated_path_ignores
from cayu.runners import ExecCommand
from cayu.runners.base import Runner
from cayu.runtime._task_lease_authority import current_task_id
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sandbox_broker.client import (
    MAX_COMMAND_STDIN_BYTES,
    SandboxBrokerClient,
    SandboxBrokerError,
    SandboxEgressMode,
    SandboxNotFoundError,
    SandboxProvenance,
    SandboxRecord,
    validate_egress,
    validate_git_egress,
    validate_git_repositories,
    validate_keep_free,
    validate_labels,
    validate_lease_seconds,
    validate_memory_mib,
    validate_npm_egress,
    validate_npm_packages,
    validate_queue_seconds,
)
from cayu.sandbox_broker.lease import SandboxLeaseKeeper
from cayu.sandbox_broker.queue import (
    DEFAULT_QUEUE_HEARTBEAT_SECONDS,
    DEFAULT_QUEUE_POLL_INTERVAL_SECONDS,
    report_sandbox_queue_position,
)
from cayu.sandbox_broker.runner import (
    BROKERED_SANDBOX_CANDIDATE,
    STAGED_FILE_OVERHEAD_BYTES,
    BrokeredSandboxRunner,
    BrokeredSandboxWorkspace,
    require_staged_copies,
    sandbox_capability_claims,
)
from cayu.workspaces import LocalWorkspace, RunnerWorkspace, Workspace
from cayu.workspaces._workspace_origin import metadata_with_workspace_origin
from cayu.workspaces.base import matches_list_pattern, validate_list_pattern
from cayu.workspaces.revisions import WorkspaceRevisionObservation
from cayu.workspaces.sources import _source_name

if TYPE_CHECKING:
    from cayu.artifacts.base import ArtifactStore
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.scopes import KnowledgeAccessScope

__all__ = [
    "BROKERED_SANDBOX_EGRESS_ENV",
    "BROKERED_SANDBOX_EGRESS_HOSTS_ENV",
    "BROKERED_SANDBOX_GIT_REPOSITORIES_ENV",
    "BROKERED_SANDBOX_IMAGE_ENV",
    "BROKERED_SANDBOX_LEASE_ENV",
    "BROKERED_SANDBOX_NPM_PACKAGES_ENV",
    "BrokeredCodingBackendOptions",
    "BrokeredSandboxCodingBinding",
    "BrokeredSandboxCodingEnvironmentFactory",
    "BrokeredSandboxPool",
    "BrokeredSandboxReuse",
    "brokered_coding_backend",
]

#: Catalog image for coding sandboxes (default ``coding-python``).
BROKERED_SANDBOX_IMAGE_ENV = "CAYU_CLOUD_SANDBOX_IMAGE"
#: ``none``, ``public_web`` or ``allowlist``; required by ``from_env``, since there is no
#: default network.
BROKERED_SANDBOX_EGRESS_ENV = "CAYU_CLOUD_SANDBOX_EGRESS"
#: With ``allowlist`` egress, and only with it: the hosts the sandbox may reach, separated by
#: commas or whitespace (``pypi.org,files.pythonhosted.org,*.githubusercontent.com``).
BROKERED_SANDBOX_EGRESS_HOSTS_ENV = "CAYU_CLOUD_SANDBOX_EGRESS_HOSTS"
#: Optional: repositories the sandbox's git fetches with the Agent's brokered git credentials,
#: ``host/path`` separated by commas or whitespace (``github.com/example/app.git``).
BROKERED_SANDBOX_GIT_REPOSITORIES_ENV = "CAYU_CLOUD_SANDBOX_GIT_REPOSITORIES"
#: Optional: private npm packages the sandbox reads with the Agent's brokered npm credentials,
#: ``host/@scope/name`` separated by commas or whitespace (``npm.pkg.github.com/@example/ui``).
BROKERED_SANDBOX_NPM_PACKAGES_ENV = "CAYU_CLOUD_SANDBOX_NPM_PACKAGES"
#: Lease length in seconds, 60 to 3600 (default 900).
BROKERED_SANDBOX_LEASE_ENV = "CAYU_CLOUD_SANDBOX_LEASE_SECONDS"

_LOGGER = logging.getLogger(__name__)
DEFAULT_IMAGE = "coding-python"
DEFAULT_LEASE_SECONDS = 900
# Cloud's contract tells clients to wait up to queue_seconds plus 330 seconds for
# ``ready``: its provisioning limit counts from the provider submission, after any
# queueing, so the queue time a create asks for is added to this.
DEFAULT_READY_TIMEOUT_SECONDS = 330.0
# How often a queued sandbox's position is read, and reported when unchanged, while
# lifecycle progress is reported.
_QUEUE_POLL_INTERVAL_SECONDS = DEFAULT_QUEUE_POLL_INTERVAL_SECONDS
_QUEUE_HEARTBEAT_SECONDS = DEFAULT_QUEUE_HEARTBEAT_SECONDS
#: How long each setup command may run, unless the factory sets otherwise.
DEFAULT_BROKERED_SETUP_COMMAND_TIMEOUT_SECONDS = 600
_PROTECTED_DIRECTORY_NAMES = (".cayu", ".git", ".runtime")
_FACTORY_LABEL_KEYS = frozenset({"cayu.environment", "cayu.session"})
_MAX_USER_LABELS = 10 - len(_FACTORY_LABEL_KEYS)
_TOOLCHAIN_WORKSPACE = "/workspace"
#: How long clearing a reused sandbox's workspace may take.
_WORKSPACE_RESET_TIMEOUT_SECONDS = 300
# Room for the JSON around the kept paths in one command's stdin.
_WORKSPACE_RESET_STDIN_MARGIN_BYTES = 4096
# Run in the workspace with the kept paths as a JSON list on stdin. It removes
# everything else, protected and excluded directories included, even where a
# session took away write permission. A kept file stays only as a regular file
# with one link, its permissions set as copy-in sets them.
_WORKSPACE_RESET_PROGRAM = r"""
import json, os, shutil, stat, sys

keep = set(json.load(sys.stdin))
parents = set()
for path in keep:
    while "/" in path:
        path = path.rsplit("/", 1)[0]
        parents.add(path)
removed = kept = 0


def remove_tree(path):
    count = 0
    os.chmod(path, 0o700)
    for root, names, files in os.walk(path):
        for name in names:
            child = os.path.join(root, name)
            if not os.path.islink(child):
                os.chmod(child, 0o700)
        count += len(files)
    shutil.rmtree(path)
    return count


def clear(directory):
    global removed, kept
    try:
        os.chmod(directory or ".", 0o755)
    except OSError:
        if directory:
            raise
    with os.scandir(directory or ".") as entries:
        found = list(entries)
    for entry in found:
        path = f"{directory}/{entry.name}" if directory else entry.name
        info = entry.stat(follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            if path in parents:
                clear(path)
            else:
                removed += remove_tree(path)
        elif stat.S_ISREG(info.st_mode) and path in keep and info.st_nlink == 1:
            os.chmod(path, 0o755 if info.st_mode & 0o111 else 0o644)
            kept += 1
        else:
            os.unlink(path)
            removed += 1


clear("")
print(json.dumps({"removed": removed, "kept": kept}))
"""
_T = TypeVar("_T")
_LABEL = "Brokered coding"


@dataclass(frozen=True, slots=True)
class _BrokeredProductBindAuthority:
    """What one bind proved for a coding-product run, kept until its finalize."""

    session_id: str
    source: CodingProductSourceCopyAuthority
    workspace_baseline: WorkspaceRevisionObservation
    git: EphemeralGitBaseline
    git_transformed_baseline_paths: frozenset[str]


@dataclass(frozen=True)
class BrokeredSandboxReuse:
    """Keep a session's sandbox for the factory's next session instead of destroying it.

    When a session's binding finalizes successfully, its sandbox goes back to
    the factory with its lease still renewed, and the factory's next session of
    the same Agent and environment, with the same execution requirements,
    takes it instead of allocating one. A session whose requirements say
    ``code_trust="untrusted"`` or ``cleanup="confirmed"`` neither takes nor
    leaves one. At most ``max_idle`` sandboxes wait at once; one left unused
    for ``idle_seconds`` is destroyed. A sandbox with less than
    ``min_lifetime_seconds`` (at least 300, the workspace reset's timeout)
    left before the broker's maximum lifetime isn't reused.

    Before copy-in, a reused sandbox's ``/workspace`` is reset to the source:
    everything is removed, protected and excluded directories included, but
    the files it already holds as the source does, and only the rest is
    copied in. So a session never sees what an earlier one wrote there.
    Everything outside ``/workspace`` stays: what
    ``setup_commands`` installed (they run once per sandbox), and anything a
    session wrote elsewhere, and a process a session left running in the
    background, which may still write into the workspace. So reuse suits
    trusted sessions of one Agent that may see each other's leftovers (or,
    with a ``BrokeredSandboxPool(share_across_agents=True)``, of one
    application's Agents); it isn't a boundary between them.
    """

    max_idle: int = 1
    idle_seconds: int = 600
    min_lifetime_seconds: int = 1800

    def __post_init__(self) -> None:
        for name, minimum in (
            ("max_idle", 1),
            ("idle_seconds", 1),
            ("min_lifetime_seconds", _WORKSPACE_RESET_TIMEOUT_SECONDS),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(
                    f"BrokeredSandboxReuse {name} must be an integer of at least {minimum}."
                )


@dataclass(eq=False)
class _IdleSandbox:
    """A sandbox waiting for the pool's next session, its lease still renewed."""

    sandbox: SandboxRecord
    keeper: SandboxLeaseKeeper
    loop: asyncio.AbstractEventLoop
    # The Agent (empty in a pool shared across Agents), environment (or, in a
    # shared pool, the sandbox configuration) and execution requirements of the
    # sessions it may serve.
    key: tuple[str, str, str]
    broker: SandboxBrokerClient
    expiry: asyncio.Task[None] | None = None
    stay: str = ""
    entered: float = 0
    reason: str = "released"

    def observe(self, kind: str, reason: str | None = None) -> None:
        # Use the broker application as scope. A reuse key can include a credential
        # fingerprint, and the allocation's original provenance is not the next session.
        with contextlib.suppress(Exception, asyncio.CancelledError):
            event_id = uuid4().hex
            if self.sandbox.pool_events and kind in ("pool_returned", "pool_taken", "pool_left"):
                # Even constructing the task can fail. Keep the local record independent.
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    self._schedule_report(event_id, kind, reason)
            observation = dict(
                kind=kind,
                event_id=event_id,
                stay=self.stay,
                sandbox_id=self.sandbox.id,
                application_id=self.sandbox.application_id,
                at=datetime.now(UTC).isoformat(),
                elapsed_seconds=self.loop.time() - self.entered,
                reason=reason,
            )
            _LOGGER.info("Sandbox pool %s", observation, extra={"sandbox_pool": observation})

    def _schedule_report(self, event_id: str, kind: str, reason: str | None) -> None:
        deliveries = self.keeper._pool_deliveries
        previous = next(reversed(deliveries), None)
        deadline = self.loop.time() + 1
        detail = {"stay": self.stay}
        if reason:
            detail["reason"] = reason

        async def send() -> None:
            # One return and one exit per stay. A session never waits for a report.
            # Only disposal does (SandboxLeaseKeeper.stop), and no longer than this
            # deadline. A cancellation ends the report; it is not swallowed.
            with contextlib.suppress(Exception):
                async with asyncio.timeout_at(deadline):
                    if previous is not None:
                        # wait() neither cancels the earlier report nor raises its outcome.
                        await asyncio.wait((previous,))
                    await self.broker._report_pool_event(
                        self.sandbox.id, dict(kind=kind, event_id=event_id, detail=detail)
                    )

        report = send()
        try:
            task = self.loop.create_task(report)
        except BaseException:
            report.close()
            raise
        deliveries[task] = deadline
        task.add_done_callback(deliveries.pop)


class BrokeredSandboxPool:
    """Sandboxes kept for reuse, shared by every factory given the same pool.

    By default each ``BrokeredSandboxCodingEnvironmentFactory`` with ``reuse``
    keeps its own pool, and a kept sandbox serves only the next session of the
    same Agent and environment. Factories given one pool as ``reuse_pool`` hand
    sandboxes to each other instead: a sandbox one of them kept serves the next
    session of the same Agent and execution requirements on any of them whose
    sandboxes are built alike (the same broker and credential, image, egress, git repositories,
    lease, ``setup_commands`` and toolchain profile), whatever its environment
    or source. That suits an Agent that registers a new environment over a new
    source directory for each session of one workspace slot. The pool counts
    ``max_idle`` across all of them, and a kept sandbox keeps the labels it was
    allocated with.

    With ``share_across_agents=True`` the Agent no longer matters either: a
    kept sandbox serves the next session of any Agent with the same execution
    requirements on a factory of the pool whose sandboxes are built alike. That
    suits one application whose Agents take turns on one workspace slot, such
    as a hunter, then a verifier, then a fixer. Since sandboxes built alike
    share their broker, application and credential, it never crosses from one
    application to another. Everything else about reuse holds, the reset of
    ``/workspace`` included, but what one Agent's session left outside
    ``/workspace`` (files, installed packages, a background process) is there
    for the next Agent's session. So share across Agents only within one
    trusted application whose Agents may see each other's leftovers.
    """

    def __init__(self, *, share_across_agents: bool = False) -> None:
        if type(share_across_agents) is not bool:
            raise TypeError("share_across_agents must be a bool.")
        self._share_across_agents = share_across_agents
        self._idle: list[_IdleSandbox] = []
        # Sandboxes sessions hold now, by ID, while their runner lives.
        self._in_use: weakref.WeakValueDictionary[str, BrokeredSandboxRunner] = (
            weakref.WeakValueDictionary()
        )
        # Idle sandboxes a create took and is still preparing for its session.
        self._checking_out: set[str] = set()

    @property
    def share_across_agents(self) -> bool:
        """Whether a kept sandbox may serve another Agent's session, not only its own Agent's."""

        return self._share_across_agents


class BrokeredSandboxCodingBinding(SyncBinding):
    """``SyncBinding`` that destroys the brokered sandbox once finalization succeeds.

    With ``git_baseline`` (the default), each copy-in is committed to an
    ephemeral local Git repository in the sandbox, as Docker's coding binding
    does, so ``git_changes`` and the guest's own ``git`` see what the session
    changed. The repository is made in the target's directory and replaces
    any ``.git`` there, so with it the binding requires, before copying
    anything, a ``LocalWorkspace`` source and a ``RunnerWorkspace`` target on
    the bound sandbox runner, both excluding ``.git``. The source's repository
    never enters the sandbox, and the sandbox's never reaches the source.

    When copy-back fails, for example on a source conflict, the binding keeps
    the sandbox for a retry but stops renewing its lease, so the broker
    destroys it when the lease lapses if no retry comes.

    ``release_sandbox``, when given, takes the sandbox's runner once
    finalization succeeds, in place of closing it, which destroys the sandbox;
    the factory's ``reuse`` passes one that keeps the sandbox for its next
    session.

    ``reset_sandbox_workspace`` (which the factory sets on a reused sandbox)
    makes the clean before copy-in empty the sandbox's workspace in one
    command, protected and excluded directories included, except the files
    that ``copy_in_scope="changed"`` found it already holds as the source
    does; copy-in then sends only the rest.

    ``source_copy_authority`` (which the factory takes from a coding-product
    run's request) makes the binding prove what Docker's coding binding proves
    for the product: at bind, that the tree copied into the sandbox is the
    admitted source revision and that Git would hide none of it; at
    finalization, that the ephemeral Git baseline is the one made at bind, and
    the final Git status, summary and diff, which the runtime seals into the
    finalization receipt. It needs ``git_baseline`` and refuses
    ``workspace_setup_commands``, which would change the admitted baseline.

    ``dependency_installer`` (which the factory sets for a ``repository_locks``
    toolchain profile) installs the repository's locked dependencies once the
    baseline is recorded. An install that fails, or that changes a file of the
    repository, fails the bind.
    """

    def __init__(
        self,
        *,
        git_baseline: bool = True,
        workspace_setup_commands: Sequence[str] = (),
        setup_command_timeout_s: int = DEFAULT_BROKERED_SETUP_COMMAND_TIMEOUT_SECONDS,
        workspace_repository: str | None = None,
        release_sandbox: Callable[[BrokeredSandboxRunner], Awaitable[None]] | None = None,
        reset_sandbox_workspace: bool = False,
        source_copy_authority: CodingProductSourceCopyAuthority | None = None,
        dependency_installer: CodingDependencyInstaller | None = None,
        **options: Any,
    ) -> None:
        if type(git_baseline) is not bool:
            raise TypeError("git_baseline must be a bool.")
        if source_copy_authority is not None and type(source_copy_authority) is not (
            CodingProductSourceCopyAuthority
        ):
            raise TypeError(
                "source_copy_authority must be CodingProductSourceCopyAuthority or None."
            )
        if source_copy_authority is not None and not git_baseline:
            raise ValueError(
                "Coding product source-copy authority requires the sandbox Git baseline."
            )
        if type(reset_sandbox_workspace) is not bool:
            raise TypeError("reset_sandbox_workspace must be a bool.")
        if release_sandbox is not None and not callable(release_sandbox):
            raise TypeError("release_sandbox must be callable or None.")
        self._setup_command_timeout_s = validate_setup_command_timeout(setup_command_timeout_s)
        super().__init__(**options)
        self._git_baseline = git_baseline
        self._release_sandbox = release_sandbox
        self._reset_sandbox_workspace = reset_sandbox_workspace
        self._workspace_repository = (
            None if workspace_repository is None else _source_name(workspace_repository)
        )
        self._workspace_setup_commands = validated_setup_commands(
            workspace_setup_commands, field_name="workspace_setup_commands"
        )
        if source_copy_authority is not None and self._workspace_setup_commands:
            raise ValueError(
                "Coding product source-copy authority can't be combined with "
                "workspace_setup_commands, which would change its admitted baseline."
            )
        self._source_copy_authority = source_copy_authority
        self._dependency_installer = dependency_installer
        self._product_authority_lock = threading.Lock()
        self._product_authorities: dict[str, _BrokeredProductBindAuthority] = {}

    async def bind(
        self,
        workspace: Workspace | None,
        runner: Runner | None,
        *,
        session_id: str,
        agent_name: str | None = None,
        environment_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BoundWorkspace:
        if self._git_baseline and not (
            isinstance(workspace, LocalWorkspace) and ".git" in workspace.excluded_directory_names
        ):
            raise ValueError(
                "A brokered coding Git baseline requires a source LocalWorkspace "
                "that excludes .git."
            )
        bound = await super().bind(
            workspace,
            runner,
            session_id=session_id,
            agent_name=agent_name,
            environment_name=environment_name,
            metadata=await metadata_with_workspace_origin(
                self._workspace_repository, workspace, metadata
            ),
        )
        installer = self._dependency_installer
        if not self._git_baseline and not self._workspace_setup_commands and installer is None:
            return bound
        try:
            target = bound.workspace
            if not isinstance(target, RunnerWorkspace) or not isinstance(
                bound.runner, BrokeredSandboxRunner
            ):
                raise RuntimeError("Brokered coding binding lost its sandbox target.")
            authority = self._source_copy_authority
            copied: WorkspaceRevisionObservation | None = None
            if authority is not None:
                if workspace is None or target.runner_cwd != bound.runner.resolve_cwd():
                    raise RuntimeError(
                        "Brokered coding product authority needs the sandbox's own workspace."
                    )
                # Before the baseline commit: what Git records must be the admitted tree.
                copied = await observe_admitted_copy_in(
                    target, authority, source_workspace_id=workspace.id, label=_LABEL
                )
            if self._git_baseline:
                tree_bytes, tree_files = sync_bound_tree_size(bound.metadata)
                with environment_phase_step("git_baseline"):
                    await initialize_ephemeral_git_baseline(
                        bound.runner,
                        cwd=target.runner_cwd,
                        tree_bytes=tree_bytes,
                        tree_files=tree_files,
                    )
                    if installer is not None:
                        await _ignore_generated_paths(bound.runner, target)
            with environment_phase_step(
                "workspace_setup_commands", when=bool(self._workspace_setup_commands)
            ):
                await run_setup_commands(
                    bound.runner,
                    self._workspace_setup_commands,
                    label="Brokered sandbox workspace setup command",
                    timeout_s=self._setup_command_timeout_s,
                    cwd=target.runner_cwd,
                )
            if authority is not None and copied is not None:
                git_baseline = await ephemeral_git_baseline(bound.runner)
                if self.sync_back != "never":
                    # Fail before the first model call: copy-in already holds
                    # every source path Git ignores.
                    await require_no_publishable_ignored_paths(bound.runner, target, label=_LABEL)
                transformed = await git_transformed_baseline_paths(
                    bound.runner, copied, label=_LABEL
                )
                state_key = bound.state_key
                if state_key is None:
                    raise RuntimeError("Brokered coding binding lost its sync generation.")
                with self._product_authority_lock:
                    self._product_authorities[state_key] = _BrokeredProductBindAuthority(
                        session_id=session_id,
                        source=authority,
                        workspace_baseline=copied,
                        git=git_baseline,
                        git_transformed_baseline_paths=transformed,
                    )
            if installer is not None:
                with environment_phase_step("dependency_install"):
                    await installer.ensure(
                        target,
                        bound.runner,
                        require_admitted=authority is not None,
                        defer_unreadable=True,
                    )
        except BaseException:
            self.abandon(bound)
            raise
        return bound

    def abandon(self, bound: BoundWorkspace) -> bool:
        abandoned = super().abandon(bound)
        if abandoned and bound.state_key is not None:
            with self._product_authority_lock:
                self._product_authorities.pop(bound.state_key, None)
        return abandoned

    async def _require_no_install_changes(self, bound: BoundWorkspace, outcome: str | None) -> None:
        """Refuse to publish what a dependency install changed in the repository.

        An install inside a check fails that check, not the session, so a
        session can end in any way with the change still in its workspace.
        """

        if self._dependency_installer is None or not _should_sync_back(self.sync_back, outcome):
            return
        if bound.workspace is None:
            raise RuntimeError("Brokered coding copy-back lost its sandbox workspace.")
        await self._dependency_installer.require_restored(bound.workspace)

    async def _final_git_evidence(
        self, bound: BoundWorkspace, runner: BrokeredSandboxRunner, outcome: str | None
    ) -> dict[str, object] | None:
        """The product's final Git evidence, when this bind carries its authority.

        Taken only for an outcome that publishes: without a copy-back there is
        no publication for the runtime to seal it to.
        """

        with self._product_authority_lock:
            authority = self._product_authorities.get(bound.state_key or "")
        if self._source_copy_authority is None or not _should_sync_back(self.sync_back, outcome):
            return None
        target = bound.workspace
        if authority is None or not isinstance(target, RunnerWorkspace):
            raise RuntimeError("Brokered coding finalization lost its admitted authority.")
        evidence = await capture_final_git_evidence(
            runner=runner,
            workspace=target,
            session_id=authority.session_id,
            source=authority.source,
            workspace_baseline=authority.workspace_baseline,
            git=authority.git,
            transformed_baseline_paths=authority.git_transformed_baseline_paths,
            label=_LABEL,
        )
        # A path the session created that Git ignores would be published
        # without appearing in that evidence.
        await require_no_publishable_ignored_paths(runner, target, label=_LABEL)
        return evidence

    async def _copy_back_while_bound(
        self, bound: BoundWorkspace, *, outcome: str = "completed"
    ) -> WorkspaceSnapshot | None:
        await self._require_no_install_changes(bound, outcome)
        # A copy-back that keeps the sandbox publishes too, so a product run's
        # ignored paths are refused here as they are at finalization.
        if self._source_copy_authority is not None and _should_sync_back(self.sync_back, outcome):
            if not isinstance(bound.runner, BrokeredSandboxRunner) or not isinstance(
                bound.workspace, RunnerWorkspace
            ):
                raise RuntimeError("Brokered coding copy-back lost its sandbox workspace.")
            await require_no_publishable_ignored_paths(bound.runner, bound.workspace, label=_LABEL)
        return await super()._copy_back_while_bound(bound, outcome=outcome)

    async def _target_workspace(
        self, context: SyncBindingContext
    ) -> tuple[Workspace, SyncTargetWorkspaceProvisioner | None]:
        target, provision = await super()._target_workspace(context)
        if self._git_baseline and not (
            isinstance(context.runner, BrokeredSandboxRunner)
            and isinstance(target, RunnerWorkspace)
            and target.is_bound_to_runner(context.runner)
            and ".git" in target.excluded_directory_names
        ):
            raise ValueError(
                "A brokered coding Git baseline requires a target RunnerWorkspace "
                "on the bound sandbox runner that excludes .git."
            )
        return target, provision

    async def _clean_target(
        self, target: Workspace, *, runner: Runner | None, keep: frozenset[str]
    ) -> tuple[int, frozenset[str]]:
        if not (
            self._reset_sandbox_workspace
            and isinstance(runner, BrokeredSandboxRunner)
            and isinstance(target, RunnerWorkspace)
            and target.is_bound_to_runner(runner)
        ):
            return await super()._clean_target(target, runner=runner, keep=keep)
        with environment_phase_step("sandbox_reset"):
            return await _reset_sandbox_workspace(
                runner, target.runner_cwd, keep, python=target.python_executable
            )

    async def finalize(
        self,
        bound: BoundWorkspace,
        *,
        outcome: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> WorkspaceSnapshot | None:
        runner = bound.runner
        if not isinstance(runner, BrokeredSandboxRunner):
            raise ValueError("Brokered coding cleanup requires its BrokeredSandboxRunner.")
        final_git_evidence = None
        try:
            settled = await copy_back_found_settled()
            try:
                if not settled:
                    await self._require_no_install_changes(bound, outcome)
            except CodingToolchainError as refusal:
                # No retry can publish this workspace. Its sandbox ends here, not
                # with its lease, and so does the release the runtime retains
                # for a retry (see ``_retained_release_end``).
                try:
                    await runner.close()
                except Exception as close_error:
                    keep_cleanup_owners(close_error, into=refusal)
                raise
            if not settled:
                final_git_evidence = await self._final_git_evidence(bound, runner, outcome)
            snapshot = await super().finalize(bound, outcome=outcome, metadata=metadata)
        except BaseException:
            if runner.lease_keeper is not None:
                with contextlib.suppress(Exception):
                    await runner.lease_keeper.stop()
            raise
        if bound.state_key is not None:
            with self._product_authority_lock:
                self._product_authorities.pop(bound.state_key, None)
        if snapshot is not None and final_git_evidence is not None:
            snapshot = replace(
                snapshot,
                metadata={**snapshot.metadata, "final_git_evidence": final_git_evidence},
            )
        try:
            with environment_phase_step("sandbox_release"):
                if self._release_sandbox is None:
                    await runner.close()
                else:
                    await self._release_sandbox(runner)
        except Exception as error:
            # Publication succeeded and renewal has stopped, so the broker
            # destroys the sandbox when its lease lapses.
            _LOGGER.warning(
                "Destroying brokered sandbox %s failed (%s); its lease will lapse.",
                runner.sandbox_id,
                type(error).__name__,
            )
        return snapshot

    def _completion_requires_successful_finalization(self, bound: BoundWorkspace) -> bool:
        # The sandbox belongs to this binding even when nothing is published.
        super()._completion_requires_successful_finalization(bound)
        return True

    def _retained_release_end(self, bound: BoundWorkspace) -> Awaitable[str] | None:
        """End a retained release when the sandbox is gone.

        A finalize retry needs this exact sandbox, since completion recovery is
        refused, so once the sandbox is destroyed nothing can publish or change
        the bound copy. Renewal stops, so a retry has until the lease lapses.
        That holds only for a target inside the sandbox; a target anywhere else
        outlives it, so its release keeps waiting for ordinary settlement.
        """

        super()._retained_release_end(bound)
        runner = bound.runner
        target = bound.workspace
        if not (
            isinstance(runner, BrokeredSandboxRunner)
            and isinstance(target, RunnerWorkspace)
            and target.is_bound_to_runner(runner)
        ):
            return None
        return runner._await_destroyed()

    async def _recover_completion_finalization(
        self,
        workspace: Workspace | None,
        runner: Runner | None,
        *,
        session_id: str,
        agent_name: str | None,
        environment_name: str | None,
        recovery_state: dict[str, Any],
    ) -> BoundWorkspace:
        """Refuse completion recovery: the bound sandbox can't be reattached.

        Recovery would run against a fresh, empty sandbox and publish its
        emptiness back to the source as deletions. The source keeps its last
        published state instead.
        """

        del workspace, runner, session_id, agent_name, environment_name, recovery_state
        raise RuntimeError(
            "Brokered sandboxes can't be reattached, so completion finalization can't be "
            "recovered; the source workspace keeps its last published state."
        )

    def _recovers_completion_finalization(self, bound: BoundWorkspace) -> bool:
        del bound
        return False


class BrokeredSandboxCodingEnvironmentFactory(EnvironmentFactory):
    """Run coding tools in a per-session sandbox brokered by Cayu Cloud.

    ``source_workspace`` stays outside the sandbox and is the only durable
    copy, exactly as with ``SandboxCodingEnvironmentFactory``: it is copied
    into ``/workspace`` before the first tool call and receives changes back
    according to ``sync_back``. The sandbox copy excludes what the source
    excludes, ``sandbox_excluded_directory_names``, and the protected
    ``.git``, ``.cayu`` and ``.runtime`` directories. Copy-back is
    revision-aware: a source file changed outside the sandbox after copy-in
    fails finalization with a conflict.

    ``pattern``, ``copy_back_pattern``, ``delete_missing``, ``source_conflict_policy`` and
    ``copy_back_scope`` are ``SyncBinding``'s own options and go to each
    session's binding; only the default conflict policy differs from its.
    ``source_conflict_policy="overwrite"`` publishes over a source file changed
    outside the sandbox instead of failing, and deletes what the session
    deleted even if the source's copy changed since. A file copy-back skips as
    unchanged keeps the source's change, but when the sandbox's files can't be
    measured, every file ``pattern`` matches is copied back. ``"writes_win"``
    also publishes the session's writes, but keeps a file it deleted when the
    source's copy changed since, and fails without the measurement.
    ``pattern`` limits both directions: the sandbox gets only the files it
    matches, and a file the session writes outside it is not published, unless
    ``copy_back_pattern`` says what comes back instead. ``pattern`` must match
    every dependency input of a ``toolchain_profile``, and each
    ``package.json`` and ``.npmrc`` of its npm projects. A coding-product run
    needs the defaults of all but ``copy_back_scope``, and a ``sync_back``
    other than ``"never"``.

    With ``git_baseline`` (the default) the sandbox's copy is committed to an
    ephemeral local Git repository right after copy-in, as with
    ``DockerCodingEnvironmentFactory``, so ``git_changes`` works in the
    sandbox. The image then needs ``git``; ``git_baseline=False`` drops the
    baseline for an image without it.

    The network is the broker's: ``egress="none"`` gives the sandbox no
    outbound network, ``egress="public_web"`` the open internet through Cloud's
    logging proxy, and ``egress="allowlist"`` with ``egress_hosts`` only the
    HTTPS hosts listed (1 to 50 DNS names, each exact or ``*.name``), through
    the same proxy. No credential ever enters the sandbox. The choice is
    explicit; there is no default.

    ``git_repositories`` (``host/path``, such as
    ``github.com/example/app.git``) asks Cayu Cloud to authenticate the
    sandbox's git fetches of those repositories with the Agent's git credential
    bound to them in Cloud; the token stays in Cloud's broker, and only fetches
    of exactly those repositories are let through on their hosts. It needs
    ``egress="allowlist"`` naming each host, or ``"public_web"``; name each
    repository the way the clone URL spells it.

    ``npm_packages`` (``host/@scope/name``, such as
    ``npm.pkg.github.com/@example/ui``) does the same for private npm packages
    the sandbox installs: the token stays in Cloud's broker, which adds it to
    reads of exactly those packages and refuses every other request to their
    registry. Its egress terms are ``git_repositories``'.

    ``none`` and ``allowlist`` sandboxes can be admitted for
    ``ExecutionRequirements.untrusted()`` (``network_access="deny_by_default"``)
    when their record carries the guarantee items behind it; ``public_web``
    can't. No mode of this factory is ``network_access="brokered_egress"``,
    which needs Runtime's own egress broker in the network path; Cloud's
    ``agent_broker`` egress, through ``CloudAgentBrokerEgressAdapter`` and
    ``VirtualEgressEnvironmentFactory``, puts it there.

    Each session creates one sandbox under a fresh idempotency key and keeps
    its lease renewed at a third of ``lease_seconds``. The sandbox is destroyed
    when the session's binding finalizes, or by the factory's release on a
    failed setup. If the Agent process dies, nothing renews the lease and the
    broker destroys the sandbox within ``lease_seconds``. Each turn of a
    session gets a new sandbox, copied in from the source workspace; completion
    recovery after a crash is refused, so it never runs against an empty
    replacement.

    With ``reuse`` (a ``BrokeredSandboxReuse``; default ``None``) a sandbox
    whose session finalized successfully waits, its lease still renewed, for
    the factory's next session or turn of the same Agent and environment
    instead of allocating a sandbox and running ``setup_commands``. That
    session resets ``/workspace`` to the source: it keeps the files the sandbox
    holds as the source does, removes everything else and copies in only the
    rest (with ``source_conflict_policy="overwrite"``, which takes no source
    revisions to compare, it empties it and copies in everything).
    Untrusted workloads never share one. A sandbox serves one session at
    a time; concurrent sessions each get their own. A failed setup or
    finalization still destroys the sandbox, and ``release_idle_resources``
    (or ``close_idle_resources`` at shutdown) destroys the waiting ones. With
    a ``toolchain_profile`` a reused sandbox is admitted again before use.
    Factories given one ``reuse_pool`` (a ``BrokeredSandboxPool``) share the
    waiting sandboxes across environments and sources, and with its
    ``share_across_agents`` across an application's Agents too (see the
    pool); without one, each factory keeps its own.

    With ``queue_seconds`` (default 0, up to ``MAX_QUEUE_SECONDS``) a create
    over one of Cloud's limits waits in Cloud's queue for up to that long
    instead of failing the session. ``ready_timeout_s`` (default 330) bounds
    provisioning once Cloud admits the sandbox, so the factory waits
    ``queue_seconds + ready_timeout_s`` in all. While the sandbox is queued and
    the environment has a lifecycle policy, its queue position goes out as
    ``environment.lifecycle.progress`` in the phase the runtime runs the create
    under (see ``report_sandbox_queue_position``), and that phase's deadline
    still applies.

    With ``keep_free`` (default 0, up to ``MAX_KEEP_FREE``) Cloud admits each
    create only if that many places stay free beside it, for work the caller
    keeps them for; otherwise the session fails with
    ``SandboxPlacesKeptFreeError`` and nothing is allocated (see the client's
    ``create``). It can't be combined with ``queue_seconds``.

    With ``memory_mib`` (default ``None``, Cloud's own default) each sandbox may
    use that much memory in all, in MiB, for work such as building a whole
    project. Asking for more than the Cloud gives fails the session with
    ``SandboxMemoryTooLargeError`` (see the client's ``create``).

    ``setup_commands`` run in the fresh sandbox before the workspace is copied
    in. ``workspace_setup_commands`` run after copy-in (and after the Git
    baseline) in ``/workspace``, for example to install the project's locked
    dependencies; anything they write under ``/workspace`` is published back
    like any other change, so write environments elsewhere (for example
    ``UV_PROJECT_ENVIRONMENT=/tmp/venv``). Each setup command may run for
    ``setup_command_timeout_s`` (default 600 s); a failure ends with a
    masked tail of the command's output.

    The workspace moves through the sandbox's staged copies (see
    ``BrokeredSandboxWorkspace``); a sandbox that offers none is refused and
    destroyed. Without ``transfer_limits`` the largest file follows each
    sandbox: what one of its staged copies carries.

    ``toolchain_profile`` binds every sandbox to one neutral
    ``CodingToolchainProfile``, so ``run_check`` and ``run_command`` with that
    same profile work here as they do on Docker. An image-bound profile requires
    ``egress="none"`` (it prohibits the network, an allowlist included). A
    ``repository_locks`` profile (see ``inspect_coding_repository``) requires
    ``egress="allowlist"`` with exactly the profile's ``registry_hosts``: the
    session installs the source's locked dependencies after copy-in, and the
    command tools install again when a lock changed. Neither takes setup
    commands (a profile's own commands are all that run), and both refuse
    a ``DockerCodingToolchainProfile``:
    pass ``profile.coding_toolchain()``. Before allocation the profile's
    dependency inputs are verified in the source workspace. After allocation
    the factory requires the sandbox image to report the profile's
    ``trusted_build_context_sha256`` when the profile sets one, checks the
    read-only support paths exist (it can't prove they are read-only), runs the
    profile's admission probes and probes its executables live. The runner's
    evidence then names the profile, which the tools require.

    ``artifact_store`` goes to every session's environment, for the tools that
    keep or read artifacts: a check or command whose output was cut keeps all
    of it there. Register the factory with the same store. Without one, a
    coding product never counts a check with a cut output as passed.

    ``knowledge_store`` and ``knowledge_access_scope`` go to every session's
    environment, where ``search_knowledge`` and the other knowledge tools find
    them; the scope defaults to the one bound to the store. Without a store the
    sessions have no knowledge. None of these stores enters the sandbox: the
    tools run in the Agent process.

    ``workspace_repository`` names the workspace source (registered with
    ``CayuApp.register_workspace_source``) that ``source_workspace`` is a Git
    checkout of. Each session then records the commit the checkout was at when
    it copied in, and whether it had uncommitted changes, so
    ``cayu eval add-session`` can start the case at that commit. A factory
    re-sourced with ``with_source_workspace`` doesn't carry it.
    """

    source_workspace: LocalWorkspace

    @property
    def secret_resolution_scope(self) -> Literal["static"]:
        return "static"

    def __init__(
        self,
        *,
        broker: SandboxBrokerClient,
        source_workspace: LocalWorkspace,
        egress: SandboxEgressMode,
        egress_hosts: Sequence[str] | None = None,
        git_repositories: Sequence[str] | None = None,
        npm_packages: Sequence[str] | None = None,
        image: str = DEFAULT_IMAGE,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        labels: Mapping[str, str] | None = None,
        setup_commands: Sequence[str] = (),
        transfer_limits: SandboxWorkspaceTransferLimits | None = None,
        sync_back: Literal["always", "on_success", "never"] = "on_success",
        pattern: str = "**/*",
        copy_back_pattern: str | None = None,
        delete_missing: bool = True,
        source_conflict_policy: SyncSourceConflictPolicy = "require_revision",
        copy_back_scope: SyncCopyBackScope = "changed",
        sandbox_excluded_directory_names: Sequence[str] = (),
        staging_capacity: SyncBindingStagingCapacity | None = None,
        ready_timeout_s: float = DEFAULT_READY_TIMEOUT_SECONDS,
        queue_seconds: int = 0,
        keep_free: int = 0,
        renew_every_s: float | None = None,
        git_baseline: bool = True,
        workspace_setup_commands: Sequence[str] = (),
        toolchain_profile: CodingToolchainProfile | None = None,
        setup_command_timeout_s: int = DEFAULT_BROKERED_SETUP_COMMAND_TIMEOUT_SECONDS,
        artifact_store: ArtifactStore | None = None,
        knowledge_store: KnowledgeStore | None = None,
        knowledge_access_scope: KnowledgeAccessScope | None = None,
        workspace_repository: str | None = None,
        reuse: BrokeredSandboxReuse | None = None,
        reuse_pool: BrokeredSandboxPool | None = None,
        memory_mib: int | None = None,
    ) -> None:
        if not isinstance(broker, SandboxBrokerClient):
            raise TypeError("broker must be a SandboxBrokerClient.")
        if reuse is not None and type(reuse) is not BrokeredSandboxReuse:
            raise TypeError("reuse must be a BrokeredSandboxReuse or None.")
        if reuse_pool is not None:
            if not isinstance(reuse_pool, BrokeredSandboxPool):
                raise TypeError("reuse_pool must be a BrokeredSandboxPool or None.")
            if reuse is None:
                raise ValueError("reuse_pool needs reuse, which says how sandboxes are kept.")
        # The concrete environment's validation, once, before any allocation.
        stores = Environment(
            EnvironmentSpec(name="coding"),
            artifact_store=artifact_store,
            knowledge_store=knowledge_store,
            knowledge_access_scope=knowledge_access_scope,
        )
        # Like the knowledge store, it stays out of the configuration fingerprint: it
        # changes nothing in the sandbox, and a session of a release that ignored the
        # store it was given must still resume.
        self._artifact_store = stores.artifact_store
        self._knowledge_store = stores.knowledge_store
        self._knowledge_access_scope = stores.knowledge_access_scope
        if not isinstance(source_workspace, LocalWorkspace):
            raise TypeError(
                "source_workspace must be a LocalWorkspace: durable storage outside the "
                "sandbox whose protected paths can be excluded before traversal."
            )
        egress, owned_hosts = validate_egress(egress, egress_hosts)
        owned_repositories = None
        if git_repositories is not None:
            owned_repositories = validate_git_repositories(git_repositories)
            validate_git_egress(owned_repositories, egress, owned_hosts)
        owned_packages = None
        if npm_packages is not None:
            owned_packages = validate_npm_packages(npm_packages)
            validate_npm_egress(
                owned_packages, egress, owned_hosts, git_repositories=owned_repositories
            )
        if type(image) is not str or not image.strip():
            raise ValueError("image must name a sandbox catalog entry.")
        # Without explicit limits, the largest file follows what each sandbox's
        # staged copies carry.
        self._max_file_bytes_follow_sandbox = transfer_limits is None
        if transfer_limits is None:
            transfer_limits = SandboxWorkspaceTransferLimits()
        elif type(transfer_limits) is not SandboxWorkspaceTransferLimits:
            raise TypeError("transfer_limits must be SandboxWorkspaceTransferLimits.")
        # The binding's own rules for its options, once, before any allocation.
        copy_back = SyncBinding(
            pattern=validate_list_pattern(pattern),
            copy_back_pattern=copy_back_pattern,
            max_file_bytes=transfer_limits.max_file_bytes,
            max_total_bytes=transfer_limits.max_total_bytes,
            sync_back=sync_back,
            delete_missing=delete_missing,
            source_conflict_policy=source_conflict_policy,
            preserve_git_modes=True,
            staging_capacity=staging_capacity,
            copy_back_scope=copy_back_scope,
        )
        # One that isn't a valid expression fails here, not at the first copy-in.
        matches_list_pattern("", copy_back.pattern)
        if type(ready_timeout_s) not in {int, float} or ready_timeout_s <= 0:
            raise ValueError("ready_timeout_s must be positive.")
        if type(git_baseline) is not bool:
            raise TypeError("git_baseline must be a bool.")
        owned_setup = validated_setup_commands(setup_commands, field_name="setup_commands")
        owned_workspace_setup = validated_setup_commands(
            workspace_setup_commands, field_name="workspace_setup_commands"
        )
        owned_profile = _brokered_toolchain_profile(
            toolchain_profile,
            egress=egress,
            egress_hosts=owned_hosts,
            setup_commands=owned_setup,
            workspace_setup_commands=owned_workspace_setup,
        )
        if owned_profile is not None and not all(
            matches_list_pattern(path, copy_back.pattern)
            for path in admitted_dependency_paths(owned_profile)
        ):
            raise ValueError(
                "pattern must match every dependency input of the toolchain profile, and each "
                "package.json and .npmrc of its npm projects; the sandbox gets only the files "
                "it matches."
            )
        self.broker = broker
        self.source_workspace = source_workspace
        #: The registered workspace source ``source_workspace`` is a Git checkout of, if any.
        #: Evidence only, so it stays out of the configuration fingerprint.
        self.workspace_repository = (
            None if workspace_repository is None else _source_name(workspace_repository)
        )
        self.egress: SandboxEgressMode = egress
        #: The canonical hosts of an ``allowlist`` egress; ``None`` for the other modes.
        self.egress_hosts: tuple[str, ...] | None = owned_hosts
        #: The canonical repositories fetched with brokered git credentials, or ``None``.
        self.git_repositories: tuple[str, ...] | None = owned_repositories
        #: The canonical packages read with brokered npm credentials, or ``None``.
        self.npm_packages: tuple[str, ...] | None = owned_packages
        self.image = image
        self.lease_seconds = validate_lease_seconds(lease_seconds)
        self.labels = validate_labels(labels or {})
        reserved = set(self.labels).intersection(_FACTORY_LABEL_KEYS)
        if reserved:
            raise ValueError(
                "Sandbox labels cayu.environment and cayu.session are set by the factory."
            )
        if len(self.labels) > _MAX_USER_LABELS:
            raise ValueError(
                f"The factory adds {len(_FACTORY_LABEL_KEYS)} labels of its own, so it accepts "
                f"at most {_MAX_USER_LABELS}."
            )
        self.setup_commands = owned_setup
        self.workspace_setup_commands = owned_workspace_setup
        self.toolchain_profile = owned_profile
        self.transfer_limits = transfer_limits
        self.sync_back = sync_back
        self.pattern = copy_back.pattern
        self.copy_back_pattern = copy_back.copy_back_pattern
        self.delete_missing = copy_back.delete_missing
        self.source_conflict_policy: SyncSourceConflictPolicy = copy_back.source_conflict_policy
        self.copy_back_scope: SyncCopyBackScope = copy_back.copy_back_scope
        self.staging_capacity = staging_capacity
        self.ready_timeout_s = float(ready_timeout_s)
        #: How long a create may wait in Cloud's queue; 0 fails it at once when over a limit.
        self.queue_seconds = validate_queue_seconds(queue_seconds)
        #: How many places each create keeps free beside it; 0 keeps none.
        self.keep_free = validate_keep_free(keep_free, queue_seconds=self.queue_seconds)
        #: The memory each create asks for, in MiB; ``None`` leaves it to Cloud.
        self.memory_mib = validate_memory_mib(memory_mib)
        self.renew_every_s = renew_every_s
        self.git_baseline = git_baseline
        self.setup_command_timeout_s = validate_setup_command_timeout(setup_command_timeout_s)
        #: Whether and how sandboxes outlive their sessions; ``None`` destroys each.
        self.reuse = reuse
        #: The pool shared with other factories, or ``None`` when this factory keeps its own.
        self.reuse_pool = reuse_pool
        self._pool = BrokeredSandboxPool() if reuse_pool is None else reuse_pool
        self._reuse_closed = False
        # Set only for a broker client made for this factory: by from_env or the coding backend.
        self._owned_broker: _OwnedBroker | None = None
        owned_sandbox_exclusions = tuple(sandbox_excluded_directory_names)
        names = {
            name.casefold(): name
            for name in (
                *source_workspace.excluded_directory_names,
                *owned_sandbox_exclusions,
                *_PROTECTED_DIRECTORY_NAMES,
            )
        }
        self._excluded = tuple(names[key] for key in sorted(names))
        self._excluded_patterns = source_workspace.excluded_path_patterns
        self._protected_source = LocalWorkspace(
            source_workspace.root,
            workspace_id=source_workspace.id,
            excluded_directory_names=self._excluded,
            excluded_path_patterns=self._excluded_patterns,
        )
        self._profile_identity = ExecutionProfileBehaviorIdentity(
            name="cayu.brokered_sandbox_coding_environment",
            behavior_version="1",
            implementation_version=_configuration_fingerprint(self),
        )
        self._sandbox_fingerprint = _sandbox_fingerprint(self)
        # Everything but the source, for with_source_workspace: the values this
        # factory owns, so a caller changing what it passed changes neither.
        self._source_independent_arguments: dict[str, Any] = {
            "broker": self.broker,
            "egress": self.egress,
            "egress_hosts": self.egress_hosts,
            "git_repositories": self.git_repositories,
            "npm_packages": self.npm_packages,
            "image": self.image,
            "lease_seconds": self.lease_seconds,
            "labels": dict(self.labels),
            "setup_commands": self.setup_commands,
            # Without explicit limits the largest file follows each sandbox.
            "transfer_limits": None
            if self._max_file_bytes_follow_sandbox
            else self.transfer_limits,
            "sync_back": self.sync_back,
            "pattern": self.pattern,
            "copy_back_pattern": self.copy_back_pattern,
            "delete_missing": self.delete_missing,
            "source_conflict_policy": self.source_conflict_policy,
            "copy_back_scope": self.copy_back_scope,
            "sandbox_excluded_directory_names": owned_sandbox_exclusions,
            "staging_capacity": self.staging_capacity,
            "ready_timeout_s": self.ready_timeout_s,
            "queue_seconds": self.queue_seconds,
            "keep_free": self.keep_free,
            "memory_mib": self.memory_mib,
            "renew_every_s": self.renew_every_s,
            "git_baseline": self.git_baseline,
            "workspace_setup_commands": self.workspace_setup_commands,
            "toolchain_profile": self.toolchain_profile,
            "setup_command_timeout_s": self.setup_command_timeout_s,
            "artifact_store": self._artifact_store,
            "knowledge_store": self._knowledge_store,
            "knowledge_access_scope": self._knowledge_access_scope,
            "reuse": self.reuse,
            # A rebuilt factory shares a pool it was given, and keeps its own otherwise.
            "reuse_pool": self.reuse_pool,
        }

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        """Identity of what every session's sandbox is built from; it never reconnects."""

        return self._profile_identity

    def with_source_workspace(
        self, source_workspace: LocalWorkspace
    ) -> BrokeredSandboxCodingEnvironmentFactory | None:
        """Return this factory's configuration over ``source_workspace``.

        The source must exclude what this factory's source excludes, since the
        exclusions are part of the configuration fingerprint. A subclass gets
        ``None`` unless it overrides this, since this factory can't rebuild a
        subclass's own configuration.
        """

        if not isinstance(source_workspace, LocalWorkspace):
            raise TypeError("source_workspace must be a LocalWorkspace.")
        if type(self) is not BrokeredSandboxCodingEnvironmentFactory:
            return None
        if (
            source_workspace.excluded_directory_names
            != self.source_workspace.excluded_directory_names
            or source_workspace.excluded_path_patterns
            != self.source_workspace.excluded_path_patterns
        ):
            raise ValueError(
                "source_workspace must exclude the same paths as the factory's own source."
            )
        factory = BrokeredSandboxCodingEnvironmentFactory(
            source_workspace=source_workspace, **self._source_independent_arguments
        )
        if factory.execution_profile_identity != self.execution_profile_identity:
            raise ValueError(
                "The factory's configuration changed since it was created, so a factory "
                "rebuilt over another source would behave differently."
            )
        return factory

    @property
    def configured_artifact_store(self) -> ArtifactStore | None:
        """The artifact store every session's environment carries, if any."""

        return self._artifact_store

    @property
    def configured_knowledge_store(self) -> KnowledgeStore | None:
        """The knowledge store every session's environment carries, for the knowledge tools."""

        return self._knowledge_store

    @property
    def configured_knowledge_access_scope(self) -> KnowledgeAccessScope | None:
        """A copy of the access scope that goes with ``configured_knowledge_store``."""

        from cayu.knowledge.scopes import copy_knowledge_access_scope

        scope = self._knowledge_access_scope
        return None if scope is None else copy_knowledge_access_scope(scope)

    @classmethod
    def from_env(
        cls,
        *,
        source_workspace: LocalWorkspace,
        environ: Mapping[str, str] | None = None,
        **options: Any,
    ) -> BrokeredSandboxCodingEnvironmentFactory:
        """Build from ``CAYU_CLOUD_*`` variables (see ``docs/environment-factories.md``).

        The broker client made here closes with the factory's
        ``close_idle_resources``, which an app's ``aclose()`` calls for the
        factories registered with it. Call it yourself for any other.
        """

        env = os.environ if environ is None else environ
        egress = env.get(BROKERED_SANDBOX_EGRESS_ENV, "").strip()
        modes: dict[str, SandboxEgressMode] = {
            "none": "none",
            "public_web": "public_web",
            "allowlist": "allowlist",
        }
        mode = modes.get(egress)
        if mode is None:
            raise ValueError(
                f"{BROKERED_SANDBOX_EGRESS_ENV} must be set to 'none', 'public_web' or 'allowlist'."
            )
        hosts = _env_list(env, BROKERED_SANDBOX_EGRESS_HOSTS_ENV)
        if mode == "allowlist" and hosts is None:
            raise ValueError(
                f"{BROKERED_SANDBOX_EGRESS_ENV}=allowlist needs {BROKERED_SANDBOX_EGRESS_HOSTS_ENV}."
            )
        if mode != "allowlist" and hosts is not None:
            raise ValueError(
                f"{BROKERED_SANDBOX_EGRESS_HOSTS_ENV} is only for "
                f"{BROKERED_SANDBOX_EGRESS_ENV}=allowlist."
            )
        lease_text = env.get(BROKERED_SANDBOX_LEASE_ENV, "").strip()
        try:
            lease_seconds = int(lease_text) if lease_text else DEFAULT_LEASE_SECONDS
        except ValueError:
            raise ValueError(f"{BROKERED_SANDBOX_LEASE_ENV} must be an integer.") from None
        broker = SandboxBrokerClient.from_env(env)
        factory = cls(
            broker=broker,
            source_workspace=source_workspace,
            egress=mode,
            egress_hosts=hosts,
            git_repositories=_env_list(env, BROKERED_SANDBOX_GIT_REPOSITORIES_ENV),
            npm_packages=_env_list(env, BROKERED_SANDBOX_NPM_PACKAGES_ENV),
            image=env.get(BROKERED_SANDBOX_IMAGE_ENV, "").strip() or DEFAULT_IMAGE,
            lease_seconds=lease_seconds,
            **options,
        )
        _OwnedBroker(broker).track(factory)
        return factory

    def construction_admission_candidate(self) -> ExecutionAdmissionCandidate:
        return self._declared_candidate(ExecutionRequirements.trusted())

    def execution_admission_candidate(
        self, request: EnvironmentFactoryRequest
    ) -> ExecutionAdmissionCandidate:
        """Declare, before allocation, what every brokered sandbox must then prove.

        The final admission uses the sandbox record's ``guarantees`` and live
        executable probes, so an untrusted workload is refused on a sandbox
        whose record lacks a required guarantee item.
        """

        if not isinstance(request, EnvironmentFactoryRequest):
            raise TypeError("Brokered admission requires an EnvironmentFactoryRequest.")
        return self._declared_candidate(request.execution_requirements)

    def _declared_candidate(
        self, requirements: ExecutionRequirements
    ) -> ExecutionAdmissionCandidate:
        probes = {probe.executable: probe.fingerprint for probe in requirements.executable_probes()}
        fingerprint = (
            "sha256:"
            + sha256(
                "\0".join(
                    (
                        "brokered-sandbox-configuration",
                        self.broker.settings.api_url,
                        self.broker.settings.application_id,
                        self.image,
                        self.egress,
                        # Only allowlist names hosts; the other modes keep their fingerprint.
                        *(() if self.egress_hosts is None else self.egress_hosts),
                        # Likewise, only a factory with git repositories or npm packages names them.
                        *(() if self.git_repositories is None else ("git", *self.git_repositories)),
                        *(() if self.npm_packages is None else ("npm", *self.npm_packages)),
                    )
                ).encode()
            ).hexdigest()
        )
        return ExecutionAdmissionCandidate(
            candidate=BROKERED_SANDBOX_CANDIDATE,
            evidence=ExecutionCapabilityEvidence(
                subject=BROKERED_SANDBOX_CANDIDATE,
                claims=sandbox_capability_claims(None, egress_mode=self.egress, declared=True),
                environment_fingerprint=fingerprint,
                toolchain_profile_fingerprint=(
                    None if self.toolchain_profile is None else self.toolchain_profile.fingerprint
                ),
                tool_requirements=ExecutionToolRequirementEvidence(
                    environment_fingerprint=fingerprint,
                    executables=tuple(
                        ExecutionExecutableEvidence(
                            executable=name,
                            state="declared",
                            requirement_fingerprint=probes.get(name),
                        )
                        for name in requirements.executable_names()
                    ),
                ),
            ),
        )

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        if (
            request.operation is EnvironmentFactoryOperation.RECONNECT
            and request.reconnect_metadata
        ):
            # This factory never publishes reconnect metadata, so it can't be ours.
            raise RuntimeError(
                "Brokered sandboxes do not reconnect; the session must start a new sandbox."
            )
        # A RECONNECT without metadata is a follow-up turn: it gets a fresh
        # sandbox, which binding fills from the source. Completion recovery
        # against that sandbox is refused by the binding.
        # A coding-product run this factory can't prove fails before any allocation.
        source_copy_authority = self._source_copy_authority(request)
        profile = self.toolchain_profile
        installer = None
        if profile is not None and profile.dependency_mode == "repository_locks":
            # The sandbox installs whatever the source locks, so no source is stale.
            installer = CodingDependencyInstaller(
                profile,
                timeout_s=self.setup_command_timeout_s,
                npm_packages=self.npm_packages or (),
            )
        elif profile is not None:
            # Like Docker: a stale source fails before any sandbox is allocated.
            verify_local_coding_toolchain_dependencies(profile, self.source_workspace.root)
        keeper: SandboxLeaseKeeper | None = None
        reused = None
        reuse_key = self._reuse_key(request)
        if reuse_key is not None:
            with environment_phase_step("sandbox_reuse", when=bool(self._pool._idle)):
                reused = await self._take_idle(reuse_key)
        if reused is None:
            with environment_phase_step("sandbox_allocation"):
                sandbox = await self._allocate(request)
        else:
            sandbox, keeper = reused
        runner: BrokeredSandboxRunner | None = None
        try:
            if keeper is None:
                keeper = SandboxLeaseKeeper(
                    self.broker,
                    sandbox,
                    lease_seconds=self.lease_seconds,
                    renew_every_s=self.renew_every_s,
                ).start()
            runner = BrokeredSandboxRunner(
                self.broker,
                sandbox,
                lease_keeper=keeper,
                toolchain_profile_fingerprint=None if profile is None else profile.fingerprint,
                toolchain_executables=() if profile is None else profile.required_executables,
            )
            runner.dependency_installer = installer
            self._require_transfer_capacity(sandbox)
            if installer is not None:
                self._require_registry_sandbox(sandbox)
            if profile is not None:
                # A reused sandbox too: an earlier session may have changed its image.
                with environment_phase_step("toolchain_admission"):
                    await _admit_toolchain(runner, profile)
            # A reused sandbox ran them when it was allocated.
            setup_commands = self.setup_commands if reused is None else ()
            with environment_phase_step("setup_commands", when=bool(setup_commands)):
                for command in setup_commands:
                    result = await runner.exec(
                        ExecCommand.bash(command), timeout_s=self.setup_command_timeout_s
                    )
                    if result.exit_code != 0 or result.timed_out:
                        raise RuntimeError(
                            setup_command_failure_message(
                                "Brokered sandbox setup command",
                                result,
                                timeout_s=self.setup_command_timeout_s,
                            )
                        )
            environment = Environment(
                EnvironmentSpec(name=request.environment_name),
                workspace=self._protected_source,
                runner=runner,
                binding=self._binding(
                    sandbox,
                    reset_workspace=reused is not None,
                    reuse_key=reuse_key,
                    source_copy_authority=source_copy_authority,
                    dependency_installer=installer,
                ),
                artifact_store=self._artifact_store,
                knowledge_store=self._knowledge_store,
                knowledge_access_scope=self._knowledge_access_scope,
            )
        except BaseException as original:
            self._pool._checking_out.discard(sandbox.id)
            await self._discard(sandbox, keeper, runner, original)
            raise
        owned_runner = runner
        if self.reuse is not None:
            self._pool._in_use[sandbox.id] = owned_runner
            self._pool._checking_out.discard(sandbox.id)

        async def release(action: EnvironmentFactoryReleaseAction) -> None:
            # A brokered sandbox cannot be reattached, so every release destroys it,
            # reused or not: a failed setup leaves it in an unknown state. Once the
            # binding handed it back for reuse, the runner is closed and this does
            # nothing.
            del action
            await owned_runner.close()

        metadata: dict[str, Any] = {
            "sandbox_id": sandbox.id,
            "sandbox_image": sandbox.image,
            "sandbox_egress": sandbox.egress.mode,
        }
        if installer is not None:
            metadata["sandbox_egress_hosts"] = list(self.egress_hosts or ())
        if self.reuse is not None:
            metadata["sandbox_reused"] = reused is not None
        if sandbox.image_identity is not None:
            metadata["sandbox_image_fingerprint"] = sandbox.image_identity.fingerprint
        if profile is not None:
            metadata.update(profile.evidence())
        return EnvironmentFactoryResult(
            environment=environment,
            metadata=metadata,
            release=release,
        )

    async def discard_unreachable_allocation(
        self,
        request: EnvironmentFactoryRequest,
        metadata: Mapping[str, Any],
    ) -> bool:
        """Destroy a sandbox a crashed or superseded run left, by the ID its creation reported.

        A brokered sandbox can't be reattached, so a resumed workflow run gets a
        new one and the old one, with any work only it held, is lost. Its lease
        lapses by itself; this destroys it sooner. An already destroyed or
        unknown sandbox counts as gone.
        """

        del request
        sandbox_id = metadata.get("sandbox_id")
        if type(sandbox_id) is not str or not sandbox_id.strip():
            return False
        if self.reuse is not None:
            holder = self._pool._in_use.get(sandbox_id)
            if sandbox_id in self._pool._checking_out or (
                holder is not None and not holder.is_closed
            ):
                # A reused sandbox another session of this process holds or is taking.
                return False
            for entry in [entry for entry in self._pool._idle if entry.sandbox.id == sandbox_id]:
                self._pool._idle.remove(entry)
                await self._destroy_idle(entry, propagate=True)
                return True
        with contextlib.suppress(SandboxNotFoundError):
            await self.broker.destroy(sandbox_id)
        return True

    async def release_idle_resources(self) -> None:
        """Destroy the sandboxes waiting for reuse; later sessions may keep sandboxes again.

        With a shared ``reuse_pool`` that is every sandbox waiting in the pool.
        """

        loop = asyncio.get_running_loop()
        for entry in [entry for entry in self._pool._idle if entry.loop is loop]:
            # Another create or the idle timer may have taken it meanwhile.
            if entry in self._pool._idle:
                self._pool._idle.remove(entry)
                entry.reason = "closed" if self._reuse_closed else "released"
                await self._destroy_idle(entry)

    async def close_idle_resources(self) -> None:
        """Destroy the sandboxes waiting for reuse, and keep none from now on.

        The ``broker`` passed in stays open for its owner. A broker client
        ``from_env`` or the Cayu Cloud coding backend made is closed here once
        every factory built on it has closed. Sessions that still run, or start
        later, go on working; the client then keeps no connection between requests.
        """

        self._reuse_closed = True
        await self.release_idle_resources()
        if self._owned_broker is not None:
            await self._owned_broker.factory_closed(self)

    def _reuse_key(self, request: EnvironmentFactoryRequest) -> tuple[str, str, str] | None:
        """Which idle sandboxes ``request``'s session may take and leave, or ``None`` for none."""

        requirements = request.execution_requirements
        if (
            self.reuse is None
            or requirements.code_trust != "trusted"
            or requirements.cleanup == "confirmed"
        ):
            return None
        fingerprint = sha256(requirements.model_dump_json().encode()).hexdigest()
        if self.reuse_pool is None:
            return request.agent_name, request.environment_name, fingerprint
        # A shared pool serves any of its factories whose sandboxes are built alike,
        # and, shared across Agents, any Agent's session; no Agent's name is empty.
        agent = "" if self.reuse_pool.share_across_agents else request.agent_name
        return agent, self._sandbox_fingerprint, fingerprint

    async def _take_idle(
        self, key: tuple[str, str, str]
    ) -> tuple[SandboxRecord, SandboxLeaseKeeper] | None:
        """A waiting sandbox for ``key`` that is still ready, with its keeper, or ``None``.

        The sandbox stays reserved against ``discard_unreachable_allocation``
        until ``create`` hands it to its session or discards it.
        """

        loop = asyncio.get_running_loop()
        while True:
            # The keeper renews on its own event loop, so only that loop's sandboxes qualify.
            entry = next(
                (entry for entry in self._pool._idle if entry.loop is loop and entry.key == key),
                None,
            )
            if entry is None:
                return None
            self._pool._idle.remove(entry)
            self._cancel_expiry(entry)
            if not self._reusable(entry.sandbox, entry.keeper):
                entry.reason = (
                    "reuse_failed"
                    if entry.keeper.lost is not None or not entry.keeper.running
                    else "lifetime_short"
                )
                await self._destroy_idle(entry)
                continue
            self._pool._checking_out.add(entry.sandbox.id)
            try:
                record = await self.broker.get(entry.sandbox.id)
            except SandboxBrokerError:
                record = None
            except BaseException:
                # Cancelled while asking: the sandbox waits on.
                self._pool._checking_out.discard(entry.sandbox.id)
                if self._reuse_closed:
                    entry.reason = "closed"
                    await self._destroy_idle(entry)
                else:
                    entry.observe("pool_reparked", "cancelled")
                    self._park(entry)
                raise
            if record is None or record.status != "ready":
                self._pool._checking_out.discard(entry.sandbox.id)
                entry.reason = "reuse_failed"
                await self._destroy_idle(entry)
                continue
            entry.observe("pool_taken")
            return record, entry.keeper

    async def _return_sandbox(
        self, runner: BrokeredSandboxRunner, key: tuple[str, str, str]
    ) -> None:
        """Keep a finalized session's sandbox for the next session like it, or destroy it."""

        if self._pool._in_use.get(runner.sandbox_id) is runner:
            del self._pool._in_use[runner.sandbox_id]
        reuse = self.reuse
        keeper = runner.lease_keeper
        loop = asyncio.get_running_loop()
        if (
            reuse is None
            or self._reuse_closed
            or keeper is None
            or not self._reusable(runner.sandbox, keeper)
            or sum(entry.loop is loop for entry in self._pool._idle) >= reuse.max_idle
        ):
            await runner.close()
            return
        try:
            runner.detach()
        except RuntimeError:
            await runner.close()
            return
        self._park(_IdleSandbox(runner.sandbox, keeper, loop, key, self.broker))

    def _park(self, entry: _IdleSandbox) -> None:
        reuse = self.reuse
        assert reuse is not None
        if not entry.stay:
            entry.stay = uuid4().hex
            entry.entered = entry.loop.time()
            entry.observe("pool_returned")
        entry.expiry = asyncio.create_task(
            self._expire_idle(entry, reuse.idle_seconds),
            name=f"sandbox-idle:{entry.sandbox.id}",
        )
        self._pool._idle.append(entry)

    async def _expire_idle(self, entry: _IdleSandbox, idle_seconds: int) -> None:
        await asyncio.sleep(idle_seconds)
        if entry in self._pool._idle:
            self._pool._idle.remove(entry)
            entry.expiry = None
            entry.reason = "idle_expired"
            await self._destroy_idle(entry)

    @staticmethod
    def _cancel_expiry(entry: _IdleSandbox) -> None:
        expiry, entry.expiry = entry.expiry, None
        if expiry is not None:
            expiry.cancel()

    async def _destroy_idle(self, entry: _IdleSandbox, *, propagate: bool = False) -> None:
        self._cancel_expiry(entry)
        entry.observe("pool_left", entry.reason)
        failure: Exception | None = None
        try:
            try:
                await entry.keeper.stop()
            finally:
                # Stopping can be cancelled while it waits for a pool report, and deletion
                # still follows. A failed deletion is kept here, not raised, so it cannot
                # replace that cancellation on its way out.
                failure = await self._delete_idle(entry)
        except Exception as error:
            failure = failure or error
        if failure is None:
            return
        if propagate:
            raise failure
        # Renewal has stopped, so the broker destroys it when its lease lapses.
        _LOGGER.warning(
            "Destroying idle brokered sandbox %s failed (%s); its lease will lapse.",
            entry.sandbox.id,
            type(failure).__name__,
        )

    @staticmethod
    async def _delete_idle(entry: _IdleSandbox) -> Exception | None:
        """Delete the sandbox and record the disposal. Returns the failure, if it failed."""

        try:
            # The broker that allocated it, which in a shared pool may be another factory's.
            record = await entry.broker.destroy(entry.sandbox.id)
        except SandboxNotFoundError:
            entry.observe("pool_disposal", "not_found")
        except asyncio.CancelledError:
            entry.observe("pool_disposal", "unconfirmed")
            raise
        except Exception as error:
            entry.observe("pool_disposal", "unconfirmed")
            return error
        else:
            entry.observe(
                "pool_disposal", "destroyed" if record.status == "destroyed" else "requested"
            )
        return None

    def _releaser(
        self, key: tuple[str, str, str]
    ) -> Callable[[BrokeredSandboxRunner], Awaitable[None]]:
        async def release(runner: BrokeredSandboxRunner) -> None:
            await self._return_sandbox(runner, key)

        return release

    def _reusable(self, sandbox: SandboxRecord, keeper: SandboxLeaseKeeper) -> bool:
        """Whether the lease is still renewed and the sandbox has lifetime left for a session."""

        reuse = self.reuse
        if reuse is None or keeper.lost is not None or not keeper.running:
            return False
        if sandbox.max_expires_at is None:
            return True
        remaining = (sandbox.max_expires_at - datetime.now(UTC)).total_seconds()
        return remaining >= reuse.min_lifetime_seconds

    def _require_transfer_capacity(self, sandbox: SandboxRecord) -> None:
        """Refuse a sandbox that can't move files, or the largest one explicit limits allow."""

        staged = require_staged_copies(sandbox)
        if self._max_file_bytes_follow_sandbox:
            return
        needed = self.transfer_limits.max_file_bytes + STAGED_FILE_OVERHEAD_BYTES
        if staged.max_bytes < needed:
            raise RuntimeError(
                f"transfer_limits.max_file_bytes={self.transfer_limits.max_file_bytes} needs "
                f"staged copies of at least {needed} bytes, and this sandbox's carry at most "
                f"{staged.max_bytes} (its staged_copies.max_bytes)."
            )

    def _require_registry_sandbox(self, sandbox: SandboxRecord) -> None:
        """Refuse a sandbox that isn't the image and registry allowlist the profile admits."""

        if (
            sandbox.image != self.image
            or sandbox.egress.mode != "allowlist"
            or tuple(sorted(sandbox.egress.hosts or ())) != self.egress_hosts
        ):
            raise CodingToolchainError(
                "sandbox_network_unverified",
                "The broker reports another image or network than the generic image and "
                "package-registry allowlist this session asked for.",
            )

    async def _allocate(self, request: EnvironmentFactoryRequest) -> SandboxRecord:
        scope = sha256(f"{request.session_id}\0{request.environment_name}".encode()).hexdigest()[
            :32
        ]
        # Fresh per allocation: the key only makes this create's retries idempotent.
        idempotency_key = f"cayu-{scope}-{secrets.token_hex(8)}"
        labels = {
            **self.labels,
            "cayu.environment": request.environment_name[:200],
            "cayu.session": scope,
        }
        sandbox = await self.broker.create(
            idempotency_key=idempotency_key,
            image=self.image,
            egress_mode=self.egress,
            egress_hosts=self.egress_hosts,
            git_repositories=self.git_repositories,
            npm_packages=self.npm_packages,
            lease_seconds=self.lease_seconds,
            labels=labels,
            queue_seconds=self.queue_seconds,
            keep_free=self.keep_free,
            memory_mib=self.memory_mib,
            # What Cloud records the sandbox was for; the client adds the process's Release.
            provenance=SandboxProvenance(session_id=request.session_id, task_id=current_task_id()),
        )
        # The runtime runs a follow-up turn's create under the reconnect phase.
        phase = (
            EnvironmentLifecyclePhase.FACTORY_RECONNECT
            if request.operation is EnvironmentFactoryOperation.RECONNECT
            else EnvironmentLifecyclePhase.FACTORY_PROVISIONING
        )
        try:
            return await self._await_ready(sandbox, phase=phase)
        except BaseException as original:
            await self._discard(sandbox, None, None, original)
            raise

    async def _await_ready(
        self, sandbox: SandboxRecord, *, phase: EnvironmentLifecyclePhase
    ) -> SandboxRecord:
        # Time in the queue comes before provisioning, which ready_timeout_s bounds.
        ready = self.broker.wait_until_ready(
            sandbox.id, timeout_s=self.ready_timeout_s + self.queue_seconds
        )
        if sandbox.queued_until is None:
            return await ready
        _LOGGER.info(
            "Brokered sandbox %s waits in Cayu Cloud's queue for capacity, at most until %s.",
            sandbox.id,
            sandbox.queued_until.isoformat(),
        )
        reporter = current_environment_lifecycle_progress_reporter()
        if reporter is None:
            return await ready
        return await _await_beside(
            ready,
            report_sandbox_queue_position(
                self.broker,
                sandbox.id,
                reporter=reporter,
                phase=phase,
                poll_interval_s=_QUEUE_POLL_INTERVAL_SECONDS,
                heartbeat_s=_QUEUE_HEARTBEAT_SECONDS,
            ),
        )

    async def _discard(
        self,
        sandbox: SandboxRecord,
        keeper: SandboxLeaseKeeper | None,
        runner: BrokeredSandboxRunner | None,
        original: BaseException,
    ) -> None:
        try:
            if runner is not None:
                await runner.close()
            else:
                try:
                    if keeper is not None:
                        await keeper.stop()
                finally:
                    await self.broker.destroy(sandbox.id)
        except (Exception, asyncio.CancelledError) as cleanup_error:
            original.add_note(
                f"Destroying sandbox {sandbox.id} also failed ({type(cleanup_error).__name__}); "
                "the broker destroys it when its lease lapses."
            )

    def _max_file_bytes(self, sandbox: SandboxRecord) -> int:
        """The largest file one session moves through this sandbox."""

        limits = self.transfer_limits
        if not self._max_file_bytes_follow_sandbox:
            return limits.max_file_bytes
        # A file moves alone as one staged copy, beside its tar framing.
        staged = require_staged_copies(sandbox)
        return min(staged.max_bytes - STAGED_FILE_OVERHEAD_BYTES, limits.max_total_bytes)

    def _source_copy_authority(
        self, request: EnvironmentFactoryRequest
    ) -> CodingProductSourceCopyAuthority | None:
        """The coding-product authority a run's request carries, checked against this factory."""

        authority = source_copy_authority_from_metadata(request.metadata)
        if authority is None:
            return None
        if authority.source_workspace_id != self.source_workspace.id:
            raise RuntimeError(
                "Brokered coding source-copy authority names another source workspace."
            )
        if not self.git_baseline:
            raise RuntimeError(
                "A coding-product run needs the sandbox Git baseline; this factory has "
                "git_baseline=False."
            )
        if self.workspace_setup_commands:
            raise RuntimeError(
                "A coding-product run can't be combined with workspace_setup_commands, "
                "which would change its admitted baseline."
            )
        changed = _non_default_copy_options(self)
        changed.pop("copy_back_scope", None)
        if self.sync_back == "never":
            changed["sync_back"] = self.sync_back
        if changed:
            raise RuntimeError(
                "A coding-product run copies in the whole admitted source and publishes it "
                "revision-checked, deletions included; this factory sets "
                + ", ".join(changed)
                + "."
            )
        return authority

    def _binding(
        self,
        sandbox: SandboxRecord,
        *,
        reset_workspace: bool = False,
        reuse_key: tuple[str, str, str] | None = None,
        source_copy_authority: CodingProductSourceCopyAuthority | None = None,
        dependency_installer: CodingDependencyInstaller | None = None,
    ) -> BrokeredSandboxCodingBinding:
        limits = self.transfer_limits
        excluded = self._excluded
        excluded_patterns = self._excluded_patterns

        def target_plan(context: SyncBindingContext) -> SyncTargetWorkspacePlan:
            runner = context.runner
            if not isinstance(runner, BrokeredSandboxRunner) or context.session_id is None:
                raise RuntimeError("A brokered coding target needs the session's sandbox runner.")
            return SyncTargetWorkspacePlan(
                workspace=BrokeredSandboxWorkspace(
                    runner,
                    workspace_id=f"brokered-sandbox:{context.session_id}",
                    excluded_directory_names=excluded,
                    excluded_path_patterns=excluded_patterns,
                )
            )

        return BrokeredSandboxCodingBinding(
            target_workspace_plan_factory=target_plan,
            max_files=limits.max_files,
            max_file_bytes=self._max_file_bytes(sandbox),
            max_total_bytes=limits.max_total_bytes,
            max_archive_bytes=limits.max_archive_bytes,
            clean_target="always",
            sync_back=self.sync_back,
            pattern=self.pattern,
            copy_back_pattern=self.copy_back_pattern,
            delete_missing=self.delete_missing,
            source_conflict_policy=self.source_conflict_policy,
            copy_back_scope=self.copy_back_scope,
            preserve_git_modes=True,
            staging_capacity=self.staging_capacity,
            git_baseline=self.git_baseline,
            workspace_setup_commands=self.workspace_setup_commands,
            setup_command_timeout_s=self.setup_command_timeout_s,
            workspace_repository=self.workspace_repository,
            release_sandbox=None if reuse_key is None else self._releaser(reuse_key),
            # A reused sandbox already holds an earlier copy; send only what differs.
            # Telling what differs needs the source revisions, which only this policy takes.
            copy_in_scope=(
                "changed"
                if reset_workspace and self.source_conflict_policy == "require_revision"
                else "all"
            ),
            reset_sandbox_workspace=reset_workspace,
            source_copy_authority=source_copy_authority,
            dependency_installer=dependency_installer,
        )


async def _ignore_generated_paths(runner: BrokeredSandboxRunner, target: RunnerWorkspace) -> None:
    """Keep what installs and checks generate out of the ephemeral repository's status.

    Only paths the workspace excludes, so nothing Git ignores here could have
    been published.
    """

    from cayu.workspaces.base import _SYNC_BIND_SEAL_FILENAME

    lines = (
        f"/{_SYNC_BIND_SEAL_FILENAME}",
        *generated_path_ignores(target.excluded_directory_names, target.excluded_path_patterns),
    )
    result = await runner.exec_system(
        ExecCommand.process(
            "/bin/sh",
            "-c",
            'mkdir -p .git/info && printf "%s\\n" "$@" > .git/info/exclude',
            "cayu-git-exclude",
            *lines,
        ),
        cwd=target.runner_cwd,
        env_remove=GIT_ENV_REMOVE,
        timeout_s=60,
        output_limit_bytes=4096,
    )
    if result.exit_code != 0 or result.timed_out or result.cancelled:
        raise RuntimeError("The coding sandbox could not exclude generated paths from Git.")


async def _reset_sandbox_workspace(
    runner: BrokeredSandboxRunner, cwd: str, keep: frozenset[str], *, python: str
) -> tuple[int, frozenset[str]]:
    """Remove everything in a reused sandbox's workspace but ``keep``, in one command.

    Returns how many files went and the paths kept. When the kept paths don't
    fit in one command's stdin, or the command found some of them no longer as
    measured, the workspace is emptied instead and copy-in sends everything.
    """

    # ASCII, so the guest reads it whatever its locale.
    payload = json.dumps(sorted(keep))
    if len(payload.encode()) > MAX_COMMAND_STDIN_BYTES - _WORKSPACE_RESET_STDIN_MARGIN_BYTES:
        keep, payload = frozenset(), "[]"
    removed, kept = await _run_workspace_reset(runner, cwd, payload, python=python)
    if kept != len(keep):
        more, _ = await _run_workspace_reset(runner, cwd, "[]", python=python)
        return removed + more, frozenset()
    return removed, keep


async def _run_workspace_reset(
    runner: BrokeredSandboxRunner, cwd: str, payload: str, *, python: str
) -> tuple[int, int]:
    result = await runner.exec_system(
        # Isolated, so nothing a session left in the workspace shadows its imports.
        ExecCommand.process(python, "-I", "-c", _WORKSPACE_RESET_PROGRAM),
        cwd=cwd,
        stdin=payload,
        timeout_s=_WORKSPACE_RESET_TIMEOUT_SECONDS,
        output_limit_bytes=4096,
    )
    counts: Any = None
    if result.exit_code == 0 and not result.timed_out:
        with contextlib.suppress(ValueError):
            counts = json.loads(result.stdout)
    removed = counts.get("removed") if isinstance(counts, dict) else None
    kept = counts.get("kept") if isinstance(counts, dict) else None
    if type(removed) is not int or type(kept) is not int or removed < 0 or kept < 0:
        raise RuntimeError("The reused brokered sandbox's workspace could not be reset.")
    return removed, kept


async def _await_beside(main: Awaitable[_T], side: Awaitable[None]) -> _T:
    """Await ``main`` while ``side`` runs beside it; an error from ``side`` ends both."""

    main_task = asyncio.ensure_future(main)
    side_task = asyncio.ensure_future(side)
    try:
        done, _ = await asyncio.wait({main_task, side_task}, return_when=asyncio.FIRST_COMPLETED)
        # A side that failed ends main, even when main finished in the same loop turn; one
        # that finished cleanly leaves main running.
        if side_task in done:
            side_task.result()
        return await main_task
    finally:
        for task in (side_task, main_task):
            if not task.done():
                task.cancel()
        # Retrieves every outcome, so none is reported as never retrieved.
        await asyncio.gather(side_task, main_task, return_exceptions=True)


def _env_list(env: Mapping[str, str], name: str) -> tuple[str, ...] | None:
    """A variable's entries, separated by commas or whitespace; ``None`` when it has none."""

    items = tuple(env.get(name, "").replace(",", " ").split())
    return items or None


def _brokered_toolchain_profile(
    profile: object,
    *,
    egress: str,
    egress_hosts: tuple[str, ...] | None,
    setup_commands: tuple[str, ...],
    workspace_setup_commands: tuple[str, ...],
) -> CodingToolchainProfile | None:
    if profile is None:
        return None
    from cayu.environments.docker_toolchains import DockerCodingToolchainProfile

    if type(profile) is DockerCodingToolchainProfile:
        raise TypeError(
            "A brokered sandbox can't verify a Docker image; pass the neutral profile "
            "(profile.coding_toolchain()) instead of a DockerCodingToolchainProfile."
        )
    owned = owned_coding_toolchain_profile(profile)
    if owned.dependency_mode == "repository_locks":
        if egress != "allowlist" or egress_hosts != owned.registry_hosts:
            raise ValueError(
                "A repository_locks toolchain profile may reach the package registries and "
                "nothing else, so a brokered sandbox with one needs egress='allowlist' and "
                "egress_hosts equal to the profile's registry_hosts: "
                + ", ".join(owned.registry_hosts)
                + "."
            )
    elif egress != "none":
        # An allowlist is still network: a profile's checks must not depend on any host.
        raise ValueError(
            "A toolchain profile prohibits the network, so a brokered sandbox with one needs "
            "egress='none'."
        )
    if setup_commands or workspace_setup_commands:
        raise ValueError(
            "A toolchain profile prohibits installing packages at run time, so a brokered "
            "sandbox with one takes no setup_commands or workspace_setup_commands; build "
            "the dependencies into the sandbox image instead."
            if owned.dependency_mode == "image"
            else "A repository_locks toolchain profile installs only what the repository's "
            "locks name, so a brokered sandbox with one takes no setup_commands or "
            "workspace_setup_commands."
        )
    if owned.workspace_path != _TOOLCHAIN_WORKSPACE:
        raise ValueError(
            f"A brokered sandbox's workspace is {_TOOLCHAIN_WORKSPACE}; the toolchain "
            f"profile names {owned.workspace_path}."
        )
    return owned


async def _admit_toolchain(runner: BrokeredSandboxRunner, profile: CodingToolchainProfile) -> None:
    """Bind one allocated sandbox to the profile before anything is copied in."""

    expected_context = profile.trusted_build_context_sha256
    identity = runner.sandbox.image_identity
    if expected_context is not None and (
        identity is None or identity.trusted_build_context_sha256 != expected_context
    ):
        raise CodingToolchainError(
            "toolchain_image_unverified",
            "The brokered sandbox image does not report the trusted build context this "
            "toolchain profile was built from. Catalog images don't carry an application's "
            "dependencies; use an image the broker built from the same coding image inputs "
            "(for example the Release's own image).",
        )
    await run_coding_toolchain_admission_probes(runner, profile)
    try:
        await runner.refresh_execution_admission()
    except SandboxBrokerError:
        raise CodingToolchainError(
            "toolchain_executables_unverified",
            "The brokered sandbox's toolchain executables could not be probed.",
        ) from None
    evidence = runner.execution_admission_candidate().evidence.tool_requirements
    unavailable = tuple(
        executable
        for executable in profile.required_executables
        if evidence is None
        or (claim := evidence.executable_for(executable)) is None
        or claim.state != "live_verified"
    )
    if unavailable:
        raise CodingToolchainError(
            "toolchain_executables_unavailable",
            f"{len(unavailable)} of the toolchain profile's {len(profile.required_executables)} "
            "executables are missing in the brokered sandbox image.",
            paths=unavailable,
        )


def _non_default_copy_options(
    factory: BrokeredSandboxCodingEnvironmentFactory,
) -> dict[str, str | bool | None]:
    """The binding's options this factory was given another value for than its default."""

    defaults: dict[str, str | bool | None] = {
        "pattern": "**/*",
        "copy_back_pattern": None,
        "delete_missing": True,
        "source_conflict_policy": "require_revision",
        "copy_back_scope": "changed",
    }
    return {
        name: value
        for name, default in defaults.items()
        if (value := getattr(factory, name)) != default
    }


def _configuration_fingerprint(factory: BrokeredSandboxCodingEnvironmentFactory) -> str:
    limits = factory.transfer_limits
    material: dict[str, Any] = {
        "schema": "cayu.brokered_sandbox_coding_environment.v1",
        "image": factory.image,
        "egress": factory.egress,
        "sync_back": factory.sync_back,
        "git_baseline": factory.git_baseline,
        "transfer_limits": {
            "max_files": limits.max_files,
            # Without explicit limits it follows each sandbox's staged copies.
            "max_file_bytes": (
                "sandbox" if factory._max_file_bytes_follow_sandbox else limits.max_file_bytes
            ),
            "max_total_bytes": limits.max_total_bytes,
            "max_archive_bytes": limits.max_archive_bytes,
        },
        "excluded_directory_names": list(factory._excluded),
        "excluded_path_patterns": list(factory._excluded_patterns),
        "setup_commands_sha256": setup_commands_sha256(factory.setup_commands),
        "workspace_setup_commands_sha256": setup_commands_sha256(factory.workspace_setup_commands),
        "toolchain_profile_fingerprint": (
            None if factory.toolchain_profile is None else factory.toolchain_profile.fingerprint
        ),
    }
    if factory.egress_hosts is not None:
        # Only allowlist names hosts; the other modes keep their earlier fingerprint.
        material["egress_hosts"] = list(factory.egress_hosts)
    if factory.git_repositories is not None:
        material["git_repositories"] = list(factory.git_repositories)
    if factory.npm_packages is not None:
        material["npm_packages"] = list(factory.npm_packages)
    if factory.memory_mib is not None:
        # Left out when not asked for, so such a factory keeps its earlier fingerprint.
        material["memory_mib"] = factory.memory_mib
    # Left out at their defaults too, for the same reason.
    material.update(_non_default_copy_options(factory))
    if factory.reuse is not None:
        # A reused sandbox keeps what earlier sessions left outside its workspace.
        material["reuse"] = {
            "max_idle": factory.reuse.max_idle,
            "idle_seconds": factory.reuse.idle_seconds,
            "min_lifetime_seconds": factory.reuse.min_lifetime_seconds,
        }
        if factory.reuse_pool is not None:
            # In a shared pool, one may also come from another environment's session.
            material["reuse"]["shared_pool"] = True
            if factory.reuse_pool.share_across_agents:
                # And from another Agent's.
                material["reuse"]["shared_across_agents"] = True
    return (
        "sha256:"
        + sha256(
            canonical_durable_json_bytes(material, "brokered_sandbox_coding_configuration")
        ).hexdigest()
    )


def _sandbox_fingerprint(factory: BrokeredSandboxCodingEnvironmentFactory) -> str:
    """What makes a kept sandbox fit another factory's session in a shared pool.

    The broker it lives in and the credential its lease is renewed with, how it
    was allocated and set up, and how its lease is kept; not the source, the
    copy-in or what runs in ``/workspace``, which every session resets.
    """

    material = {
        "schema": "cayu.brokered_sandbox_reuse_fit.v1",
        "api_url": factory.broker.settings.api_url,
        "application_id": factory.broker.settings.application_id,
        # The kept lease keeper renews with the credential it was allocated with.
        "token_sha256": sha256(factory.broker.settings.token.encode()).hexdigest(),
        "image": factory.image,
        "egress": factory.egress,
        "egress_hosts": None if factory.egress_hosts is None else list(factory.egress_hosts),
        "git_repositories": (
            None if factory.git_repositories is None else list(factory.git_repositories)
        ),
        "npm_packages": None if factory.npm_packages is None else list(factory.npm_packages),
        "lease_seconds": factory.lease_seconds,
        "renew_every_s": factory.renew_every_s,
        "setup_commands_sha256": setup_commands_sha256(factory.setup_commands),
        "toolchain_profile_fingerprint": (
            None if factory.toolchain_profile is None else factory.toolchain_profile.fingerprint
        ),
    }
    if factory.memory_mib is not None:
        material["memory_mib"] = factory.memory_mib
    return (
        "sha256:"
        + sha256(canonical_durable_json_bytes(material, "brokered_sandbox_reuse_fit")).hexdigest()
    )


@dataclass(frozen=True)
class BrokeredCodingBackendOptions:
    """How the ``cayu-cloud`` coding backend asks Cayu Cloud's broker for sandboxes.

    The toolchain profile decides the network: ``egress="none"`` for an
    image-bound one, and an allowlist of its package registries for a
    ``repository_locks`` one, which also asks for a generic image such as
    ``coding-python``. No other network is offered here. ``image`` names the
    catalog entry, or the image a broker builds for the application (for
    example ``"release"``). ``broker`` reuses
    an existing client, which stays open for its owner to close; otherwise one
    is made from the ``CAYU_CLOUD_*`` variables, shared by every workspace the
    backend serves, and closed once each of their factories has closed, as an
    app's ``aclose()`` closes the factories registered with it.
    """

    image: str = DEFAULT_IMAGE
    lease_seconds: int = DEFAULT_LEASE_SECONDS
    transfer_limits: SandboxWorkspaceTransferLimits | None = None
    broker: SandboxBrokerClient | None = None
    labels: Mapping[str, str] | None = None
    git_baseline: bool = True
    #: How long a create may wait in Cloud's queue for capacity (see the factory).
    queue_seconds: int = 0
    #: Keep sandboxes between sessions (see the factory); ``None`` destroys each.
    reuse: BrokeredSandboxReuse | None = None
    #: The memory each sandbox asks for, in MiB (see the factory); ``None`` leaves it to Cloud.
    memory_mib: int | None = None
    #: Private npm packages a ``repository_locks`` install reads with the Agent's credentials
    #: in Cloud, ``host/@scope/name`` (see the factory); ``None`` when it needs none. An
    #: image-bound profile installs nothing and ignores it, since one process, with one
    #: ``CAYU_CLOUD_SANDBOX_NPM_PACKAGES``, may build a backend for each kind.
    npm_packages: Sequence[str] | None = None

    def __post_init__(self) -> None:
        if type(self.image) is not str or not self.image.strip():
            raise ValueError("image must name a sandbox catalog entry.")
        validate_lease_seconds(self.lease_seconds)
        if self.broker is not None and not isinstance(self.broker, SandboxBrokerClient):
            raise TypeError("broker must be a SandboxBrokerClient or None.")
        if type(self.git_baseline) is not bool:
            raise TypeError("git_baseline must be a bool.")
        validate_queue_seconds(self.queue_seconds)
        validate_memory_mib(self.memory_mib)
        if self.npm_packages is not None:
            object.__setattr__(self, "npm_packages", validate_npm_packages(self.npm_packages))
        if self.reuse is not None and type(self.reuse) is not BrokeredSandboxReuse:
            raise TypeError("reuse must be a BrokeredSandboxReuse or None.")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> BrokeredCodingBackendOptions:
        """Read ``CAYU_CLOUD_SANDBOX_IMAGE``, ``CAYU_CLOUD_SANDBOX_LEASE_SECONDS`` and
        ``CAYU_CLOUD_SANDBOX_NPM_PACKAGES``.

        ``CAYU_CLOUD_SANDBOX_EGRESS``, when set, must be ``none``, and
        ``CAYU_CLOUD_SANDBOX_EGRESS_HOSTS`` must be unset: the toolchain prohibits
        the network, an allowlist included.
        """

        env = os.environ if environ is None else environ
        egress = env.get(BROKERED_SANDBOX_EGRESS_ENV, "").strip()
        if egress not in ("", "none"):
            raise ValueError(
                f"{BROKERED_SANDBOX_EGRESS_ENV}={egress} conflicts with the coding toolchain, "
                "which prohibits the network; set it to 'none' or leave it unset."
            )
        if _env_list(env, BROKERED_SANDBOX_EGRESS_HOSTS_ENV) is not None:
            raise ValueError(
                f"{BROKERED_SANDBOX_EGRESS_HOSTS_ENV} conflicts with the coding toolchain, "
                "which prohibits the network; leave it unset."
            )
        if _env_list(env, BROKERED_SANDBOX_GIT_REPOSITORIES_ENV) is not None:
            raise ValueError(
                f"{BROKERED_SANDBOX_GIT_REPOSITORIES_ENV} conflicts with the coding toolchain, "
                "which prohibits the network; leave it unset."
            )
        lease_text = env.get(BROKERED_SANDBOX_LEASE_ENV, "").strip()
        try:
            lease_seconds = int(lease_text) if lease_text else DEFAULT_LEASE_SECONDS
        except ValueError:
            raise ValueError(f"{BROKERED_SANDBOX_LEASE_ENV} must be an integer.") from None
        return cls(
            image=env.get(BROKERED_SANDBOX_IMAGE_ENV, "").strip() or DEFAULT_IMAGE,
            lease_seconds=lease_seconds,
            npm_packages=_env_list(env, BROKERED_SANDBOX_NPM_PACKAGES_ENV),
        )


class _OwnedBroker:
    """A broker client Cayu made for its factories, and the factories built on it.

    The client closes once every factory still alive has closed its idle
    resources, which an app's ``aclose()`` does for the factories registered
    with it. A factory may still have sessions then, and may get more: their
    requests work, and the client keeps no connection after them. Factories are held weakly, so one dropped without closing (an
    unregistered environment) doesn't keep the client open. Copies made by
    ``with_source_workspace`` aren't tracked: they share the client while their
    original lives.
    """

    def __init__(self, client: SandboxBrokerClient) -> None:
        self.client = client
        self._open: weakref.WeakSet[BrokeredSandboxCodingEnvironmentFactory] = weakref.WeakSet()

    def track(self, factory: BrokeredSandboxCodingEnvironmentFactory) -> None:
        factory._owned_broker = self
        self.client._keep_connections = True
        self._open.add(factory)

    async def factory_closed(self, factory: BrokeredSandboxCodingEnvironmentFactory) -> None:
        if factory not in self._open:
            return  # Closed already.
        if len(self._open) == 1:
            # Forgotten only once closed, so a close that failed is retried.
            await self.client._close_when_idle()
        self._open.discard(factory)


def brokered_coding_backend(context: Any) -> Any:
    """Build the ``cayu-cloud`` coding backend from a ``CodingBackendContext``."""

    from cayu.environments.coding_backends import (
        CLOUD_CODING_BACKEND,
        CodingBackend,
        CodingBackendContext,
    )

    if type(context) is not CodingBackendContext:
        raise TypeError("context must be a CodingBackendContext.")
    options = context.options
    if options is None:
        options = BrokeredCodingBackendOptions.from_env(context.environ)
    if type(options) is not BrokeredCodingBackendOptions:
        raise TypeError("options['cayu-cloud'] must be BrokeredCodingBackendOptions or omitted.")
    profile = context.toolchain_profile
    # Refuse a profile the broker can't host before any workspace is registered.
    repository_locks = profile.dependency_mode == "repository_locks"
    if repository_locks and context.environ.get(BROKERED_SANDBOX_EGRESS_ENV, "").strip():
        raise ValueError(
            f"{BROKERED_SANDBOX_EGRESS_ENV} conflicts with a repository_locks toolchain, whose "
            "sandboxes reach its package registries and nothing else; leave it unset."
        )
    egress: SandboxEgressMode = "allowlist" if repository_locks else "none"
    egress_hosts = profile.registry_hosts if repository_locks else None
    npm_packages = None
    if repository_locks and options.npm_packages is not None:
        npm_packages = tuple(options.npm_packages)
        validate_npm_egress(npm_packages, egress, egress_hosts)
    _brokered_toolchain_profile(
        profile,
        egress=egress,
        egress_hosts=egress_hosts,
        setup_commands=(),
        workspace_setup_commands=(),
    )
    # One client for every workspace of this process: it holds the broker's connections.
    # A client passed in stays with its owner; one made here closes with its factories.
    broker = options.broker
    owned = None
    if broker is None:
        broker = SandboxBrokerClient.from_env(context.environ)
        owned = _OwnedBroker(broker)

    def build_factory(
        source_workspace: LocalWorkspace,
        *,
        artifact_store: ArtifactStore | None = None,
        knowledge_store: KnowledgeStore | None = None,
        knowledge_access_scope: KnowledgeAccessScope | None = None,
    ) -> BrokeredSandboxCodingEnvironmentFactory:
        factory = BrokeredSandboxCodingEnvironmentFactory(
            broker=broker,
            source_workspace=source_workspace,
            egress=egress,
            egress_hosts=egress_hosts,
            image=options.image,
            lease_seconds=options.lease_seconds,
            labels=options.labels,
            transfer_limits=options.transfer_limits,
            git_baseline=options.git_baseline,
            toolchain_profile=profile,
            queue_seconds=options.queue_seconds,
            memory_mib=options.memory_mib,
            npm_packages=npm_packages,
            reuse=options.reuse,
            # For the tools, which run in the Agent process; the sandbox never holds it.
            artifact_store=artifact_store,
            knowledge_store=knowledge_store,
            knowledge_access_scope=knowledge_access_scope,
        )
        if owned is not None:
            owned.track(factory)
        return factory

    return CodingBackend(
        name=CLOUD_CODING_BACKEND,
        candidate=BROKERED_SANDBOX_CANDIDATE,
        toolchain_profile=profile,
        build_factory=build_factory,
        metadata={
            "execution_kind": (
                "trusted_repository_registry_sandbox"
                if repository_locks
                else "trusted_repository_brokered_sandbox"
            ),
            "sandbox_image": options.image,
            **(
                {"network": "package_registries", "network_hosts": list(profile.registry_hosts)}
                if repository_locks
                else {}
            ),
        },
    )
