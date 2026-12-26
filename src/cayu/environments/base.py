from __future__ import annotations

from collections.abc import Iterable
from enum import Enum
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from cayu._validation import (
    copy_durable_metadata,
    require_clean_nonblank,
    require_durable_clean_nonblank,
    require_durable_nonblank,
    require_unicode_scalar_text,
)
from cayu.artifacts import ArtifactStore
from cayu.environments.bindings import WorkspaceBinding
from cayu.environments.lifecycle import (
    EnvironmentLifecyclePolicy,
    copy_environment_lifecycle_policy,
)
from cayu.environments.snapshots import ExecutionSnapshotAdapter, ExecutionSnapshotCapability
from cayu.mcp.base import McpServerSpec, copy_mcp_server_spec
from cayu.proxies import CredentialProxy
from cayu.runners import Runner
from cayu.runtime.execution_identity import (
    ExecutionProfileBehaviorIdentity,
    copy_execution_profile_behavior_identity,
)
from cayu.vaults import ResolvedSecret, SecretRef, Vault, VaultError
from cayu.workspaces import Workspace
from cayu.workspaces.branches import WorkspaceBranchLimits
from cayu.workspaces.checkpoints import WorkspaceCheckpointPolicy
from cayu.workspaces.git_revisions import (
    GitRevision,
    GitRevisionFileProblem,
    repository_path,
)

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.scopes import KnowledgeAccessScope
else:
    KnowledgeAccessScope = Any
    KnowledgeStore = Any


class NoEnvironment(Enum):
    """Type of ``NO_ENVIRONMENT``, the explicit choice to run without an environment."""

    NO_ENVIRONMENT = "no_environment"

    def __repr__(self) -> str:
        return "NO_ENVIRONMENT"


NO_ENVIRONMENT: Final = NoEnvironment.NO_ENVIRONMENT
"""Run without an environment, even when the application registers a default one.

Pass it as ``register_agent(..., environment_name=NO_ENVIRONMENT)`` so the agent's
new runs get no workspace, runner or sandbox unless a request names one.
"""

DEFAULT_WORKSPACE_INSTRUCTION_PATHS = ("AGENTS.md", ".cayu/AGENTS.md")
DEFAULT_WORKSPACE_INSTRUCTIONS_MAX_BYTES = 32 * 1024
_KNOWLEDGE_STORE_METHODS = (
    "create_entry",
    "append_entry_revision",
    "get_entry",
    "transition_entry_status",
    "delete_entry",
    "read_chunks",
    "search",
    "list_entries",
)


class ForkWorkspacePolicy(BaseModel):
    """The application's bounds for the workspace branches of this environment's isolated forks.

    ``limits`` is every isolated fork branch's ``WorkspaceBranchLimits``; its
    ``max_active_branches`` caps the live branches of the workspace as a whole.
    ``max_live_forks_per_source`` caps the live isolated forks of one source session.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    limits: WorkspaceBranchLimits = Field(default_factory=WorkspaceBranchLimits)
    max_live_forks_per_source: StrictInt = Field(default=4, ge=1, le=256)


class EnvironmentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None
    lifecycle_policy: EnvironmentLifecyclePolicy | None = None
    workspace_checkpoint_policy: WorkspaceCheckpointPolicy | None = None
    # None gives isolated forks ``ForkWorkspacePolicy()``; fork requests can't set it.
    fork_workspace_policy: ForkWorkspacePolicy | None = None

    @field_validator("workspace_checkpoint_policy", mode="before")
    @classmethod
    def copy_workspace_checkpoint_policy(cls, value: object) -> WorkspaceCheckpointPolicy | None:
        if value is None:
            return None
        if isinstance(value, WorkspaceCheckpointPolicy):
            value = value.model_dump(mode="json")
        return WorkspaceCheckpointPolicy.model_validate(value)

    @field_validator("lifecycle_policy", mode="before")
    @classmethod
    def copy_lifecycle_policy(cls, value: object) -> EnvironmentLifecyclePolicy | None:
        if value is None:
            return None
        if isinstance(value, EnvironmentLifecyclePolicy):
            value = value.model_dump(mode="json")
        return EnvironmentLifecyclePolicy.model_validate(value)

    @model_validator(mode="before")
    @classmethod
    def _reject_live_object_kwargs(cls, data: Any) -> Any:
        # workspace/runner/binding/vault/proxy are live objects passed to
        # Environment(spec, workspace=..., ...), not fields of EnvironmentSpec.
        if isinstance(data, dict):
            misplaced = sorted({"workspace", "runner", "binding", "vault", "proxy"} & set(data))
            if misplaced:
                names = ", ".join(misplaced)
                raise ValueError(
                    f"EnvironmentSpec does not accept {names}; pass it to "
                    f"Environment(spec, {misplaced[0]}=...), not EnvironmentSpec(...)."
                )
        return data

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value)

    @field_validator("name")
    @classmethod
    def validate_nonblank_name(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)


class WorkspaceInstructionsOmission(BaseModel):
    """What the assembled text leaves out: a file, or what follows its first ``shown_bytes``.

    ``total_bytes`` is the file's size when it was read. The other reasons than the
    application's own limit are a ``GitRevisionFile``'s problems.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    reason: Literal["over_total_limit"] | GitRevisionFileProblem
    shown_bytes: int = 0
    total_bytes: int | None = None


class WorkspaceInstructions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    sources: tuple[str, ...] = ("explicit",)
    omitted: tuple[WorkspaceInstructionsOmission, ...] = ()

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        return require_durable_nonblank(value, "content")

    @field_validator("sources", mode="before")
    @classmethod
    def validate_sources(cls, value) -> tuple[str, ...]:
        if isinstance(value, str | bytes):
            sources = (value,)
        else:
            try:
                sources = tuple(value)
            except TypeError as exc:
                raise TypeError("sources must be an iterable of strings.") from exc
        if not sources:
            raise ValueError("sources must contain at least one entry.")
        return tuple(
            require_durable_nonblank(source, f"sources[{index}]")
            for index, source in enumerate(sources)
        )


class WorkspaceInstructionsConfig(BaseModel):
    """Which files are the workspace's instructions, and where they are read.

    ``revision`` reads them from one commit instead of the working files, which are then
    never opened. ``along`` holds the paths of files, a change's for example: ``paths`` are
    looked for in the root and in every directory on the way to each of them, the root first
    and the nearest last, and ``first_found`` takes one file in each directory.
    ``operator_text`` is the application's own and stands in front, marked as not from the
    repository. A file over ``max_bytes`` is an error (``None``: no limit); past
    ``max_total_bytes`` of files the text is cut, which the text and the result both say.
    """

    model_config = ConfigDict(extra="forbid")

    paths: tuple[str, ...] = DEFAULT_WORKSPACE_INSTRUCTION_PATHS
    mode: Literal["first_found", "merge"] = "first_found"
    max_bytes: int | None = DEFAULT_WORKSPACE_INSTRUCTIONS_MAX_BYTES
    revision: GitRevision | None = None
    along: tuple[str, ...] = ()
    operator_text: str | None = None
    max_total_bytes: int | None = None

    @field_validator("paths", mode="before")
    @classmethod
    def validate_paths(cls, value) -> tuple[str, ...]:
        if isinstance(value, str | bytes):
            paths = (value,)
        else:
            try:
                paths = tuple(value)
            except TypeError as exc:
                raise TypeError("paths must be an iterable of strings.") from exc
        if not paths:
            raise ValueError("paths must contain at least one entry.")
        return tuple(
            _validate_workspace_instruction_path(path, field_name=f"paths[{index}]")
            for index, path in enumerate(paths)
        )

    @field_validator("along", mode="before")
    @classmethod
    def validate_along(cls, value) -> tuple[str, ...]:
        try:
            paths = (value,) if isinstance(value, str) else tuple(value)
        except TypeError as exc:
            raise TypeError("along must be an iterable of strings.") from exc
        return tuple(repository_path(path) for path in paths)

    @field_validator("operator_text")
    @classmethod
    def validate_operator_text(cls, value: str | None) -> str | None:
        return None if value is None else require_durable_nonblank(value, "operator_text")

    @field_validator("max_bytes", "max_total_bytes")
    @classmethod
    def validate_max_bytes(cls, value: int | None, info) -> int | None:
        if value is None:
            return None
        if type(value) is not int:
            raise TypeError(f"{info.field_name} must be an integer.")
        if value <= 0:
            raise ValueError(f"{info.field_name} must be greater than zero.")
        return value


WorkspaceInstructionsInput = str | WorkspaceInstructions | WorkspaceInstructionsConfig


class Environment:
    """Execution context an agent session can use.

    The environment is intentionally thin for now. Concrete local, Docker,
    hosted, or customer-hosted environments can bind workspace, runner, vault,
    and MCP services without making those details part of AgentSpec.
    """

    def __init__(
        self,
        spec: EnvironmentSpec,
        *,
        workspace: Workspace | None = None,
        artifact_store: ArtifactStore | None = None,
        runner: Runner | None = None,
        execution_snapshot_adapter: ExecutionSnapshotAdapter | None = None,
        vault: Vault | None = None,
        proxy: CredentialProxy | None = None,
        knowledge_store: KnowledgeStore | None = None,
        knowledge_access_scope: KnowledgeAccessScope | None = None,
        binding: WorkspaceBinding | None = None,
        mcp_servers: Iterable[McpServerSpec] | None = None,
        workspace_instructions: WorkspaceInstructionsInput | None = None,
    ) -> None:
        if not isinstance(spec, EnvironmentSpec):
            raise TypeError("Environment requires an EnvironmentSpec.")
        self.spec = copy_environment_spec(spec)

        if workspace is not None and not isinstance(workspace, Workspace):
            raise TypeError("workspace must be a Workspace.")
        if artifact_store is not None and not isinstance(artifact_store, ArtifactStore):
            raise TypeError("artifact_store must be an ArtifactStore.")
        if artifact_store is not None:
            artifact_store_id = getattr(artifact_store, "id", None)
            if type(artifact_store_id) is not str:
                raise ValueError("`artifact_store.id` must be a string.")
            artifact_store_id = require_clean_nonblank(artifact_store_id, "artifact_store.id")
            require_unicode_scalar_text(artifact_store_id, "artifact_store.id")
        if runner is not None and not isinstance(runner, Runner):
            raise TypeError("runner must be a Runner.")
        if execution_snapshot_adapter is not None and not isinstance(
            execution_snapshot_adapter, ExecutionSnapshotAdapter
        ):
            raise TypeError("execution_snapshot_adapter must be an ExecutionSnapshotAdapter.")
        if (
            execution_snapshot_adapter is not None
            and getattr(execution_snapshot_adapter, "runner", runner) is not runner
        ):
            raise ValueError("Execution snapshot adapter must own this environment's runner.")
        if vault is not None and not isinstance(vault, Vault):
            raise TypeError("vault must be a Vault.")
        if proxy is not None and not isinstance(proxy, CredentialProxy):
            raise TypeError("proxy must be a CredentialProxy.")
        if knowledge_store is not None:
            _validate_knowledge_store(knowledge_store)
        bound_knowledge_access_scope = None
        if knowledge_store is not None:
            bound_scope = getattr(knowledge_store, "bound_access_scope", None)
            if callable(bound_scope):
                bound_knowledge_access_scope = bound_scope()
        if knowledge_store is not None and knowledge_access_scope is None:
            knowledge_access_scope = bound_knowledge_access_scope
        if (knowledge_store is None) != (knowledge_access_scope is None):
            raise ValueError(
                "knowledge_store and knowledge_access_scope must be configured together."
            )
        if (
            knowledge_access_scope is not None
            and bound_knowledge_access_scope is not None
            and _copy_knowledge_access_scope(knowledge_access_scope)
            != _copy_knowledge_access_scope(bound_knowledge_access_scope)
        ):
            raise ValueError(
                "knowledge_access_scope must match the scope bound to knowledge_store."
            )
        if binding is not None and not isinstance(binding, WorkspaceBinding):
            raise TypeError("binding must be a WorkspaceBinding.")

        if mcp_servers is None:
            servers = []
        else:
            if isinstance(mcp_servers, str | bytes):
                raise TypeError("mcp_servers must be an iterable of McpServerSpec.")
            try:
                servers = list(mcp_servers)
            except TypeError as exc:
                raise TypeError("mcp_servers must be an iterable of McpServerSpec.") from exc

        self.workspace = workspace
        self.artifact_store = artifact_store
        self.runner = runner
        self.execution_snapshot_adapter = execution_snapshot_adapter
        self.vault = vault
        self.proxy = proxy
        self._knowledge_store = knowledge_store
        self._knowledge_access_scope = (
            None
            if knowledge_access_scope is None
            else _copy_knowledge_access_scope(knowledge_access_scope)
        )
        self.binding = binding
        self.mcp_servers = tuple(copy_mcp_server_spec(server) for server in servers)
        self.workspace_instructions = copy_workspace_instructions_input(
            workspace_instructions,
        )

    @property
    def execution_snapshot_capability(self) -> ExecutionSnapshotCapability:
        return (
            ExecutionSnapshotCapability()
            if self.execution_snapshot_adapter is None
            else self.execution_snapshot_adapter.capability
        )

    @property
    def knowledge_store(self) -> KnowledgeStore | None:
        """Return the registration-time knowledge store binding.

        The binding is intentionally read-only. Runtime execution profiles and
        isolated intervention admission both authenticate this exact object;
        replacing it after admission would turn those checks into a check/use
        race.
        """

        return self._knowledge_store

    @property
    def knowledge_access_scope(self) -> KnowledgeAccessScope | None:
        """Return a defensive copy of the registration-time access scope."""

        return (
            None
            if self._knowledge_access_scope is None
            else _copy_knowledge_access_scope(self._knowledge_access_scope)
        )

    async def resolve_secret(
        self,
        ref: SecretRef,
        *,
        scope: dict[str, Any] | None = None,
    ) -> ResolvedSecret:
        """Resolve a secret ref through the environment vault."""

        if not isinstance(ref, SecretRef):
            raise TypeError("Environment secret refs must be SecretRef instances.")
        if self.vault is None:
            raise VaultError(f"Environment has no vault configured: {self.spec.name}")
        return await self.vault.resolve(ref, scope=scope)


def copy_environment(environment: Environment) -> Environment:
    if not isinstance(environment, Environment):
        raise TypeError("Environment copies require an Environment.")
    return type(environment)(
        copy_environment_spec(environment.spec),
        workspace=environment.workspace,
        artifact_store=environment.artifact_store,
        runner=environment.runner,
        **(
            {"execution_snapshot_adapter": environment.execution_snapshot_adapter}
            if environment.execution_snapshot_adapter is not None
            else {}
        ),
        vault=environment.vault,
        proxy=environment.proxy,
        knowledge_store=environment.knowledge_store,
        knowledge_access_scope=environment.knowledge_access_scope,
        binding=environment.binding,
        mcp_servers=environment.mcp_servers,
        workspace_instructions=environment.workspace_instructions,
    )


def _validate_knowledge_store(value: Any) -> None:
    for method_name in _KNOWLEDGE_STORE_METHODS:
        if not callable(getattr(value, method_name, None)):
            raise TypeError("knowledge_store must implement KnowledgeStore.")


def _copy_knowledge_access_scope(value: Any) -> Any:
    # Local import avoids the storage package importing runtime/environment
    # modules while cayu.environments itself is still initializing.
    from cayu.knowledge.scopes import copy_knowledge_access_scope

    return copy_knowledge_access_scope(value)


def copy_environment_spec(spec: EnvironmentSpec) -> EnvironmentSpec:
    if not isinstance(spec, EnvironmentSpec):
        raise TypeError("Environment specs must be EnvironmentSpec instances.")
    if type(spec.name) is not str:
        # Exact-type on purpose: str subclasses can override strip()/__eq__
        # and defeat validation (see require_durable_clean_nonblank).
        raise ValueError("`name` must be a string.")
    return type(spec)(
        name=spec.name,
        metadata=copy_durable_metadata(spec.metadata),
        execution_profile_identity=copy_execution_profile_behavior_identity(
            spec.execution_profile_identity
        ),
        lifecycle_policy=copy_environment_lifecycle_policy(spec.lifecycle_policy),
        workspace_checkpoint_policy=spec.workspace_checkpoint_policy,
        fork_workspace_policy=spec.fork_workspace_policy,
    )


def copy_workspace_instructions_input(
    instructions: WorkspaceInstructionsInput | None,
) -> WorkspaceInstructionsInput | None:
    if instructions is None:
        return None
    if isinstance(instructions, WorkspaceInstructions):
        return type(instructions).model_validate(instructions.model_dump())
    if isinstance(instructions, WorkspaceInstructionsConfig):
        return type(instructions).model_validate(instructions.model_dump())
    if isinstance(instructions, str):
        return WorkspaceInstructions(content=str(instructions))
    raise TypeError(
        "workspace_instructions must be a string, WorkspaceInstructions, "
        "WorkspaceInstructionsConfig, or None."
    )


async def load_workspace_instructions(environment: Environment) -> WorkspaceInstructions | None:
    if not isinstance(environment, Environment):
        raise TypeError("Environment instructions require an Environment.")
    instructions = copy_workspace_instructions_input(environment.workspace_instructions)
    if instructions is None:
        return None
    if isinstance(instructions, WorkspaceInstructions):
        return instructions
    if not isinstance(instructions, WorkspaceInstructionsConfig):
        raise TypeError("Invalid workspace_instructions configuration.")
    # Local import: that module builds on the models above.
    from cayu.environments.instructions import read_workspace_instructions

    return await read_workspace_instructions(instructions, workspace=environment.workspace)


def _validate_workspace_instruction_path(path: str, *, field_name: str) -> str:
    path = require_durable_nonblank(path, field_name)
    candidate = PurePosixPath(path)
    if candidate.is_absolute():
        raise ValueError("workspace instruction paths must be relative.")
    if ".." in candidate.parts:
        raise ValueError("workspace instruction paths must stay inside the workspace.")
    return candidate.as_posix()
