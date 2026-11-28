"""Isolated workspace branches for session forks.

A fork that asks for an isolated workspace gets a branch of its source's
workspace, taken from one complete revision observation during the fork. The
branch handle is process-local, so this registry keeps it by child session id.
The child resolves its environment to the branch only through
:meth:`ForkWorkspaceRegistry.scope`; every other binding of an isolated child
fails closed at the environment bind (:meth:`ForkWorkspaceRegistry.bind`).
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from cayu.environments.base import ForkWorkspacePolicy, copy_environment
from cayu.environments.bindings import DeterministicWorkspaceBinding, NativeBinding
from cayu.session_metadata import ISOLATED_WORKSPACE_METADATA_KEY
from cayu.sessions.forks import (
    ForkWorkspaceRefusalReason,
    ForkWorkspaceRefused,
    ForkWorkspaceUnavailable,
)
from cayu.workspaces.branches import (
    WorkspaceBranch,
    WorkspaceBranchClosedError,
    WorkspaceBranchLifecycleStatus,
    WorkspaceBranchLimits,
    WorkspaceBranchOutcomeStatus,
    WorkspaceBranchRequest,
)
from cayu.workspaces.revisions import (
    WorkspaceForkLineage,
    WorkspaceForkLineageStatus,
    WorkspaceRevisionObservationLimits,
    observe_deterministic_workspace,
)

if TYPE_CHECKING:
    from cayu._application_environment_registry import ApplicationEnvironmentRegistry
    from cayu.events import Event
    from cayu.runtime import _runtime_records as runtime_records
    from cayu.sessions.records import Session
    from cayu.sessions.store import SessionStore
    from cayu.workspaces.base import Workspace

FORK_WORKSPACE_BRANCH_PAYLOAD_KEY = "workspace_branch_id"
FORK_WORKSPACE_OBSERVER = "cayu-session-fork"
_ISOLATED_DETAIL_CODE = "isolated_workspace_branch"
_SUPPORTED_BINDINGS = (NativeBinding, DeterministicWorkspaceBinding)
_CREATION_REFUSALS = {
    WorkspaceBranchOutcomeStatus.CONFLICTED: ForkWorkspaceRefusalReason.BRANCH_CONFLICTED,
    WorkspaceBranchOutcomeStatus.UNSUPPORTED: ForkWorkspaceRefusalReason.BRANCH_UNSUPPORTED,
    WorkspaceBranchOutcomeStatus.RESOURCE_EXHAUSTED: (
        ForkWorkspaceRefusalReason.BRANCH_RESOURCE_EXHAUSTED
    ),
}


@dataclass(frozen=True, slots=True)
class ForkWorkspaceEntry:
    """One fork's live branch: what the child runs on instead of the source."""

    child_session_id: str
    source_session_id: str
    environment_name: str
    source_workspace: Workspace
    branch: WorkspaceBranch
    baseline_revision: str

    @property
    def branch_id(self) -> str:
        return self.branch.branch_id

    @property
    def active(self) -> bool:
        return self.branch.lifecycle_status is WorkspaceBranchLifecycleStatus.ACTIVE


class ForkWorkspaceRegistry:
    """Process-local fork branches keyed by child session id."""

    def __init__(self) -> None:
        self._entries: dict[str, ForkWorkspaceEntry] = {}
        # Forks admitted but not yet published, child -> source, counted against the cap.
        self._reserved: dict[str, str] = {}
        # Sessions bound to a fork's branch (session -> fork), and forks whose branch is
        # being published or discarded: the exclusion between the two. A use is taken where
        # the environment lifecycle binds a session to the branch and released where that
        # binding ends, so every session that can write through the branch holds one.
        self._bound: dict[str, str] = {}
        self._closing: set[str] = set()

    def begin_close(self, child_session_id: str) -> None:
        """Stop new binds to the fork's branch, or refuse while any session is bound to it."""

        if child_session_id in self._bound.values():
            raise RuntimeError(
                "The fork or a session below it is running on its branch; publish or discard "
                "it once they stop."
            )
        if child_session_id in self._closing:
            raise RuntimeError("The fork's branch is already being published or discarded.")
        self._closing.add(child_session_id)

    def end_close(self, child_session_id: str) -> None:
        self._closing.discard(child_session_id)

    def bind(
        self,
        session: Session,
        registered_environment: runtime_records.RegisteredEnvironment,
    ) -> ForkWorkspaceUnavailable | None:
        """Admit binding ``session`` to its fork's live branch, taking one use of it.

        A session that is not an isolated fork or below one, in another environment,
        needs nothing. Any other bind must be to the fork's live branch that this
        process holds and is not closing, or it is refused.
        """

        lineage = isolated_lineage(session)
        if lineage is None or lineage[2] != registered_environment.spec.name:
            return None
        entry = self._entries.get(lineage[0])
        workspace = registered_environment.environment.workspace
        if (
            entry is None
            or lineage[0] in self._closing
            or not entry.active
            or workspace is not entry.branch
            or entry.branch_id != lineage[1]
        ):
            return ForkWorkspaceUnavailable(session.id)
        self._bound[session.id] = entry.child_session_id
        return None

    def unbind(self, session_id: str) -> None:
        """End the session's use of a fork branch; a session without one is a no-op."""

        self._bound.pop(session_id, None)

    def reserve(self, child_session_id: str, source_session_id: str, cap: int) -> None:
        """Count one more live isolated fork of the source, or refuse past ``cap``."""

        if child_session_id in self._reserved:
            return
        live = sum(
            entry.active and entry.source_session_id == source_session_id
            for entry in self._entries.values()
        ) + sum(source == source_session_id for source in self._reserved.values())
        if live >= cap:
            raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.FORK_LIMIT_REACHED)
        self._reserved[child_session_id] = source_session_id

    def release(self, child_session_id: str) -> None:
        self._reserved.pop(child_session_id, None)

    def get(self, child_session_id: str) -> ForkWorkspaceEntry | None:
        return self._entries.get(child_session_id)

    def list(self) -> tuple[ForkWorkspaceEntry, ...]:
        return tuple(self._entries.values())

    def add(self, entry: ForkWorkspaceEntry) -> None:
        if entry.child_session_id in self._entries:
            raise RuntimeError("A fork already holds an isolated workspace branch.")
        self._entries[entry.child_session_id] = entry
        self.release(entry.child_session_id)

    def remove(self, child_session_id: str) -> ForkWorkspaceEntry | None:
        return self._entries.pop(child_session_id, None)

    async def discard(self, child_session_id: str) -> None:
        """Roll back and forget one fork's branch, releasing its active-branch slot."""

        entry = self.remove(child_session_id)
        if entry is not None:
            await _roll_back(entry.branch)

    async def discard_deleted(self, session_store: SessionStore) -> None:
        """Discard the branches of forks whose sessions no longer exist."""

        for entry in self.list():
            if await session_store.load(entry.child_session_id) is None:
                await self.discard(entry.child_session_id)

    async def scope(
        self,
        session: Session | None,
        *,
        environments: ApplicationEnvironmentRegistry,
        required: bool = True,
    ) -> Callable[[], AbstractContextManager[None]] | None:
        """Return a scope factory that resolves the session's environment to its branch.

        The branch is the session's own when it is an isolated fork, or its
        nearest isolated ancestor's when it runs in that fork's environment.
        Other sessions get ``None``. When this process does not hold the live
        branch, ``required`` raises ``ForkWorkspaceUnavailable``; otherwise the
        session gets ``None`` and its binding fails closed later.
        """

        lineage = None if session is None else isolated_lineage(session)
        if session is None or lineage is None or lineage[2] != session.environment_name:
            return None
        entry = self.get(lineage[0])
        shared = None if entry is None else environments.get(entry.environment_name)
        if (
            entry is not None
            and entry.active
            and lineage[0] not in self._closing
            and entry.branch_id == lineage[1]
            and shared is not None
            and shared.environment.workspace is entry.source_workspace
        ):
            environment = copy_environment(shared.environment)
            environment.workspace = entry.branch
            registration = replace(shared, environment=environment)
            return lambda: environments.scoped_registration(registration)
        if required:
            raise ForkWorkspaceUnavailable(session.id)
        return None


async def scoped_event_stream(
    stream: AsyncGenerator[Event, None], scope: Callable[[], AbstractContextManager[None]]
) -> AsyncGenerator[Event, None]:
    """Run each step of ``stream`` inside ``scope``, never holding it across a yield.

    The consumer's context never sees the scope between events, and closing the
    stream from another task enters and leaves the scope in that same task.
    """

    try:
        while True:
            with scope():
                try:
                    event = await anext(stream)
                except StopAsyncIteration:
                    return
            yield event
    finally:
        with scope():
            await stream.aclose()


@dataclass(slots=True)
class PendingForkBranch:
    """A branch created for a fork whose child is not yet published."""

    entry: ForkWorkspaceEntry | None = None
    reservation: tuple[ForkWorkspaceRegistry, str] | None = None

    def reserve(
        self,
        registry: ForkWorkspaceRegistry,
        child_session_id: str,
        source_session_id: str,
        cap: int,
    ) -> None:
        registry.reserve(child_session_id, source_session_id, cap)
        self.reservation = (registry, child_session_id)

    def publish_to(self, registry: ForkWorkspaceRegistry) -> None:
        if self.entry is not None:
            registry.add(self.entry)
            self.entry = None

    async def discard(self) -> None:
        entry, self.entry = self.entry, None
        reservation, self.reservation = self.reservation, None
        if reservation is not None:
            reservation[0].release(reservation[1])
        if entry is not None:
            await _roll_back(entry.branch)


def require_isolatable_environment(
    registered_environment: runtime_records.RegisteredEnvironment | None,
    *,
    source_environment_name: str | None,
    environment_name: str | None,
    source_on_branch: bool = False,
) -> Workspace:
    """Refuse a fork whose environment cannot give the child an isolated branch."""

    if environment_name != source_environment_name:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.ENVIRONMENT_CHANGED)
    # The source already works on a branch, which cannot itself be branched.
    if source_on_branch:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.SOURCE_ON_BRANCH)
    if registered_environment is None:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.NO_WORKSPACE)
    if registered_environment.factory_backed:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.FACTORY_ENVIRONMENT)
    environment = registered_environment.environment
    workspace = environment.workspace
    if workspace is None:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.NO_WORKSPACE)
    # Runner commands work in the source tree, not in the branch's private view.
    if environment.runner is not None:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.RUNNER_BYPASSES_BRANCH)
    if environment.binding is not None and type(environment.binding) not in _SUPPORTED_BINDINGS:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.BINDING_UNSUPPORTED)
    if not workspace.branch_capabilities().isolation:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.BRANCHING_UNSUPPORTED)
    return workspace


def fork_workspace_policy(
    registered_environment: runtime_records.RegisteredEnvironment,
) -> ForkWorkspacePolicy:
    """The application's bounds for this environment's isolated fork branches."""

    return registered_environment.spec.fork_workspace_policy or ForkWorkspacePolicy()


async def create_fork_branch(
    limits: WorkspaceBranchLimits,
    workspace: Workspace,
    *,
    child_session_id: str,
    source_session_id: str,
    environment_name: str,
) -> ForkWorkspaceEntry:
    """Observe the source workspace once and branch from that exact revision."""

    baseline = await observe_deterministic_workspace(
        workspace,
        observer=FORK_WORKSPACE_OBSERVER,
        limits=WorkspaceRevisionObservationLimits(
            max_paths=limits.max_paths,
            max_path_bytes=limits.max_path_bytes,
            max_file_bytes=limits.max_file_bytes,
            max_total_file_bytes=limits.max_baseline_bytes,
        ),
    )
    try:
        branch_request = WorkspaceBranchRequest(baseline=baseline, limits=limits)
    except ValueError:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.BASELINE_UNOBSERVABLE) from None
    try:
        result = await workspace.create_branch(branch_request)
    except Exception:
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.BRANCH_FAILED) from None
    if result.status is not WorkspaceBranchOutcomeStatus.CREATED or result.branch is None:
        raise ForkWorkspaceRefused(
            _CREATION_REFUSALS.get(result.status, ForkWorkspaceRefusalReason.BRANCH_FAILED)
        )
    if baseline.revision is None or result.evidence.baseline_revision != baseline.revision:
        await _roll_back(result.branch)
        raise ForkWorkspaceRefused(ForkWorkspaceRefusalReason.BRANCH_FAILED)
    return ForkWorkspaceEntry(
        child_session_id=child_session_id,
        source_session_id=source_session_id,
        environment_name=environment_name,
        source_workspace=workspace,
        branch=result.branch,
        baseline_revision=baseline.revision,
    )


def isolated_fork_payload(entry: ForkWorkspaceEntry) -> dict[str, Any]:
    """The ``session.forked`` fields that record a derived child workspace."""

    return {
        "workspace_lineage": WorkspaceForkLineage(
            status=WorkspaceForkLineageStatus.DERIVED,
            source_workspace_revision=entry.baseline_revision,
            detail_code=_ISOLATED_DETAIL_CODE,
        ).model_dump(mode="json"),
        FORK_WORKSPACE_BRANCH_PAYLOAD_KEY: entry.branch_id,
    }


def isolated_workspace_mark(entry: ForkWorkspaceEntry) -> dict[str, Any]:
    """The session metadata naming the isolated fork whose branch a session runs on."""

    return {
        ISOLATED_WORKSPACE_METADATA_KEY: {
            "fork_session_id": entry.child_session_id,
            "branch_id": entry.branch_id,
            "environment_name": entry.environment_name,
        }
    }


def isolated_lineage(session: Session) -> tuple[str, str, str] | None:
    """The isolated fork at or above ``session``: its id, branch id and environment.

    Read from the session's own durable mark, set on the fork and copied to every
    session created below it, so it does not depend on ancestors still existing.
    """

    mark = session.metadata.get(ISOLATED_WORKSPACE_METADATA_KEY)
    if type(mark) is not dict:
        return None
    values = (mark.get("fork_session_id"), mark.get("branch_id"), mark.get("environment_name"))
    if not all(type(value) is str for value in values):
        # A malformed mark proves an isolated ancestor but no branch: nothing matches it.
        return "", "", session.environment_name or ""
    return cast("tuple[str, str, str]", values)


async def _roll_back(branch: WorkspaceBranch) -> None:
    # A published or already ended branch is closed. A branch whose private
    # cleanup fails keeps its slot in the workspace's own retained cleanup.
    with suppress(WorkspaceBranchClosedError, OSError):
        await branch.rollback()
