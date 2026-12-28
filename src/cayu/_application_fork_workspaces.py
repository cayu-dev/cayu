"""``CayuApp`` entrances that inspect, publish and discard an isolated fork's workspace branch.

A fork's branch is a handle held by the process that made the fork, so these
entrances see only this process's forks. Session ids are taken and returned as
public aliases, as the other session entrances do.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cayu._validation import require_clean_nonblank
from cayu.runtime._fork_workspaces import isolated_lineage
from cayu.runtime.application_lifecycle import _tracked_entrance
from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY
from cayu.sessions.fork_workspaces import (
    ForkWorkspaceBranchView,
    ForkWorkspaceChanges,
    ForkWorkspacePathChange,
    ForkWorkspacePublication,
    ForkWorkspacePublicationStatus,
)
from cayu.sessions.invocation import SessionExecutionSource
from cayu.sessions.queries import SessionOrder, SessionQuery
from cayu.sessions.records import Session, SessionStatus
from cayu.workspaces.branches import WorkspaceBranchPublicationRequest

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.runtime._fork_workspaces import ForkWorkspaceEntry


class ForkWorkspaceEntrances:
    @_tracked_entrance
    async def list_fork_workspace_branches(self: CayuApp) -> tuple[ForkWorkspaceBranchView, ...]:
        """The isolated forks whose workspace branches this process holds."""

        return tuple(_view(self, entry) for entry in self._session_fork.fork_workspaces.list())

    @_tracked_entrance
    async def read_fork_workspace_changes(self: CayuApp, session_id: str) -> ForkWorkspaceChanges:
        """The paths one fork changed against its baseline, and the digest that names them.

        Raises ``KeyError`` when this process holds no branch for the fork and
        ``WorkspaceBranchClosedError`` once the branch has ended.
        """

        entry = await _entry(self, session_id)
        change_set = await entry.branch.changes()
        return ForkWorkspaceChanges(
            branch=_view(self, entry),
            change_set_digest=change_set.digest,
            changes=tuple(
                ForkWorkspacePathChange(
                    path=change.path,
                    operation=change.operation,
                    before_sha256=None if change.before is None else change.before.sha256,
                    after_sha256=None if change.after is None else change.after.sha256,
                )
                for change in change_set.changes
            ),
        )

    @_tracked_entrance
    async def publish_fork_workspace(
        self: CayuApp, session_id: str, *, change_set_digest: str
    ) -> ForkWorkspacePublication:
        """Apply exactly the change set ``change_set_digest`` names to the fork's source workspace.

        Only ``committed`` changes the source; it closes the branch and forgets
        it, so a later resume of the fork fails with ``ForkWorkspaceUnavailable``.
        Any other outcome leaves the source and the branch as they were.
        """

        digest = require_clean_nonblank(change_set_digest, "change_set_digest")
        entry = await _entry(self, session_id)
        registry = self._session_fork.fork_workspaces
        # No await between the in-use check and closing: a run entering the branch from
        # here on is refused, and one inside it makes this publish refused.
        registry.begin_close(entry.child_session_id)
        try:
            result = await entry.branch.publish(
                WorkspaceBranchPublicationRequest(
                    branch_id=entry.branch_id,
                    baseline_revision=entry.baseline_revision,
                    change_set_digest=digest,
                )
            )
        except ValueError:
            # The digest is malformed or no longer names the branch's changes.
            return ForkWorkspacePublication(
                branch=_view(self, entry),
                status=ForkWorkspacePublicationStatus.STALE_CHANGE_SET,
                change_set_digest=digest,
            )
        finally:
            registry.end_close(entry.child_session_id)
        status = ForkWorkspacePublicationStatus(result.status.value)
        if status is ForkWorkspacePublicationStatus.COMMITTED:
            registry.remove(entry.child_session_id)
        return ForkWorkspacePublication(
            branch=_view(self, entry),
            status=status,
            change_set_digest=digest,
            conflict_paths=tuple(conflict.path for conflict in result.conflicts),
            detail_code=result.evidence.detail_code,
        )

    @_tracked_entrance
    async def discard_fork_workspace(self: CayuApp, session_id: str) -> ForkWorkspaceBranchView:
        """Roll the fork's branch back and release its slot; the source is unchanged."""

        entry = await _entry(self, session_id)
        registry = self._session_fork.fork_workspaces
        registry.begin_close(entry.child_session_id)
        try:
            await registry.discard(entry.child_session_id)
        finally:
            registry.end_close(entry.child_session_id)
        return _view(self, entry)


async def discard_unused_fork_branches(app: CayuApp) -> None:
    """Roll back the branches that no session can go on with any more.

    This is the only place that gives a branch back unasked. A close, an abandonment and a
    deletion come here when they are done.
    """

    registry = app._session_fork.fork_workspaces
    for entry in registry.list():
        if await _needed(app, entry):
            continue
        try:
            registry.begin_close(entry.child_session_id)
        except RuntimeError:
            continue  # A session still runs on it, or somebody else is ending it.
        try:
            # Again, now that nothing new can start on it: a fork made meanwhile may have run.
            if not await _needed(app, entry):
                await registry.discard(entry.child_session_id)
        finally:
            registry.end_close(entry.child_session_id)


async def _needed(app: CayuApp, entry: ForkWorkspaceEntry) -> bool:
    """Whether a session that works on this branch can still go on.

    The mark that the fork and every session below it carry says who works on it, whatever
    was closed, deleted, detached or followed by a successor in between. All of them have the
    fork's root session, so only that root's sessions are listed, and only once the fork
    itself is closed or deleted.
    """

    fork = await app.session_store.load(entry.child_session_id)
    if fork is not None and await _can_go_on(app, fork, entry):
        return True
    cursor: str | None = None
    while True:
        page = await app.session_store.list_sessions(
            SessionQuery(
                root_session_id=entry.root_session_id,
                order_by=SessionOrder.CREATED_AT_ASC,
                limit=1000,
                cursor=cursor,
            )
        )
        for session in page.sessions:
            if await _can_go_on(app, session, entry):
                return True
        if page.next_cursor is None:
            return False
        if page.next_cursor == cursor:
            raise RuntimeError("Session listing returned a repeated cursor.")
        cursor = page.next_cursor


async def _can_go_on(app: CayuApp, session: Session, entry: ForkWorkspaceEntry) -> bool:
    lineage = isolated_lineage(session)
    if lineage is None or lineage[:2] != (entry.child_session_id, entry.branch_id):
        return False
    # A finished session can be resumed, unless it was closed too. Only one that belongs to
    # the session above it, such as a subagent, is done once it has ended.
    if (
        session.invocation.source is not SessionExecutionSource.FORK
        and session.parent_session_id is not None
        and session.status in {SessionStatus.COMPLETED, SessionStatus.FAILED}
    ):
        return False
    checkpoint = await app.session_store.load_checkpoint(session.id)
    return ABANDONED_SESSION_CHECKPOINT_KEY not in (checkpoint or {})


async def _entry(app: CayuApp, session_id: str) -> ForkWorkspaceEntry:
    private_id = await app._resolve_public_session_id(
        require_clean_nonblank(session_id, "session_id")
    )
    entry = app._session_fork.fork_workspaces.get(private_id)
    if entry is None:
        raise KeyError("This process holds no workspace branch for that fork.")
    return entry


def _view(app: CayuApp, entry: ForkWorkspaceEntry) -> ForkWorkspaceBranchView:
    return ForkWorkspaceBranchView(
        session_id=app.project_session_id_for_exposure(entry.child_session_id),
        source_session_id=app.project_session_id_for_exposure(entry.source_session_id),
        environment_name=entry.environment_name,
        branch_id=entry.branch_id,
        baseline_revision=entry.baseline_revision,
        lifecycle_status=entry.branch.lifecycle_status,
        active=entry.active,
    )
