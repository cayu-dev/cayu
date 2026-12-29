"""How a binding asks whether another session already has the workspaces it is about to use.

A binding knows its workspaces and not the session store. The runtime sets the answerer
around a bind; a binding that an application binds by itself has none, and then only the
reservations inside its process protect it.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from cayu.workspaces import Workspace


class WorkspaceInUse(ValueError):
    """Another session still has this workspace, so this one may not bind it.

    ``holder_session_id`` is that session, if it is known. It isn't in the message, which ends
    up in the history of the session that was refused: the two can belong to different people.

    It is no ``SessionStatusConflict``. That one says that the asking session itself is busy,
    and a dispatcher answers it by recovering that session, which would free nothing here.
    """

    def __init__(
        self,
        role: str,
        workspace_id: str,
        holder_session_id: str | None = None,
        *,
        hint: str = "",
        binding: str = "SyncBinding",
    ) -> None:
        super().__init__(
            f"{binding} {role} workspace {workspace_id!r} is already bound by an active "
            f"session.{hint}"
        )
        self.role = role
        self.workspace_id = workspace_id
        self.holder_session_id = holder_session_id


class WorkspaceChangedSinceLoss(ValueError):
    """A lost run's shared sandbox can't go on: another session has had its source since.

    Its copy-back would write its older files over newer ones. No file was changed.
    """

    def __init__(self, session_id: str) -> None:
        super().__init__(
            "The worker of this run was lost, and another session has used its source workspace "
            "since. Copying the work in its shared sandbox back could write older files over "
            "newer ones, so the run doesn't go on by itself. To keep that work, call "
            "release_shared_allocation(..., mode='copy_back'), which copies it over the source. To "
            "give it up, use mode='discard'. Then resume the run, which starts a new sandbox."
        )
        self.session_id = session_id

    def __reduce__(self):
        return type(self), (self.session_id,)


class WorkspaceClaimer(Protocol):
    async def claim(
        self,
        generation: str,
        workspaces: Sequence[tuple[str, Workspace]],
        *,
        overwrites_source: bool = False,
    ) -> str | None:
        """Claim every workspace, given with its role, for one bind, or raise ``WorkspaceInUse``.

        A later call for the same ``generation`` replaces what it claims, and writes nothing if
        that is the same. The answer says why
        nothing is claimed, when a workspace can't be told apart from others.

        ``overwrites_source``: the copy-back doesn't notice a source that changed. A recovery
        is then refused if another session has had the source since the worker was lost.
        """
        ...


workspace_claimer: ContextVar[WorkspaceClaimer | None] = ContextVar(
    "cayu_workspace_claimer", default=None
)


async def claim_workspaces(
    generation: str, *workspaces: tuple[str, Workspace], overwrites_source: bool = False
) -> str | None:
    claimer = workspace_claimer.get()
    if claimer is None:
        return None
    return await claimer.claim(generation, workspaces, overwrites_source=overwrites_source)
