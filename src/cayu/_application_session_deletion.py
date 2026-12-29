"""Application-level dependent-first session deletion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from cayu._application_fork_workspaces import discard_unused_fork_branches
from cayu._validation import require_durable_clean_nonblank
from cayu.runtime._environment_egress_parking import settle_egress_parking
from cayu.runtime._session_closure_projection import (
    project_closure_export,
    project_closure_manifest,
    project_closure_report,
)
from cayu.runtime.session_closure import (
    _ACTIVE_SESSION_STATUSES,
    BeforeErase,
    SessionClosureChildPolicy,
    SessionClosureExport,
    SessionClosureExportIncomplete,
    SessionClosurePolicy,
    SessionClosureReport,
    _active_session_deletion_error,
)
from cayu.sessions.records import SessionStatus

if TYPE_CHECKING:
    from cayu.applications import CayuApp

_DELETABLE_FINISHED_SESSION_STATUSES = frozenset({SessionStatus.COMPLETED, SessionStatus.FAILED})
_DELETABLE_UNFINISHED_SESSION_STATUSES = frozenset(
    {SessionStatus.PENDING, SessionStatus.INTERRUPTED}
)


async def delete_app_session(
    self: CayuApp,
    session_id: str,
    *,
    finished_only: bool,
    child_policy: SessionClosureChildPolicy = SessionClosureChildPolicy.REJECT,
) -> SessionClosureReport | None:
    session_id = require_durable_clean_nonblank(session_id, "session_id")
    session = await self.session_store.load(session_id)
    if session is None:
        return None
    if session.status.value in _ACTIVE_SESSION_STATUSES:
        raise ValueError(_active_session_deletion_error(session.status.value))
    if finished_only and session.status not in _DELETABLE_FINISHED_SESSION_STATUSES:
        if session.status in _DELETABLE_UNFINISHED_SESSION_STATUSES:
            raise ValueError(
                f"Only completed or failed sessions can be deleted; this session is "
                f"{session.status.value}. Pass finished_only=False to delete it anyway."
            )
        raise ValueError(
            f"Only completed or failed sessions can be deleted; this session is "
            f"{session.status.value}."
        )
    if (
        finished_only
        and getattr(self.session_store, "supports_session_closure_finished_only", False) is not True
    ):
        raise ValueError("Session store cannot enforce finished-only closure admission.")
    if type(child_policy) is not SessionClosureChildPolicy:
        raise TypeError("child_policy must be a SessionClosureChildPolicy.")
    # The default policy is today's: a session with child sessions is refused.
    policy = (
        None
        if child_policy is SessionClosureChildPolicy.REJECT
        else SessionClosurePolicy(child_policy=child_policy)
    )
    try:
        return await _erase_app_session(self, session_id, policy, finished_only=finished_only)
    except (KeyError, ValueError) as exc:
        # Another closure (a set erase, say) can take the tree while this one reads
        # it. Gone is what this deletion wanted; anything else is its refusal.
        if await self.session_store.load(session_id) is None:
            return None
        if isinstance(exc, KeyError):
            raise ValueError("Session closure lineage changed during deletion.") from exc
        raise


async def _settle_egress_parking(self: CayuApp, session_ids: Sequence[str]) -> bool:
    """Retry a failed cleanup of these sessions' environments; whether none is left.

    Its environment's run fence would refuse the deletion, so a failed copy-back would
    block every deletion until something else retried it. This deletes nothing: it saves
    files and at most parks the sandbox. So the sessions may be stale here.
    """

    if self._egress_authority_adoption_handler is None:
        return True
    settled = True
    for session_id in session_ids:
        settled &= await settle_egress_parking(
            self._environment_lifecycle, session_id, timeout_s=10.0
        )
    return settled


def _discard_parked_egress(self: CayuApp) -> BeforeErase | None:
    """Discard the parked sandboxes of the sessions that the closure has claimed."""

    if self._egress_authority_adoption_handler is None:
        return None

    async def discard(session_ids: tuple[str, ...]) -> None:
        for session_id in session_ids:
            failure = None
            try:
                discarded = await self.discard_parked_egress_allocations(session_id)
            except Exception as error:
                discarded, failure = False, error
            if not discarded:
                raise ValueError(
                    "Session has a parked egress allocation whose cleanup remains in flight. "
                    "Delete the session again to finish."
                ) from failure

    return discard


async def _erase_app_session(
    self: CayuApp,
    session_id: str,
    policy: SessionClosurePolicy | None,
    *,
    finished_only: bool,
) -> SessionClosureReport:
    descendants: tuple[str, ...] | None = ()
    if policy is not None and policy.child_policy is SessionClosureChildPolicy.RECURSIVE:
        # None is a tree that this walk couldn't prove. Then no descendant gets a retry
        # here. Validation walks again, and refuses the tree or an unsettled session in it.
        descendants = await self.session_descendant_ids(session_id)
    await _settle_egress_parking(self, (session_id, *(descendants or ())))
    for claimant in (session_id, *(descendants or ())):
        await self._environment_lifecycle.workspace_claims.after_writes(claimant)
    inspection = await self.validate_session_closure(session_id, policy=policy)
    if not inspection.complete:
        raise ValueError(
            "Session closure inventory is incomplete; no destructive work was started."
        )
    report = project_closure_report(
        await self._environment_registry.session_closure.erase(
            session_id,
            policy=policy,
            finished_only=finished_only,
            before_erase=_discard_parked_egress(self),
        ),
        redactor=self._secret_redactor,
        project_session_id=self.project_session_id_for_exposure,
    )
    if not report.complete:
        raise ValueError(
            report.error or "Session closure is incomplete; no deletion was acknowledged."
        )
    # Deleted forks, including descendants erased with it, give their branches back.
    await discard_unused_fork_branches(self)
    return report


async def delete_finished_app_session_set(
    self: CayuApp, session_ids: Sequence[str]
) -> tuple[str, ...]:
    """Delete finished sessions' trees together, as ``delete_session(..., RECURSIVE)`` would.

    Returns the roots deleted. A root that sleeps or waits on an external event, or
    whose tree the set closure doesn't plan or erase, is left for ``delete_session``.
    """

    from cayu import external_wait_tasks
    from cayu.tasks import session_wakes

    closure = self._environment_registry.session_closure
    if not closure.supports_sets:
        return ()
    candidates = []
    for session_id in session_ids:
        session_id = require_durable_clean_nonblank(session_id, "session_id")
        if (
            await session_wakes._open_wake_id(self, session_id) is None
            and await external_wait_tasks.parked_external_wait(self, session_id) is None
        ):
            candidates.append(session_id)
    policy = SessionClosurePolicy(child_policy=SessionClosureChildPolicy.RECURSIVE)
    admitted = [
        plan
        for plan in await closure.plan_set(candidates, policy=policy)
        if await _settle_egress_parking(self, plan.targets)
    ]
    erased = await closure.erase_set(
        admitted, policy=policy, before_erase=_discard_parked_egress(self)
    )
    if erased:
        await discard_unused_fork_branches(self)
    return erased


async def export_app_session_closure(
    self: CayuApp,
    session_id: str,
    *,
    policy: SessionClosurePolicy | None,
    allow_partial: bool,
) -> SessionClosureExport:
    try:
        export = await self._environment_registry.session_closure.export(
            session_id, policy=policy, allow_partial=allow_partial
        )
    except SessionClosureExportIncomplete as exc:
        raise SessionClosureExportIncomplete(
            project_closure_manifest(
                exc.manifest,
                redactor=self._secret_redactor,
                project_session_id=self.project_session_id_for_exposure,
            )
        ) from None
    return project_closure_export(
        export,
        redactor=self._secret_redactor,
        project_session_id=self.project_session_id_for_exposure,
    )
