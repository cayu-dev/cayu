"""Validated resume input retained across abandoned-owner recovery."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn

from cayu._request_refusals import never_starts
from cayu.budgets.base import BudgetPolicy
from cayu.collaboration.access import CollaborationAccessContext
from cayu.execution_profiles import ExecutionProfileIdentity
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.sessions._deadline_replacement import ExecutionDeadlineAdmission
from cayu.sessions._foreground_child_checkpoint import (
    ForegroundChildTerminal,
    ForegroundChildWait,
    ForegroundParentContinuation,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.requests import ResumeRequest

if TYPE_CHECKING:
    from cayu.runtime._session_continuation_resume import _ResumeAdmissionHandoff


def _require_expected_resume_run_epoch(session: Session, request: ResumeRequest) -> None:
    expected = request.expected_run_epoch
    if expected is not None and session.run_epoch != expected:
        raise SessionRunFenced(
            f"Resume expected run epoch {expected}, but the session is at {session.run_epoch}."
        )


@dataclass(frozen=True)
class _ResumePreparation:
    """Validated continuation input retained across abandoned-owner recovery."""

    request: ResumeRequest
    task_id: str | None
    start_event_payload_extra: dict[str, Any]
    start_task_on_enter: bool
    adoption_request_fingerprint: str | None
    source_execution_profile: ExecutionProfileIdentity | None
    required_execution_profile: ExecutionProfileIdentity | None
    required_session_instance_fingerprint: str | None
    required_task_session_instance_id: str | None
    run_operation_id: str | None
    terminal_event_id: str | None
    queue_task_id: str | None
    queued_dispatch_id: str | None
    required_foreground_wait: ForegroundChildWait | None
    required_foreground_terminal: ForegroundChildTerminal | None
    required_foreground_continuation: ForegroundParentContinuation | None
    foreground_before_mutation: Callable[[], Awaitable[None]] | None
    continuation_handoff: _ResumeAdmissionHandoff | None
    participant_context: CollaborationAccessContext | None
    execution_to_wait: _ExternalExecutionToWait | None
    budget_policy: BudgetPolicy | None
    loaded_session: Session
    recovery_required: bool
    recovered_run_epoch: int | None = None
    deadline_admission: ExecutionDeadlineAdmission | None = None
    deadline_blocked: bool = False
    stale_deadline_fence: SessionRunFenced | None = None

    @property
    def deployment(self):
        from cayu.runtime._settled_delivery import _SettledDeliveryHandoff

        handoff = self.continuation_handoff
        if type(handoff) is _SettledDeliveryHandoff and handoff.deployment is not None:
            return handoff.deployment
        return None

    def admission_statuses(self) -> tuple[SessionStatus, ...]:
        from cayu.runtime._session_checkpoint_admission import _RESUMABLE_SESSION_STATUSES

        if self.deployment is not None:
            return (SessionStatus.COMPLETED,)
        return tuple(_RESUMABLE_SESSION_STATUSES)

    def resume_ceiling(self, session: Session, agent):
        from cayu.tools.exposure import resolve_tool_capability_ceiling

        previous = session.tool_capability_ceiling
        deployment = self.deployment
        maximum = previous if deployment is None else deployment.ceiling(session)
        effective = resolve_tool_capability_ceiling(
            self.request.tool_capability_ceiling, agent.tool_capabilities, maximum=maximum
        )
        return effective, effective != previous and not (deployment and deployment.additions)

    def refuse_changes_during_recovery(self, tool_capability_ceiling_narrowed: bool) -> None:
        """A pending model or tool recovery goes on as it was admitted."""

        if tool_capability_ceiling_narrowed:
            raise never_starts(
                RuntimeError(
                    "A tool capability ceiling cannot be narrowed while model or tool recovery "
                    "is pending."
                )
            )
        if self.request.profile_adoption is not None:
            raise never_starts(
                RuntimeError(
                    "An execution profile cannot be adopted while model or tool recovery is "
                    "pending."
                )
            )
        if self.request.tool_grants:
            raise never_starts(
                RuntimeError(
                    "Targeted tool grants cannot be issued while model or tool recovery is pending."
                )
            )

    def refuse_target_change(self, pending: str) -> NoReturn:
        raise never_starts(
            RuntimeError(f"A session model target cannot change while {pending} is pending.")
        )

    async def submit(self, store, command):
        deployment = self.deployment
        if deployment is None:
            return await store.apply_invocation_lifecycle_command(command)
        from cayu.sessions._standing_admission import _standing_admission

        with _standing_admission(deployment, command):
            return await store.apply_invocation_lifecycle_command(command)
