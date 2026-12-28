"""Validated resume input retained across abandoned-owner recovery."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn

from cayu._request_refusals import missing_here, never_starts
from cayu.budgets.base import BudgetPolicy
from cayu.collaboration.access import CollaborationAccessContext
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileIdentity,
    changed_execution_profile_components,
)
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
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
    from cayu.runtime._execution_profile_classification import ExecutionProfileClassifier
    from cayu.runtime._runtime_records import RegisteredProvider
    from cayu.runtime._session_continuation_resume import _ResumeAdmissionHandoff
    from cayu.tools.exposure import ToolCapabilityCeiling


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

    def require_sent_profile(
        self,
        *,
        expected: ExecutionProfileIdentity,
        candidate: ExecutionProfileIdentity,
        classifier: ExecutionProfileClassifier | None,
        provider: RegisteredProvider,
        target_changed: bool,
    ) -> None:
        """A queued dispatch runs under the profile it was sent for.

        An upgrade of Cayu alone passes where a resume would adopt it by itself. The adoption
        is decided and recorded after this, as for a resume. Whether another worker could
        start what is refused here is for the queue to judge.
        """

        from cayu.runtime._queued_dispatch_fit import only_cayu_changed, upgrade_rule

        sent, source = self.required_execution_profile, self.source_execution_profile
        if sent is None or source is None:
            return
        upgrades = upgrade_rule(classifier, provider)
        before = sent
        if upgrades(sent, candidate):
            if expected in (source, sent, candidate) or (
                candidate == sent and classifier is not None and classifier.policy_identity
            ):
                return
            changed = changed_execution_profile_components(expected, candidate)
            if only_cayu_changed(source, expected) or only_cayu_changed(sent, expected):
                # Upgraded since, by a dispatch before this one. The older version can go on
                # only where the rule leads back.
                if (
                    ExecutionProfileComponentClass.RUNTIME not in changed
                    if target_changed
                    else upgrades(expected, candidate)
                ):
                    return
                before = expected
            elif candidate == sent:
                return
        mismatch = ExecutionProfileMismatchError(
            session_id=self.loaded_session.id,
            expected_profile_fingerprint=before.fingerprint,
            candidate_profile_fingerprint=candidate.fingerprint,
            changed_component_classes=changed_execution_profile_components(before, candidate),
            expected_profile=before,
            candidate_profile=candidate,
        )
        missing_here(mismatch)
        raise mismatch

    def require_own_tools(self, session: Session, effective: ToolCapabilityCeiling) -> None:
        """A queued dispatch that keeps the session's tools: this process has other ones."""

        asked, kept = self.request.tool_capability_ceiling, session.tool_capability_ceiling
        if self.queue_task_id is None or (
            asked is not None and set(asked.tool_names) != set(kept.tool_names)
        ):
            return
        if missing := set(kept.tool_names).difference(effective.tool_names):
            raise missing_here(ValueError(f"Tool of the session not registered: {min(missing)}"))
        raise missing_here(ValueError("The session's tools are registered in another order."))

    async def refuse_discovery_change(self, store, agent, effective: ToolCapabilityCeiling) -> None:
        if self.queue_task_id is not None:
            from cayu.runtime._session_tool_discovery import _require_tool_discovery_view

            session = self.loaded_session
            self.require_own_tools(session, effective)
            # Without a view it isn't such a session, and a worker whose agent has no tool
            # discovery can start the dispatch.
            await _require_tool_discovery_view(
                store, session, agent, session.tool_capability_ceiling, require_empty=False
            )
        raise never_starts(
            ValueError(
                "A tool-discovery session cannot change its durable capability ceiling; "
                "start a new session or fork with the narrower ceiling."
            )
        )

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
