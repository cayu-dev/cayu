"""One live standing admission. A persisted decision alone cannot grant a tool."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    direct_tool_capability_ceiling_component,
)
from cayu.sessions._execution_profile_checkpoint import execution_profile_from_session_metadata
from cayu.sessions._invocation_lifecycle import (
    AdmitInvocationCommand,
    invocation_admission_command_sha256,
)
from cayu.sessions._model_completion_publication import model_step_publication_from_checkpoint
from cayu.sessions._session_continuation_store import require_continuation_selection_quiescence
from cayu.sessions.records import Session, SessionStatus
from cayu.tools.exposure import session_metadata_with_tool_capability_ceiling

if TYPE_CHECKING:
    from cayu.runtime._standing_adoption import _StandingDeployment


@dataclass(slots=True)
class _StandingAdmission:
    grant: _StandingDeployment
    command: AdmitInvocationCommand
    digest: str
    active: bool = True
    verified: bool = False
    consumed: bool = False

    def require_command(self, store, command: AdmitInvocationCommand) -> None:
        if (
            not self.active
            or self.verified
            or self.grant.app._runtime_session_store is not store
            or invocation_admission_command_sha256(command) != self.digest
        ):
            raise PermissionError("Standing admission lost its exact command authority.")
        self.grant.require_current()
        self.grant.require_decision(command)
        self.verified = True

    def require_locked(
        self,
        store,
        session: Session,
        checkpoint: dict[str, Any] | None,
        *,
        pending: bool,
        cursor: int,
        admission,
        decision,
        ceiling,
    ) -> None:
        """Compare native state under the transaction lock without invoking host callbacks."""
        grant, command = self.grant, self.command
        require_continuation_selection_quiescence(checkpoint, session=session)
        pointer = model_step_publication_from_checkpoint(checkpoint)
        if (
            not self.active
            or not self.verified
            or self.consumed
            or store is not grant.app.session_store
            or session.id != grant.pin.session_id
            or session.instance_id != grant.pin.session_instance_id
            or session.agent_name != grant.pin.agent_name
            or session.invocation.resource_access != grant.binding
            or session.status is not SessionStatus.COMPLETED
            or session.run_epoch != grant.previous.released_run_epoch
            or pending
            or pointer is None
            or not pointer.assistant_message_published
            or pointer.tool_round_id is not None
            or pointer.transcript_end_cursor != cursor
            or invocation_admission_command_sha256(command) != self.digest
            or admission is None
            or admission.defer_source
            or admission.started_event != command.interaction_started_event
            or admission.source_messages != command.interaction_source_messages
            or decision is None
            or decision != command.execution_profile_decision
            or ceiling != command.tool_capability_ceiling
            or ceiling != grant.ceiling(session)
        ):
            raise PermissionError("Standing deployment lost its completed admission boundary.")
        self.consumed = True

    def metadata(self, base, ceiling):
        if not self.active or not self.consumed or base is None or _CURRENT.get() is not self:
            raise PermissionError("Missing standing admission authority.")
        profile = execution_profile_from_session_metadata(base)
        if (
            profile != self.command.target_active_profile.profile
            or ceiling != self.command.tool_capability_ceiling
        ):
            raise PermissionError("Standing admission metadata changed.")
        if profile.component(
            ExecutionProfileComponentClass.TOOL_VIEW_GRANTS
        ) != direct_tool_capability_ceiling_component(ceiling.tool_names):
            raise PermissionError("Standing ceiling differs from the admitted profile.")
        return session_metadata_with_tool_capability_ceiling(base, ceiling)


_CURRENT: ContextVar[_StandingAdmission | None] = ContextVar("standing_admission", default=None)


@contextmanager
def _standing_admission(grant: _StandingDeployment, command: AdmitInvocationCommand):
    grant.require_current()
    grant.require_decision(command)
    authority = _StandingAdmission(grant, command, invocation_admission_command_sha256(command))
    token = _CURRENT.set(authority)
    try:
        yield
    finally:
        authority.active = False
        _CURRENT.reset(token)


def current_standing_admission() -> _StandingAdmission | None:
    authority = _CURRENT.get()
    if authority is not None and authority.active:
        return authority
    return None
