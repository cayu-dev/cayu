"""``CayuApp.finish_tool_approval``: carry out a decision whose process was lost.

The claim that records a person's decision keeps the request beside it, redacted and
without the actor's claims, until the approval closes. Only this private entrance may
continue the round under the original request's digest with that copy, and only on
positive evidence that nothing of what is left to run has started.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing
from datetime import datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from cayu._validation import copy_durable_json_value
from cayu.approvals.authorization_grants import TOOL_AUTHORIZATION_GRANT_METADATA_KEY
from cayu.approvals.tools import (
    PendingToolApproval,
    ToolApprovalDecision,
    ToolApprovalFinishRefusal,
    ToolApprovalFinishRefused,
    ToolApprovalRequest,
)
from cayu.events import Event
from cayu.runtime import _approval_support as approval_support
from cayu.runtime._continuation_task_failure import ApprovalTaskFailureIdentity
from cayu.runtime._foreground_gate_continuation import (
    _gate_request_projection,
    _key,
    validate_gate_restoration_request,
)
from cayu.runtime._interruption_coordinator import _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY
from cayu.runtime._session_drives import decision_under_way
from cayu.runtime._tool_call_once import recorded_stop
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.runtime.loop_policies import LoopPolicy
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions._abandonment_checkpoint import (
    ABANDONED_SESSION_CHECKPOINT_KEY,
    require_not_closed,
)
from cayu.sessions._checkpoint_secret_validation import durable_value_contains_secret
from cayu.sessions._pending_approval_reader import (
    APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY,
    APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY,
    APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY,
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
)
from cayu.sessions._pending_tool_round import PENDING_TOOL_ROUND_CHECKPOINT_KEY
from cayu.sessions._terminal_evidence import (
    _INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED,
    INTERRUPTION_REASON_APPLICATION_SHUTDOWN,
)
from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import SessionExecutionInProgress
from cayu.vaults import SecretRedactor

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.collaboration.access import CollaborationAccessContext
    from cayu.runtime._foreground_gate_continuation import GateReplay
    from cayu.runtime._recovery_coordinator import RecoveryCoordinator

_REPEAT = "Send a request equal to the original one, or end the session with close_session."

# What a stored decision does with each field of its request, so that finishing it has the
# outcome of repeating the latest request that was accepted. A test compares these with the
# model's fields, and with the digest that says which requests are equal.
#
# The digest leaves these out, so an equal request may change them. Every accepted one
# replaces the copy in the write that admits it, also with None: that keeps what the session
# has, which includes a deadline an earlier request gave it.
LATEST_FIELDS = (
    "execution_deadline",
    "max_steps",
    "limits",
    "budget_limits",
    "retry_policy",
    "structured_output",
    "thinking",
)
# Kept as sent: calls, later turns or the session's deadline read these. One that holds a
# secret isn't stored, and the decision then can't be finished without its request.
KEPT_FIELDS = ("metadata", *LATEST_FIELDS)
# Kept redacted: they are only published, and publishing redacts them too. The actor's
# claims are left out, which nothing reads after the claim.
PUBLISHED_FIELDS = ("reason", "resolved_by")
FIELDS_IN_THE_INTENT = {
    "decision": "the resolution intent",
    "arguments": "the resolution intent",
    "review_reference": "the resolution intent, which records that the review was accepted",
}
# The digest leaves these out too, and none is copied, so no older value can come back.
FIELDS_FOUND_ELSEWHERE = {
    "session_id": "the session itself; another one is another approval",
    "approval_id": "the pending approval; another one is refused",
    "tool_round_id": "the pending approval; another one is refused",
    "tool_call_id": "the pending approval; another one is refused",
    "task_worker_id": "whoever finishes it, who holds the task now",
    "task_handoff_id": "whoever finishes it, who holds the task now",
    "loop_policies": "whoever finishes it: live objects, of which the latest number is kept",
    "profile_adoption": "the claim, which adopted the profile; a later change is a new question",
    "_issued_authorization_grant": "nothing: it is checked only before the claim",
    "_knowledge_withheld": "the resolution intent, which keeps the doubts it covers",
    "_knowledge_as_seen": "nothing: it is checked only before the claim",
}


_CLOSED_WITH_GRANT = "authorization_grant"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    approval_id: str
    resolution_request_digest: str
    loop_policy_count: int
    holds_secret: bool
    request: dict[str, Any]


class LeftToOthers(Exception):
    """A process doesn't finish this decision by itself; the message says who can."""


def resolution_digest(
    request: ToolApprovalRequest, *accepted: GateReplay | StoredApproval | None
) -> str:
    """The digest the decision was claimed with; a stored copy can't recompute it."""

    for replay in accepted:
        if replay is not None:
            return replay.resolution_digest
    return approval_support.approval_resolution_request_digest(request)


def failure_identity(
    request: ToolApprovalRequest, stored: StoredApproval | None
) -> ApprovalTaskFailureIdentity:
    return ApprovalTaskFailureIdentity(
        approval_id=request.approval_id,
        tool_round_id=request.tool_round_id,
        tool_call_id=request.tool_call_id,
        resolution_request_digest=resolution_digest(request, stored),
    )


_FINISHABLE_CHECKPOINT_KEYS = (
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY,
    APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY,
    PENDING_TOOL_ROUND_CHECKPOINT_KEY,
    APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY,
    _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,
)
_FINISH_OPEN_CHECKPOINT_KEYS = (
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY,
    APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY,
    ABANDONED_SESSION_CHECKPOINT_KEY,
)
_DECIDED_GRANT_CHECKPOINT_KEYS = (
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY,
)
_CONTINUABLE_CHECKPOINT_KEYS = (
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY,
)


class StoredApproval:
    """One accepted decision, read from its session's checkpoint."""

    def __init__(
        self,
        record: _Record,
        approval: PendingToolApproval,
        intent: pending_approval_reader.ApprovalResolutionIntent,
        session_id: str,
    ) -> None:
        self._record = record
        self._approval = approval
        self._intent = intent
        self._session_id = session_id
        # One that came after the expiry was accepted as the expiry's denial.
        self._runs_calls = intent.decision is ToolApprovalDecision.APPROVE and not (
            intent.pause_resolved_at is not None
            and approval_support.pending_approval_expired(approval, intent.pause_resolved_at)
        )
        self._run: tuple[str, int] | None = None
        self.automatic = False

    @staticmethod
    def keep(
        checkpoint: dict[str, Any] | None,
        request: ToolApprovalRequest,
        coordinator: RecoveryCoordinator,
    ) -> dict[str, Any]:
        """The checkpoint with the request its claim accepts, in place of an earlier one.

        No key or value of the copy holds a secret.
        """

        redactor = coordinator._secret_redactor
        projection = _gate_request_projection(request, redactor)
        sent = request.model_dump(mode="json", include=set(KEPT_FIELDS))
        kept = {name: projection[name] for name in PUBLISHED_FIELDS}
        # The checkpoint's own check, under a path that trusts no key.
        safe = {
            name: value
            for name, value in {**sent, **kept}.items()
            if not durable_value_contains_secret(value, redactor=redactor, path=("request", name))
        }
        record = _Record(
            approval_id=request.approval_id,
            resolution_request_digest=resolution_digest(request),
            loop_policy_count=len(request.loop_policies),
            holds_secret=safe.keys() != {*sent, *kept},
            request=safe,
        )
        kept_checkpoint = dict(checkpoint or {})
        # Somebody sent it now, so a process may try once more if this one is lost.
        kept_checkpoint.pop(APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY, None)
        kept_checkpoint[APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY] = record.model_dump(mode="json")
        return kept_checkpoint

    @property
    def resolution_digest(self) -> str:
        return self._record.resolution_request_digest

    @classmethod
    def read(
        cls,
        checkpoint: dict[str, Any] | None,
        *,
        session_id: str,
        approval_id: str,
        redactor: SecretRedactor,
    ) -> StoredApproval | None:
        """The decided approval, or None when it isn't decided or already closed."""

        if checkpoint is None:
            return None
        copied = copy_durable_json_value(checkpoint, "checkpoint")
        approval = pending_approval_reader._pending_approval_from_owned_checkpoint(
            None, copied, redactor=redactor
        )
        intent = pending_approval_reader._approval_resolution_intent_from_owned_checkpoint(
            copied, redactor=redactor
        )
        if approval is None or approval.approval_id != approval_id or intent is None:
            return None
        approval_support.require_resolution_intent_matches_approval(intent, approval=approval)
        value = copied.get(APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY)
        record = None if value is None else _Record.model_validate(value)
        if (
            record is None
            or record.approval_id != approval_id
            or record.resolution_request_digest != intent.resolution_request_digest
        ):
            raise ToolApprovalFinishRefused(
                ToolApprovalFinishRefusal.REQUEST_NOT_STORED,
                f"The decision was stored without a copy of its request. {_REPEAT}",
            )
        return cls(record, approval, intent, session_id)

    def request(
        self,
        *,
        task_worker_id: str | None,
        task_handoff_id: str | None,
        loop_policies: tuple[LoopPolicy, ...],
    ) -> ToolApprovalRequest:
        if self._record.holds_secret:
            raise ToolApprovalFinishRefused(
                ToolApprovalFinishRefusal.REQUEST_HELD_SECRET,
                "The request held a secret, which isn't stored, so tools and later turns would "
                f"get something else than was sent. {_REPEAT}",
            )
        if len(loop_policies) != self._record.loop_policy_count:
            raise ToolApprovalFinishRefused(
                ToolApprovalFinishRefusal.LOOP_POLICIES_REQUIRED,
                f"The request had {self._record.loop_policy_count} loop policies, which can't be "
                "stored. Pass the same ones as loop_policies.",
            )
        edited = self._intent.approved_arguments
        return ToolApprovalRequest(
            **self._record.request,
            session_id=self._session_id,
            approval_id=self._approval.approval_id,
            tool_round_id=self._approval.tool_round_id,
            tool_call_id=self._approval.tool_call_id,
            decision=self._intent.decision,
            arguments=None if edited is None else edited.arguments,
            task_worker_id=task_worker_id,
            task_handoff_id=task_handoff_id,
            loop_policies=loop_policies,
        )

    def _require_unexpired(self, now: datetime) -> None:
        # A denial runs nothing, so it is finished either way.
        if self._runs_calls and approval_support.pending_approval_expired(self._approval, now):
            raise ToolApprovalFinishRefused(
                ToolApprovalFinishRefusal.EXPIRED,
                "The approval expired before its call was finished, so the call isn't run. End "
                "the session with close_session, or send a request equal to the original one, "
                "which still carries out what was decided in time.",
            )

    async def _require_unstarted(
        self, app: CayuApp, session: Session, checkpoint: dict[str, Any] | None
    ) -> None:
        store = app._runtime_session_store
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
            checkpoint, redactor=app._secret_redactor, runtime_session=session
        )
        staged = [] if pending_round is None else pending_round.staged_terminals
        effects = ToolEffectStateOwner(store)
        started: str | None = None
        external = False
        try:
            outcomes = approval_support.recorded_tool_outcomes(
                events=await store.load_events(session.id),
                approval=self._approval,
                staged_terminals=staged,
            )
        except approval_support.ToolApprovalManualRecoveryRequired as unsettled:
            started = unsettled.tool_name
            external = (
                await effects.resolve_call(
                    session,
                    tool_round_id=self._approval.tool_round_id,
                    tool_call_id=unsettled.tool_call_id,
                )
                is not None
            )
        else:
            settled = {*outcomes, *(terminal.tool_call_id for terminal in staged)}
            for call in approval_support.pending_round_tool_calls(self._approval):
                if call.tool_call_id not in settled and await effects.resolve_call(
                    session,
                    tool_round_id=self._approval.tool_round_id,
                    tool_call_id=call.tool_call_id,
                ):
                    started = call.tool_name
                    external = True
                    break
        if started is not None:
            action = (
                "Reconcile its external effect with reconcile_tool_effect."
                if external
                else "Record what became of it with recover_tool_approval."
            )
            raise ToolApprovalFinishRefused(
                ToolApprovalFinishRefusal.ALREADY_STARTED,
                f"A call of {started!r} may have had its effect, so it isn't run again. {action}",
            )

    async def require_finishable(self, app: CayuApp) -> None:
        """Refuse unless recovery stopped the round and what is left never started."""

        store = app._runtime_session_store
        session = await store.load(self._session_id)
        fields = await store.load_checkpoint_fields([self._session_id], _FINISHABLE_CHECKPOINT_KEYS)
        checkpoint = fields.get(self._session_id)
        if session is None:
            raise KeyError(f"Session not found: {self._session_id}")
        self._require_current(checkpoint, app._secret_redactor)
        if session.status in {SessionStatus.RUNNING, SessionStatus.INTERRUPTING} or (
            self.automatic and _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY in (checkpoint or {})
        ):
            raise SessionExecutionInProgress(session.id, session.status)
        if not self.automatic:
            # A started call decides what a person can do next, whatever stopped the session.
            await self._require_unstarted(app, session, checkpoint)
        stop = await recorded_stop(app, session, checkpoint=checkpoint)
        # Recovery names the approval that the round still waits behind.
        recovered = (
            stop.get("recovered") is True
            and stop.get("interruption_type") == _INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED
        )
        shut_down = (
            stop.get("abandoned") is True
            and stop.get("reason") == INTERRUPTION_REASON_APPLICATION_SHUTDOWN
        )
        attempted = (checkpoint or {}).get(APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY) or {}
        tried = attempted.get("approval_id") == self._record.approval_id
        if self.automatic and tried and not shut_down:
            raise LeftToOthers("a process that finished it by itself was lost; a person can")
        if not recovered and not shut_down:
            raise ToolApprovalFinishRefused(
                ToolApprovalFinishRefusal.NOT_STOPPED_BY_RECOVERY,
                "The session was not stopped because its process was lost or shut down: a person, "
                f"a limit, an error or its caller stopped it. {_REPEAT}",
            )
        self._require_unexpired(app._recovery_coordinator._clock())
        if self.automatic:
            # Starting processes check the cheap stop and expiry guards before reading history.
            await self._require_unstarted(app, session, checkpoint)
        self._run = (session.instance_id, session.run_epoch)

    def _require_current(self, checkpoint: dict[str, Any] | None, redactor: SecretRedactor) -> None:
        current = StoredApproval.read(
            checkpoint,
            session_id=self._session_id,
            approval_id=self._record.approval_id,
            redactor=redactor,
        )
        mine = (self._record, self._approval)
        if current is None or (current._record, current._approval) != mine:
            raise SessionStatusConflict("Tool approval was finished by another caller.")

    def claim(
        self,
        session: Session,
        checkpoint: dict[str, Any] | None,
        coordinator: RecoveryCoordinator,
    ) -> dict[str, Any] | None:
        """Inside the claim: the evidence was read from this very run, and still holds."""

        if self._run != (session.instance_id, session.run_epoch):
            raise SessionStatusConflict("Tool approval was finished by another caller.")
        self._require_current(checkpoint, coordinator._secret_redactor)
        self._require_unexpired(coordinator._clock())
        if not self.automatic:
            return checkpoint
        return {
            **(checkpoint or {}),
            APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY: {"approval_id": self._record.approval_id},
        }


def _grant_marker(record: _Record) -> dict[str, Any] | None:
    return (record.request.get("metadata") or {}).get(TOOL_AUTHORIZATION_GRANT_METADATA_KEY)


def closed_with_grant(checkpoint: dict[str, Any] | None, approval_id: str) -> dict[str, Any]:
    """What the close of a decided approval keeps, so that a repeat is still recognised.

    The close takes the stored request away, and the approval's event is for people: its
    metadata is cut to a budget, and left out where secrets can be resolved.
    """

    value = (checkpoint or {}).get(APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY)
    record = None if value is None else _Record.model_validate(value)
    if record is None or record.approval_id != approval_id:
        return {}
    marker = _grant_marker(record)
    return {} if marker is None else {_CLOSED_WITH_GRANT: marker}


async def as_decided(
    app: CayuApp, request: ToolApprovalRequest
) -> tuple[ToolApprovalRequest, dict[str, Any] | None]:
    """``request`` with the grant's marker, when it repeats an approval that came with one.

    The marker counts toward which requests are equal, and only the grant service sets it.
    So this is where a repeat without it is recognised, open or closed: it finishes the
    approved call, and whether a grant exists is not changed by it. The marker comes from
    the stored request, or after the close from what the close kept of it, and holds only if
    the request then has the digest that was accepted. The checkpoint that was read comes along.
    """

    if (
        request.decision is not ToolApprovalDecision.APPROVE
        or request.arguments is not None
        or TOOL_AUTHORIZATION_GRANT_METADATA_KEY in request.metadata
    ):
        return request, None
    store = app._runtime_session_store
    fields = await store.load_checkpoint_fields(
        [request.session_id], _DECIDED_GRANT_CHECKPOINT_KEYS
    )
    checkpoint = fields.get(request.session_id) or {}
    pending = checkpoint.get(pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY) or {}
    if pending.get("approval_id") == request.approval_id:
        value = checkpoint.get(APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY)
        record = None if value is None else _Record.model_validate(value)
        if record is None or record.approval_id != request.approval_id:
            return request, checkpoint
        accepted = record.resolution_request_digest
        marker = _grant_marker(record)
    else:
        closing = f"approval-close:{request.approval_id}"
        close = await store.load_runtime_publication_receipt(request.session_id, closing)
        if close is None:
            return request, checkpoint
        accepted = close.intent.get("resolution_request_digest")
        marker = close.intent.get(_CLOSED_WITH_GRANT)
    if marker is None:
        return request, checkpoint
    metadata = {**request.metadata, TOOL_AUTHORIZATION_GRANT_METADATA_KEY: marker}
    decided = request.model_copy(update={"metadata": metadata})
    return (decided if resolution_digest(decided) == accepted else request), checkpoint


async def require_continuable(
    app: CayuApp, request: ToolApprovalRequest, stored: StoredApproval | None
) -> None:
    """Refuse, before the claim replaces the stored copy, what would be refused after it."""

    if stored is not None:
        await stored.require_finishable(app)
        return
    # A round that starts child sessions was bound to its first request, settings included.
    # Only such a round has this record, so for any other this is one read by its key.
    store = app._runtime_session_store
    record = await store.load_session_operation(
        request.session_id,
        _key("approval", request.approval_id, resolution_digest(request)),
    )
    if record is None:
        return
    fields = await store.load_checkpoint_fields([request.session_id], _CONTINUABLE_CHECKPOINT_KEYS)
    checkpoint, redactor = fields.get(request.session_id), app._secret_redactor
    if checkpoint is None:
        return
    copied = copy_durable_json_value(checkpoint, "checkpoint")
    waiting = pending_approval_reader._pending_approval_from_owned_checkpoint(
        None, copied, redactor=redactor
    )
    if waiting is not None and waiting.approval_id == request.approval_id:
        intent = pending_approval_reader._approval_resolution_intent_from_owned_checkpoint(
            copied, redactor=redactor
        )
        # The round kept what it carries out, which is the expiry's denial of a late one.
        accepted, _ = approval_support.accepted_resolution(request, waiting, intent, app._clock())
        validate_gate_restoration_request(record, accepted, redactor=redactor)


async def finish_tool_approval(
    app: CayuApp,
    session_id: str,
    *,
    approval_id: str,
    task_worker_id: str | None,
    task_handoff_id: str | None,
    loop_policies: tuple[LoopPolicy, ...],
    context: CollaborationAccessContext | None,
    automatic: bool = False,
) -> AsyncGenerator[Event, None]:
    """The stream behind ``CayuApp.finish_tool_approval``, with private identifiers.

    ``automatic``: no person or application asked for it, a process that started did.
    """

    decision_under_way(session_id)
    session = await app._runtime_session_store.load(session_id)
    if session is None:
        raise KeyError(f"Session not found: {session_id}")
    await app._require_participant_execution(session, context)
    fields = await app._runtime_session_store.load_checkpoint_fields(
        [session_id], _FINISH_OPEN_CHECKPOINT_KEYS
    )
    checkpoint = fields.get(session_id)
    stored = StoredApproval.read(
        checkpoint,
        session_id=session_id,
        approval_id=approval_id,
        redactor=app._secret_redactor,
    )
    if stored is None:
        # Closing the session took the decision away, unless the approval closed before it.
        store = app._runtime_session_store
        closing = f"approval-close:{approval_id}"
        if await store.load_runtime_publication_receipt(session_id, closing) is None:
            require_not_closed(checkpoint)
        return
    stored.automatic = automatic
    if automatic and stored._approval.task_id is not None:
        raise LeftToOthers("its task's own recovery continues it")
    request = stored.request(
        task_worker_id=task_worker_id,
        task_handoff_id=task_handoff_id,
        loop_policies=loop_policies,
    )
    stream = app._resolve_tool_approval_private(request, participant_context=context, stored=stored)
    async with aclosing(stream) as events:
        async for event in events:
            yield event
