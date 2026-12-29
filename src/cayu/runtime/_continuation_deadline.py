"""Pick and store the execution deadline a stored session continues under.

A session keeps the deadline it started with, with these changes applied here
before it continues:

- the resume, approval or answer carries ``execution_deadline``: that deadline
  replaces the stored one after a fresh admission check;
- a person settles an approval or answers a question on a top-level session
  whose deadline was only the default for runs started inside a task handler
  (origin ``run_default``): the session gets back the time it had left when it
  paused, so the wait for the person doesn't count;
- a fresh standing turn replaces a completed root's inherited worker
  default with the new handler's fixed default at atomic admission;
- a resume that asks for it replaces a top-level session's inherited default with
  the caller's own, in the admission itself;
- a task event durably bounds any existing session it continues, including
  approvals and answers, before work runs under that bound.

Explicit and enclosing-scope deadlines are never extended without a request.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from cayu.approvals.tools import ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.approvals.wakes import PENDING_WAKE_CHECKPOINT_KEY
from cayu.deadlines import (
    ACTIVE_TIME_LIMIT_SOURCE,
    EXECUTION_DEADLINE_METADATA_KEYS,
    TASK_EVENT_BINDING_METADATA_KEY,
    ExecutionDeadline,
    ExecutionDeadlineRenewal,
    _independent_run_default,
    active_time_limit_in_force,
    current_task_event_deadline,
    deadline_from_metadata,
    effective_deadline,
    independent_event_deadline,
    renewal_from_metadata,
    resumed_execution_deadline,
    task_event_deadline_from_metadata,
    waiting_for_a_person_counts,
)
from cayu.events import Event, EventType
from cayu.runtime import _tool_call_replay as tool_call_replay
from cayu.runtime._run_limit_stream import DeadlineOutcomeAdmission
from cayu.sessions._deadline_replacement import (
    RUN_IN_PROGRESS_STATUSES,
    ExecutionDeadlineAdmission,
    continuation_event_metadata,
    execution_deadline_metadata_snapshot,
    metadata_with_execution_deadline,
    metadata_without_task_event,
    require_execution_deadline_admission,
)
from cayu.sessions._pending_approval_reader import PENDING_TOOL_APPROVAL_CHECKPOINT_KEY
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict
from cayu.sessions.requests import ResumeRequest
from cayu.sessions.store import SessionStore

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.collaboration.access import CollaborationAccessContext

ContinuationRequest = ResumeRequest | ToolApprovalRequest | UserInputResponse

# Pauses whose wait does not spend a run-default execution deadline; a sleep in
# sleep_until is one, though no person ends it.
HUMAN_WAIT_INTERRUPTIONS = frozenset(
    {"tool_approval_required", "user_input_required", "wake_scheduled"}
)
_LIFECYCLE_EVENTS = (
    EventType.SESSION_STARTED,
    EventType.SESSION_RESUMED,
    EventType.SESSION_COMPLETED,
    EventType.SESSION_FAILED,
    EventType.SESSION_INTERRUPTED,
)


async def human_wait_pause(store: SessionStore, session: Session) -> Event | None:
    """Find the current pause, ignoring conflict reports for that same approval."""

    before_sequence = None
    conflict_approval_id = None
    while True:
        records = await store.query_events(
            EventQuery(
                session_id=session.id,
                event_types=_LIFECYCLE_EVENTS,
                order_by=EventOrder.SEQUENCE_DESC,
                before_sequence=before_sequence,
                limit=1,
            )
        )
        if not records:
            return None
        event = records[0].event
        interruption = event.payload.get("interruption_type")
        if (
            event.type != EventType.SESSION_INTERRUPTED
            or interruption not in HUMAN_WAIT_INTERRUPTIONS
        ):
            return None
        if interruption != "tool_approval_required":
            return event if conflict_approval_id is None else None
        approval = event.payload.get("approval")
        approval_id = approval.get("approval_id") if isinstance(approval, dict) else None
        if conflict_approval_id is not None and approval_id != conflict_approval_id:
            return None
        if event.payload.get("approval_retry_conflict") is not True:
            return event
        # Reporting a conflict didn't resume execution or renew its deadline.
        # Keep the pause's timestamp and ID, including across repeated retries.
        if not isinstance(approval_id, str):
            return None
        conflict_approval_id = approval_id
        before_sequence = records[0].sequence


async def renewed_human_wait_deadline(
    store: SessionStore, session: Session
) -> tuple[ExecutionDeadline, ExecutionDeadlineRenewal] | None:
    """The deadline that leaves out a person's wait, or ``None`` when the wait counts.

    The time left is fixed the first time a pause is settled and stored with
    the renewed deadline, so settling the same pause again gives back the
    same time rather than the earlier renewal's.
    """

    stored = session.execution_deadline
    if _inherited_its_deadline(session):
        # A task event that ends first is stored in its place. The wait is given back to the
        # session's own deadline; the event still bounds this turn where the renewal is stored.
        stored = deadline_from_metadata(metadata_without_task_event(session.metadata))
    if stored.expires_at is None or waiting_for_a_person_counts(
        stored, top_level=session.parent_session_id is None
    ):
        return None
    pause = await human_wait_pause(store, session)
    if pause is None:
        return None
    recorded = renewal_from_metadata(session.metadata)
    if recorded is not None and recorded.pause_event_id == pause.id:
        left_at_pause = recorded.seconds_left
    else:
        left_at_pause = (stored.expires_at - pause.timestamp).total_seconds()
    if left_at_pause <= 0:
        # It had already run out when the session paused; nothing to give back.
        return None
    renewed = ExecutionDeadline.after(left_at_pause, source=stored.source, scope=stored.scope)
    enclosing = independent_event_deadline(ExecutionDeadline(), explicit=True)
    assert renewed.expires_at is not None
    if enclosing.expires_at is not None and enclosing.expires_at < renewed.expires_at:
        # Never outlive the scope the decision is settled in.
        renewed = enclosing.model_copy(update={"source": stored.source, "scope": stored.scope})
    renewed = renewed.with_origin("run_default")
    return renewed, ExecutionDeadlineRenewal(pause_event_id=pause.id, seconds_left=left_at_pause)


async def continuation_deadline_replacement(
    store: SessionStore,
    session: Session,
    requested: ExecutionDeadline | None,
    *,
    human_decision: bool,
    worker_default: ExecutionDeadline | None = None,
    checkpoint: dict[str, Any] | None = None,
) -> tuple[ExecutionDeadline, ExecutionDeadlineRenewal | None] | None:
    """The admitted deadline to store before ``session`` continues; ``None`` keeps its own.

    ``requested`` is the request's ``execution_deadline``. ``human_decision``
    says the continuation settles an approval or answers a question. Returns
    the deadline with the renewal record to store beside it. Nothing is
    replaced while a run is in progress: that run already holds the deadline
    it was admitted with, and the request is a replay or loses the race.
    """

    if session.status in RUN_IN_PROGRESS_STATUSES:
        return None
    if checkpoint is None:
        checkpoint = await store.load_checkpoint(session.id) or {}
    allow_rebind = not human_decision and not _has_pending_pause(checkpoint)
    metadata = continuation_event_metadata(
        session.metadata, session.status, explicit=requested is not None, allow_rebind=allow_rebind
    )
    event_rebound = metadata is not session.metadata
    if event_rebound:
        session = session.model_copy(update={"metadata": metadata})
    # Like a stored event, a live cap is an enclosing limit. Adapters can then
    # round-trip it with its origin without turning it into a session edit.
    event = current_task_event_deadline().with_origin("enclosing")
    stored_event = task_event_deadline_from_metadata(session.metadata)
    event_changed = event_rebound or (
        event.expires_at is not None
        and (stored_event.expires_at is None or event.expires_at < stored_event.expires_at)
    )
    renewal: ExecutionDeadlineRenewal | None = None
    if requested is not None:
        replacement = requested.with_origin("explicit")
    elif worker_default is not None:
        replacement = worker_default
    elif human_decision:
        renewed = await renewed_human_wait_deadline(store, session)
        if renewed is None:
            if not event_changed:
                return None
            replacement = session.execution_deadline
        else:
            replacement, renewal = renewed
    elif event_changed:
        replacement = session.execution_deadline
    else:
        return None
    # An event may admit a pre-existing session, but its outer bound must be
    # durable before any resumed work runs. Ordinary transient scopes still
    # cannot silently tighten a stored execution.
    retained = requested.with_origin("explicit") if requested is not None else replacement
    replacement = effective_deadline(replacement, stored_event, event)
    resumed_execution_deadline(replacement).require_admission("resume")
    stored = session.execution_deadline
    if (
        requested is None
        and renewal is None  # an event can hide a renewed deadline
        and worker_default is None
        and not event_changed
        and stored.expires_at == replacement.expires_at
        and stored.origin == replacement.origin
    ):
        return None
    # Stores apply the event bound atomically. Preserve the independent explicit
    # or renewed bound so the next event restores the current session limit.
    if renewal is None and requested is None and worker_default is None:
        retained = replacement
    retained = retained.model_copy()
    retained._event_rebinding_allowed = event_rebound and allow_rebind
    return retained, renewal


def _continues_the_session_as_it_is(
    request: ToolApprovalRequest | UserInputResponse,
    checkpoint: dict[str, Any],
) -> bool:
    """Whether the approval or answer names the exact pause the session waits on."""

    if type(request) is ToolApprovalRequest:
        pending = checkpoint.get(PENDING_TOOL_APPROVAL_CHECKPOINT_KEY)
        return (
            isinstance(pending, dict)
            and pending.get("approval_id") == request.approval_id
            and pending.get("tool_round_id") == request.tool_round_id
            and pending.get("tool_call_id") == request.tool_call_id
        )
    assert type(request) is UserInputResponse
    pending = checkpoint.get("pending_user_input")
    return isinstance(pending, dict) and pending.get("input_id") == request.input_id


@dataclass(frozen=True)
class _ResumeDeadlineState:
    """Planned resume deadline state threaded through recovery as one argument."""

    admission: ExecutionDeadlineAdmission | None = None
    session_instance_id: str | None = None
    run_epoch: int | None = None
    status: SessionStatus | None = None
    deadline_metadata: dict[str, Any] | None = None
    blocked: bool = False

    @classmethod
    def from_session(cls, session: Session, *, blocked: bool = False) -> _ResumeDeadlineState:
        return cls(
            session_instance_id=session.instance_id,
            run_epoch=session.run_epoch,
            status=session.status,
            deadline_metadata=execution_deadline_metadata_snapshot(session.metadata),
            blocked=blocked,
        )

    def require_matches(self, session: Session) -> None:
        if self.admission is not None:
            if session.instance_id != self.admission.session_instance_id:
                raise SessionStatusConflict(
                    "The session was replaced before this turn could resume."
                )
            require_execution_deadline_admission(session, self.admission)
            return
        if self.session_instance_id is None:
            raise SessionStatusConflict("The session was created after resume planning.")
        if session.instance_id != self.session_instance_id:
            raise SessionStatusConflict("The session was replaced before this turn could resume.")
        if (
            session.run_epoch != self.run_epoch
            or session.status is not self.status
            or execution_deadline_metadata_snapshot(session.metadata) != self.deadline_metadata
        ):
            raise SessionRunFenced(
                f"Session {session.id} changed before its execution deadline could be replaced."
            )


@dataclass(frozen=True)
class ContinuationDeadlinePlan:
    """The session as loaded for a continuation, and the deadline to store at admission.

    ``deadline`` is ``None`` when nothing is left to store at admission: the
    stored deadline stays, or a store without in-run replacement already
    stored it (see ``plan_continuation_deadline``).
    """

    session: Session
    deadline: ExecutionDeadline | None = None
    renewal: ExecutionDeadlineRenewal | None = None
    deadline_admission: ExecutionDeadlineAdmission | None = None
    resume_state: _ResumeDeadlineState | None = None

    def timed_session(self) -> Session:
        """The session as it will be stored, for timing the continuation before admission."""
        if self.deadline_admission is not None:
            metadata = {
                key: value
                for key, value in self.session.metadata.items()
                if key not in EXECUTION_DEADLINE_METADATA_KEYS
            }
            metadata.update(self.deadline_admission.target_metadata)
            return self.session.model_copy(update={"metadata": metadata})
        if self.deadline is None:
            return self.session
        return self.session.model_copy(
            update={
                "metadata": metadata_with_execution_deadline(
                    self.session.metadata, self.deadline, self.renewal, status=self.session.status
                )
            }
        )

    async def commit(self, store: SessionStore, admission: DeadlineOutcomeAdmission) -> Session:
        """Store the deadline from inside the run its decision was admitted as."""
        if (
            self.deadline is None
            or admission.session_id != self.session.id
            or admission.run_epoch is None
        ):
            raise RuntimeError("A settle's deadline can be stored only by its admitted run.")
        return await store.replace_execution_deadline(
            self.session.id,
            self.deadline,
            expected_session_instance_id=admission.session_instance_id,
            expected_run_epoch=admission.run_epoch,
            renewal=self.renewal,
        )


class SettleAdmissionHook(Protocol):
    async def __call__(self, *, decision_admitted: bool = True) -> Session | None: ...


def after_settle_admission(
    store: SessionStore,
    plan: ContinuationDeadlinePlan | None,
    admission: DeadlineOutcomeAdmission,
    authority: Callable[[], Awaitable[None]] | None,
) -> SettleAdmissionHook | None:
    """Recheck task authority inside the admitted run, then store the deadline.

    A run admitted only to report a conflicting approval still needs the
    authority check, but its decision cannot replace the stored deadline.
    """

    if authority is None and (plan is None or plan.deadline is None):
        return None

    async def admitted(*, decision_admitted: bool = True) -> Session | None:
        if authority is not None:
            await authority()
        if decision_admitted and plan is not None and plan.deadline is not None:
            return await plan.commit(store, admission)
        return None

    return admitted


def _replaces_deadlines(store: SessionStore) -> bool:
    from cayu.sessions.store import SessionStore as BaseSessionStore

    # The bound method, so an instance-level override counts too.
    method = getattr(store.replace_execution_deadline, "__func__", None)
    return method is not BaseSessionStore.replace_execution_deadline


async def _store_before_admission(
    store: SessionStore,
    current: Session,
    deadline: ExecutionDeadline,
    renewal: ExecutionDeadlineRenewal | None,
    *,
    explicit: bool,
) -> Session:
    try:
        return await store.replace_execution_deadline(
            current.id,
            deadline,
            expected_session_instance_id=current.instance_id,
            expected_run_epoch=current.run_epoch,
            renewal=renewal,
        )
    except NotImplementedError:
        if explicit:
            raise
        # Automatic renewal is optional for external stores. Keep enforcing
        # their stored deadline when the adapter cannot replace it.
        return current


def _supports_invocation_lifecycle_v1(store: SessionStore) -> bool:
    checker = getattr(store, "_supports_invocation_lifecycle_command_protocol", None)
    return callable(checker) and checker() is True


def _supports_atomic_resume_deadline_admission(store: SessionStore) -> bool:
    """Require an explicit native declaration on the concrete store class itself."""
    concrete_declarations = type.__getattribute__(type(store), "__dict__")
    return (
        concrete_declarations.get("_supports_atomic_resume_deadline_admission") is True
        and _replaces_deadlines(store)
        and bool(getattr(store, "replaces_execution_deadline_in_admitted_run", False))
    )


def _has_pending_wake(checkpoint: dict[str, Any]) -> bool:
    if checkpoint.get(PENDING_WAKE_CHECKPOINT_KEY):
        return True
    pending_input = checkpoint.get("pending_user_input")
    return isinstance(pending_input, dict) and pending_input.get("wake") is not None


def _has_pending_pause(checkpoint: dict[str, Any]) -> bool:
    return bool(
        checkpoint.get(PENDING_TOOL_APPROVAL_CHECKPOINT_KEY)
        or checkpoint.get("pending_user_input")
        or checkpoint.get(PENDING_WAKE_CHECKPOINT_KEY)
    )


async def _has_elected_approval_replay(
    store: SessionStore, session: Session, checkpoint: dict[str, Any]
) -> bool:
    if checkpoint.get("pending_user_input") or checkpoint.get(PENDING_WAKE_CHECKPOINT_KEY):
        return False
    return (
        await tool_call_replay.elected_approval_replay_round_id(store, session, checkpoint)
        is not None
    )


async def require_settled_resume_deadline(
    store: SessionStore, session: Session, checkpoint: dict[str, Any]
) -> None:
    """Check a new text turn without the planner's possible pre-admission write."""
    if not _has_pending_pause(checkpoint):
        replacement = await continuation_deadline_replacement(
            store, session, None, human_decision=False, checkpoint=checkpoint
        )
        if replacement is not None and _replaces_deadlines(store):
            # The calculation already checked the rebound event and independent limit.
            return
    resumed_execution_deadline(session.execution_deadline).require_admission("resume")


class _ParticipantExecutionOwner(Protocol):
    @property
    def _require_participant_execution(
        self,
    ) -> Callable[[Session, CollaborationAccessContext | None], Awaitable[None]]: ...


async def _require_execution_authority(
    owner: _ParticipantExecutionOwner,
    current: Session,
    participant_context: CollaborationAccessContext | None,
) -> None:
    from cayu.resource_access import current_binding

    binding = current_binding()
    if binding is not None and binding != current.invocation.resource_access:
        from cayu._resource_access_errors import ResourceAccessDenied

        raise ResourceAccessDenied()
    await owner._require_participant_execution(current, participant_context)


async def standing_turn_deadline(
    store: SessionStore, session: Session, checkpoint: dict[str, Any]
) -> tuple[ExecutionDeadline | None, bool]:
    """Check before election and plan again on the exact predecessor at resume."""
    if session.status is not SessionStatus.COMPLETED or _has_pending_pause(checkpoint):
        raise SessionStatusConflict("A standing turn requires a settled predecessor.")
    # Rebinding restores this same independent base. An earlier event can
    # mask it, including when the event stays in force across this turn.
    binding = session.metadata.get(TASK_EVENT_BINDING_METADATA_KEY)
    stored = session.execution_deadline
    if isinstance(binding, dict):
        stored = ExecutionDeadline.model_validate(binding["base_deadline"]).with_origin(
            binding.get("base_origin")
        )
    worker_default = None
    if session.parent_session_id is None:
        default = _independent_run_default()
        # An unlimited worker leaves no deadline metadata. An event can also
        # retain its unbounded base without the worker source.
        if (stored.origin == "run_default" and stored.source == "task_worker") or (
            stored.expires_at is None
            and stored.origin in (None, "run_default")
            and default is not None
            and default.expires_at is not None
        ):
            worker_default = default
    replacement = await continuation_deadline_replacement(
        store,
        session,
        None,
        human_decision=False,
        checkpoint=checkpoint,
        worker_default=worker_default,
    )
    if replacement is None:
        resumed_execution_deadline(session.execution_deadline).require_admission("resume")
        return None, False
    if not _supports_atomic_resume_deadline_admission(store):
        raise NotImplementedError("Standing deadline changes require atomic resume admission.")
    return replacement[0], worker_default is not None


async def plan_continuation_deadline(
    app: CayuApp,
    session: Session,
    request: ContinuationRequest,
    *,
    participant_context: CollaborationAccessContext | None,
    standing_turn: bool = False,
    read: dict[str, Any] | None = None,
) -> ContinuationDeadlinePlan | None:
    """Plan the execution deadline for a resume, approval, or user-input continuation.

    Built-in stores commit settled resume deadline changes atomically inside
    ``transition_status_and_checkpoint``; other non-atomic adapters store them
    before admission after checking lifecycle v1 (and inherited
    ``admit_session_invocation`` prerequisites when using the default method),
    so a later admission failure or concurrent change can still leave that
    separate write in place. Approvals and answers keep committing after
    decision admission on stores with
    ``replaces_execution_deadline_in_admitted_run`` and before admission on
    other adapters. ``read`` is the checkpoint that the caller read after ``session``;
    it is used while that run is still the session's latest.
    """

    if isinstance(request, ResumeRequest):
        return await _plan_resume_deadline(
            app,
            session,
            request,
            participant_context=participant_context,
            standing_turn=standing_turn,
        )
    current = await app.session_store.load(session.id)
    if current is None:
        return None
    unmoved = (current.instance_id, current.run_epoch, current.status) == (
        session.instance_id,
        session.run_epoch,
        session.status,
    )
    checkpoint = (
        None
        if current.status in RUN_IN_PROGRESS_STATUSES
        else read
        if read is not None and unmoved
        else (await app.session_store.load_checkpoint(current.id) or {})
    )
    replacement = await continuation_deadline_replacement(
        app.session_store,
        current,
        request.execution_deadline,
        human_decision=True,
        checkpoint=checkpoint,
    )
    if (
        replacement is None
        or checkpoint is None
        or not _continues_the_session_as_it_is(request, checkpoint)
    ):
        return ContinuationDeadlinePlan(session=current)
    explicit = request.execution_deadline is not None
    if not _replaces_deadlines(app.session_store):
        if explicit:
            raise NotImplementedError(
                "This SessionStore does not support replace_execution_deadline."
            )
        return ContinuationDeadlinePlan(session=current)
    await _require_execution_authority(app, current, participant_context)
    deadline, renewal = replacement
    if not getattr(app.session_store, "replaces_execution_deadline_in_admitted_run", False):
        stored = await _store_before_admission(
            app.session_store, current, deadline, renewal, explicit=explicit
        )
        return ContinuationDeadlinePlan(session=stored)
    return ContinuationDeadlinePlan(session=current, deadline=deadline, renewal=renewal)


def _renewed_inherited_default(
    store: SessionStore, session: Session, request: ResumeRequest
) -> ExecutionDeadline | None:
    """The caller's own default, for a request that renews the one ``session`` inherited.

    ``None`` keeps the stored deadline. What the session inherited is its bound without the
    task event's, which can hide it. The caller's is likewise its handler's, unbounded outside
    one, within any scope around the call; its event is bound in the same admission. A store
    that can't replace the deadline in the admission keeps the stored one, so a refused resume
    never changes it."""

    if (
        not request._renews_inherited_deadline
        or request.execution_deadline is not None
        or not _renews_inherited_default(store, session)
    ):
        return None
    enclosing = independent_event_deadline(ExecutionDeadline(), explicit=True)
    current = effective_deadline(_independent_run_default() or ExecutionDeadline(), enclosing)
    # Only this call's, so a later one renews it again.
    return current.with_origin("run_default")


def session_deadline_passed(
    store: SessionStore, session: Session, requested: ExecutionDeadline | None
) -> bool:
    """Whether the deadline refuses every later turn for new content, whichever event it is for.

    That is ``requested``, the turn's own, or else the session's own behind any task event's. One
    it inherited from a task handler is renewed instead, where the resume can renew it."""

    if requested is not None:
        return requested.expired
    own = deadline_from_metadata(metadata_without_task_event(session.metadata))
    return own.expired and not _renews_inherited_default(store, session)


def _renews_inherited_default(store: SessionStore, session: Session) -> bool:
    return (
        session.parent_session_id is None
        and _supports_atomic_resume_deadline_admission(store)
        and _inherited_its_deadline(session)
        and (active_time_limit_in_force() or not _took_active_time_limit(session))
    )


def _took_active_time_limit(session: Session) -> bool:
    """Whether the deadline is an item's remaining time, which a new handler call can't restart.

    Only a caller inside ``active_time_limit``, whose default counts the work done since, may
    replace it."""
    binding = session.metadata.get(TASK_EVENT_BINDING_METADATA_KEY)
    own = (
        ExecutionDeadline.model_validate(binding["base_deadline"])
        if isinstance(binding, dict)
        else session.execution_deadline
    )
    return own.source == ACTIVE_TIME_LIMIT_SOURCE


def _inherited_its_deadline(session: Session) -> bool:
    stored = session.execution_deadline
    binding = session.metadata.get(TASK_EVENT_BINDING_METADATA_KEY)
    if isinstance(binding, dict):
        # Beside an event the record names the session's own bound, which the stored deadline
        # is, or the event's where that ends first. Any other was set for the session since.
        event = task_event_deadline_from_metadata(session.metadata)
        return binding.get("base_origin") == "run_default" and (
            stored.origin == "run_default" or stored.expires_at == event.expires_at
        )
    return stored.origin == "run_default"


async def _plan_resume_deadline(
    app: CayuApp,
    current: Session,
    request: ResumeRequest,
    *,
    participant_context: CollaborationAccessContext | None,
    standing_turn: bool = False,
) -> ContinuationDeadlinePlan:
    await _require_execution_authority(app, current, participant_context)
    if standing_turn and (
        request.expected_session_instance_id is None
        or request.expected_session_instance_id != current.instance_id
        or request.expected_run_epoch != current.run_epoch
        or request.session_id != current.id
        or request.execution_deadline is not None
        or not request.messages
    ):
        raise SessionRunFenced("Standing resume no longer matches the pinned turn.")
    source = _ResumeDeadlineState.from_session(current)
    if current.status in RUN_IN_PROGRESS_STATUSES:
        return ContinuationDeadlinePlan(session=current, resume_state=source)
    checkpoint = await app.session_store.load_checkpoint(current.id) or {}
    if _has_pending_wake(checkpoint):
        current.execution_deadline.require_admission("resume")
        requested = (
            None
            if request.execution_deadline is None
            else request.execution_deadline.with_origin("explicit")
        )
        if requested is not None:
            requested.require_admission("resume")
        event = effective_deadline(
            task_event_deadline_from_metadata(current.metadata),
            current_task_event_deadline(),
        )
        if event.expired:
            resumed_execution_deadline(event).require_admission("resume")
        if requested is not None:
            resumed_execution_deadline(effective_deadline(requested, event)).require_admission(
                "resume"
            )
        return ContinuationDeadlinePlan(
            session=current,
            resume_state=_ResumeDeadlineState.from_session(current, blocked=True),
        )
    if standing_turn:
        planned, replace_worker_default = await standing_turn_deadline(
            app.session_store, current, checkpoint
        )
        replacement = None if planned is None else (planned, None)
    else:
        worker_default = _renewed_inherited_default(app.session_store, current, request)
        replacement = await continuation_deadline_replacement(
            app.session_store,
            current,
            request.execution_deadline,
            human_decision=False,
            worker_default=worker_default,
            checkpoint=checkpoint,
        )
        replace_worker_default = worker_default is not None
    if _has_pending_pause(checkpoint) and not await _has_elected_approval_replay(
        app.session_store, current, checkpoint
    ):
        return ContinuationDeadlinePlan(
            session=current,
            resume_state=_ResumeDeadlineState.from_session(current, blocked=True),
        )
    if request.expected_session_instance_id not in (
        None,
        current.instance_id,
    ) or request.expected_run_epoch not in (None, current.run_epoch):
        return ContinuationDeadlinePlan(session=current, resume_state=source)
    atomic_resume = _supports_atomic_resume_deadline_admission(app.session_store)
    deadline: ExecutionDeadline | None = None
    renewal: ExecutionDeadlineRenewal | None = None
    assert source.deadline_metadata is not None
    target_metadata = source.deadline_metadata
    if replacement is not None:
        deadline, renewal = replacement
        # A separate deadline write cannot carry the proof that no human wait remains.
        if (
            not atomic_resume
            and current.status in {SessionStatus.FAILED, SessionStatus.INTERRUPTED}
            and deadline._event_rebinding_allowed
        ):
            raise NotImplementedError(
                "Changing a failed or interrupted turn's event requires atomic resume admission."
            )
        explicit = request.execution_deadline is not None
        if not _replaces_deadlines(app.session_store):
            if explicit:
                raise NotImplementedError(
                    "This SessionStore does not support replace_execution_deadline."
                )
            return ContinuationDeadlinePlan(session=current, resume_state=source)
        if not atomic_resume:
            if not _supports_invocation_lifecycle_v1(app.session_store):
                raise NotImplementedError(
                    "This SessionStore does not support invocation lifecycle command version 1."
                )
            admit = getattr(app.session_store, "admit_session_invocation", None)
            admit_func = getattr(admit, "__func__", None)
            inherited_wrapper = getattr(
                type(app.session_store), "_runtime_inherited_admit_session_invocation", None
            )
            if admit_func is SessionStore.admit_session_invocation or (
                inherited_wrapper is not None and admit_func is inherited_wrapper
            ):
                app.session_store._require_inherited_invocation_admission_capabilities()
            stored = await _store_before_admission(
                app.session_store, current, deadline, renewal, explicit=explicit
            )
            return ContinuationDeadlinePlan(
                session=stored, resume_state=_ResumeDeadlineState.from_session(stored)
            )
        updated_metadata = metadata_with_execution_deadline(
            current.metadata,
            deadline,
            renewal,
            status=current.status,
            replace_worker_default=replace_worker_default,
        )
        target_metadata = execution_deadline_metadata_snapshot(updated_metadata)
    if not atomic_resume:
        return ContinuationDeadlinePlan(session=current, resume_state=source)
    admission = ExecutionDeadlineAdmission(
        session_instance_id=current.instance_id,
        expected_run_epoch=current.run_epoch,
        expected_status=current.status,
        expected_metadata=source.deadline_metadata,
        target_metadata=target_metadata,
    )
    return ContinuationDeadlinePlan(
        session=current,
        deadline=deadline,
        renewal=renewal,
        deadline_admission=admission,
        resume_state=_ResumeDeadlineState(admission=admission),
    )
