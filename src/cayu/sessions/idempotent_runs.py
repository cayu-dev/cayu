"""``run_once`` — run a named session, or return the outcome it already reached.

A handler that names its sessions deterministically (``<run>-<finding>-verify``)
can call ``run_once`` for every step. After a restart it gets each finished
step's stored outcome back without a model call and pays only for steps that
never finished.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from cayu.events import Event, EventType, event_with_durable_sequence
from cayu.resource_access import _runtime_owned_store_access, current_binding
from cayu.sessions._run_attempt_ids import attempt_prefix
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.outcomes import RunOutcome, run_to_completion
from cayu.sessions.records import Session, SessionStatus, _require_bounded_session_id

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.requests import RunRequest

# The statuses ``run_to_completion`` can return. A stored session in one of
# them has a settled outcome; any other status means a run still owns it or was
# lost before it ended.
_SETTLED_STATUSES = frozenset(
    {SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.INTERRUPTED}
)
_INVOCATION_OPENING_EVENTS = frozenset(
    {EventType.INTERACTION_STARTED, EventType.INTERACTION_RESUMED}
)
# Within one invocation the session starts or resumes, then settles with a
# terminal event; ``None`` marks an opening.
_SESSION_BOUNDARY_EVENTS: dict[str, SessionStatus | None] = {
    EventType.SESSION_STARTED: None,
    EventType.SESSION_RESUMED: None,
    EventType.SESSION_COMPLETED: SessionStatus.COMPLETED,
    EventType.SESSION_FAILED: SessionStatus.FAILED,
    EventType.SESSION_INTERRUPTED: SessionStatus.INTERRUPTED,
}
_EVENT_PAGE_SIZE = 5000


class RunOnceRefused(ValueError):
    """The session a repeated request names, or named, can't answer it; nothing was run."""

    def __init__(self, session_id: str, message: str) -> None:
        self.session_id = session_id
        super().__init__(message)


class RunOnceMismatch(RunOnceRefused):
    """The stored session was started for a different agent, structured output or tool call."""

    def __init__(
        self,
        session_id: str,
        field: Literal["agent_name", "structured_output", "tool_call"],
        message: str,
    ) -> None:
        self.field = field
        super().__init__(session_id, message)


class RunOnceSessionNotFinished(RunOnceRefused):
    """The stored session has no settled outcome; ``run_once`` left it unchanged.

    The session is either still running somewhere or was abandoned when its
    worker died, possibly after its status changed but before its terminal
    event was published. Start a fresh attempt under a new session id, and
    settle the old one with the session recovery APIs if it was abandoned.
    """

    def __init__(
        self, session_id: str, status: SessionStatus, *, reason: str | None = None
    ) -> None:
        self.status = status
        state = status.value if reason is None else f"{status.value} but {reason}"
        super().__init__(
            session_id,
            f"Session {session_id!r} exists but is {state}, so it has not finished; run_once "
            "left it unchanged. Start a new attempt under a different session id, and "
            "recover or interrupt the old session if its run was abandoned.",
        )


class RunOnceSessionDeleted(RunOnceRefused):
    """The request's session was deleted, and with it the record of what it did.

    ``run_once``, ``CayuApp.run_tool_call_once`` and ``CayuApp.propose_tool_call_once`` raise
    this instead of running again: the work may have been done. Name it anew to do it again.
    """


async def session_was_deleted(app: CayuApp, session_id: str, *, own_call: bool = False) -> bool:
    """Whether a repeated call finds that its session was deleted, not only absent.

    Under scoped access only a session ID the runtime derived from the caller's own call
    (``own_call``) tells that. Any other may have named a session of somebody else's, so the
    answer is ``False``, and starting the run then refuses the ID as one that is taken.
    """

    if not own_call and current_binding() is not None:
        return False
    # A tool may repeat its call, but the receipts are the runtime's to read.
    async with _runtime_owned_store_access():
        return await app.session_store.is_session_id_retired(session_id)


async def refuse_deleted_run(app: CayuApp, session_id: str, *, own_call: bool = False) -> None:
    """Refuse a run whose session was deleted. Ask once ``load`` found no session.

    Nothing may be staged or created before: a retired ID also makes the task store and the
    artifact store refuse the session, with errors that don't say why.
    """

    if await session_was_deleted(app, session_id, own_call=own_call):
        raise _deleted_run(session_id)


def _deleted_run(session_id: str) -> RunOnceSessionDeleted:
    return RunOnceSessionDeleted(
        session_id,
        f"Session {session_id!r} was deleted, so what it did is unknown; nothing was run. "
        "Use a new session id to do the work again.",
    )


def run_once_attempt_id(session_id: str, attempt: int) -> str:
    """The session id ``run_once(..., attempts=N)`` gives one attempt, counted from 1.

    The first attempt keeps ``session_id``; attempt 2 of ``report-7`` is
    ``report-7~attempt-2``.
    """

    if type(attempt) is not int or attempt < 1:
        raise ValueError("A run_once attempt must be an integer of at least 1.")
    if attempt == 1:
        return session_id
    return _require_bounded_session_id(f"{attempt_prefix(session_id)}{attempt}", "session_id")


async def run_once(app: CayuApp, request: RunRequest, *, attempts: int = 1) -> RunOutcome:
    """Run ``request`` unless its session already ran, and return the outcome.

    ``request.session_id`` is required and names the work:

    - No session with that id: run it with :func:`run_to_completion`.
    - A session with that id ended ``COMPLETED``, ``FAILED`` or ``INTERRUPTED``:
      return the :class:`RunOutcome` of its latest run, resume or approval
      continuation, rebuilt from stored events (status, final text, structured
      output, usage, tool calls and error) without calling the model. The session's agent and structured-output spec must match the
      request, or :class:`RunOnceMismatch` is raised.
    - A session with that id is still pending, running or interrupting, or its
      terminal event was never published: raise
      :class:`RunOnceSessionNotFinished` and leave the session unchanged.
    - A session with that id was deleted with ``CayuApp.delete_session``: raise
      :class:`RunOnceSessionDeleted`. Retention and ``SessionStore.delete_session`` leave
      nothing that says so, and the request runs again.

    A failed or interrupted session is returned as it ended; check
    ``outcome.ok`` and use a new session id to redo it. Messages and other request fields are not compared, so give each distinct
    piece of work its own session id. A setup failure is not stored, so its
    reused outcome has no ``error_detail``.

    ``attempts`` is how many sessions this work may use in all, over every call.
    With more than one, ``run_once`` returns the first attempt that completed, or
    the last one that didn't:

    - Attempts run one after another, each a new session named by
      :func:`run_once_attempt_id`. Later calls read the earlier attempts back.
    - Another attempt starts only if the last one ended by itself and received nothing but
      this request. It is then closed for good: it can be read or forked, not resumed.
      ``cayu guide lost-worker`` lists what counts. Any other attempt is returned: continue
      it under ``outcome.session_id``, or use a new session id to do the work after all.
    - An attempt whose worker is provably gone (its execution lease lapsed or its
      process died) is first settled as ``CayuApp.reconcile_orphaned_sessions``
      settles it, so the old worker can't write to it any more. Without that proof
      :class:`RunOnceSessionNotFinished` is raised, as for one that is still running.
    - :class:`RunOnceMismatch`, and a setup failure that created no session, end
      the call and use no attempt.
    - No further attempt starts once ``request.execution_deadline`` has passed; it
      covers all attempts, while ``request.limits`` apply to each.
    - When an attempt that this call ran is refused by a budget or missing model price
      before any model call (``outcome.limit_reached == "estimated_cost"`` with no
      ``model.started`` event), that outcome is returned and no further attempt starts in
      this call; it counts as used, and a later call still closes it and starts the next
      attempt. A budget reached after a model call keeps starting the next attempt.
    - The last attempt that left a trace answers, also when earlier ones are gone or
      ``attempts`` is lower than before. If it was deleted, :class:`RunOnceSessionDeleted` is
      raised. Retention leaves no trace: an attempt it removed runs again unless a later one
      is left, and with all of them gone the work starts anew.

    A new attempt starts from the beginning, so its tools may repeat effects of an
    earlier one. A request attached to a task can't have more than one attempt.

    Under scoped access a deleted session's ID is refused like one that another subject's
    session has: the outcome is ``FAILED``, says that the session already exists, and
    nothing was run.
    """
    if request.session_id is not None:
        # Refuse a bad count or id before any run.
        run_once_attempt_id(request.session_id, attempts)
        if attempts > 1 or await _made_more_attempts(app, request.session_id):
            return await _run_attempts(app, request, request.session_id, attempts)
    return await run_call_once(app, request, own_call=False)


async def run_call_once(app: CayuApp, request: RunRequest, *, own_call: bool) -> RunOutcome:
    """``run_once``, told whether the session ID comes from the caller's own call."""

    session_id = request.session_id
    if session_id is None:
        raise ValueError("run_once needs request.session_id to name the session.")
    session = await app.session_store.load(session_id)
    if session is None:
        await refuse_deleted_run(app, session_id, own_call=own_call)
        outcome = await run_to_completion(app, request)
        if outcome.events:
            return outcome
        # Setup failed before any event. Another caller may have created the
        # session first; if so, answer from that session instead, or say that it was
        # deleted since.
        session = await app.session_store.load(session_id)
        if session is None:
            await refuse_deleted_run(app, session_id, own_call=own_call)
            return outcome
    outcome, _, _ = await _stored_outcome(app, session, request)
    return outcome


async def _run_attempts(
    app: CayuApp, request: RunRequest, session_id: str, attempts: int
) -> RunOutcome:
    if request.task_id is not None and attempts > 1:
        raise ValueError(
            "run_once can't make several attempts for a request with a task_id: a task "
            "belongs to one session. Leave out task_id, or retry the task."
        )
    from cayu.runtime._own_ending import close_for_next, ended_by_itself

    ran: RunOutcome | None = None
    started = 0
    settled: set[str] = set()
    while True:
        # The last attempt that left a trace decides. Every one before it was used and closed
        # for good, whatever is left of it, and also when it is past ``attempts``.
        last = await _last_attempt(app, session_id)
        used, retired = (0, False) if last is None else last
        if ran is not None and used < started:
            return ran  # Setup failed before the session existed.
        following = used + 1
        if used:
            name = run_once_attempt_id(session_id, used)
            newest = None if retired else await app.session_store.load(name)
            if newest is None:
                await refuse_deleted_run(app, name)
                if ran is not None and used == started:
                    return ran
                if current_binding() is None:
                    continue  # Deleted since its trace was read, without a receipt.
                # Not the caller's to read. The store refuses the ID, and says no more.
                following = used
            else:
                try:
                    outcome, events, last_sequence = await _stored_outcome(app, newest, request)
                except RunOnceSessionNotFinished as refused:
                    if name not in settled:
                        # Settle it if its worker is provably gone, and read everything again.
                        settled.add(name)
                        await app._reconcile_orphaned_session(newest)
                        continue
                    if ran is not None and ran.session_id == name and ran.events and ran.error:
                        refused.add_note(f"This call's own run of it raised: {ran.error}")
                    raise
                next_name = run_once_attempt_id(session_id, following)
                if (
                    outcome.ok
                    or used >= attempts
                    or request.execution_deadline.expired
                    or (used == started and _refused_by_budget_before_model(outcome, events))
                    or not await ended_by_itself(app, newest, events, next_name)
                ):
                    return outcome
                try:
                    if not await close_for_next(app, newest, last_sequence, next_name):
                        continue  # Somebody continued or messaged it meanwhile.
                except NotImplementedError:
                    return outcome  # A store that can't close it can't rule out a second run.
        # The store creates an id once, so of two callers here only one runs it.
        named = request.model_copy(
            update={"session_id": run_once_attempt_id(session_id, following)}
        )
        ran = await run_to_completion(app, named)
        started = following
        if ran.ok:
            return ran


def _refused_by_budget_before_model(outcome: RunOutcome, events: Sequence[Event]) -> bool:
    """Whether a budget or missing price refused this attempt before any model call.

    Another attempt in the same call would hit the same cap or price book, so this call
    stops and returns the refused attempt; a later call still starts the next one.
    """
    return outcome.limit_reached == "estimated_cost" and not any(
        event.type == EventType.MODEL_STARTED for event in events
    )


async def _last_attempt(app: CayuApp, session_id: str) -> tuple[int, bool] | None:
    # A tool may repeat its call, but the receipts are the runtime's to read.
    async with _runtime_owned_store_access():
        return await app.session_store.last_run_once_attempt(session_id)


async def _made_more_attempts(app: CayuApp, session_id: str) -> bool:
    """Whether an earlier call was allowed more than one attempt, and made them."""

    try:
        last = await _last_attempt(app, session_id)
    except NotImplementedError:
        return False  # Such a store never held a second attempt.
    return last is not None and last[0] > 1


async def _stored_outcome(
    app: CayuApp, session: Session, request: RunRequest
) -> tuple[RunOutcome, list[Event], int]:
    """The outcome of the latest run, with all events and the sequence of the last one."""

    from cayu.runtime._session_queries import query_all_event_records

    _require_matching_request(session, request)
    if session.status not in _SETTLED_STATUSES:
        raise RunOnceSessionNotFinished(session.id, session.status)
    records = await query_all_event_records(
        app.session_store, EventQuery(session_id=session.id, limit=_EVENT_PAGE_SIZE)
    )
    events: list[Event] = []
    for record in records:
        # Match the events ``app.run`` yields, so the outcome is the one the
        # original caller saw.
        projected = app._project_persisted_event_record_for_exposure(record)
        events.append(event_with_durable_sequence(projected.event, projected.sequence))
    # A resumed session holds several invocations (a run, a resume, an approval
    # continuation), each opening with an interaction start or resume. Rebuild
    # only the latest one, as the stream that produced it would have.
    start = next(
        (
            index
            for index in range(len(events) - 1, -1, -1)
            if events[index].type in _INVOCATION_OPENING_EVENTS
        ),
        0,
    )
    latest = events[start:]
    # The status is written before the terminal event is published. Reuse only
    # when the latest invocation's own terminal event matches it; otherwise the
    # outcome (an approval id, say) would be incomplete.
    last = next(
        (event.type for event in reversed(latest) if event.type in _SESSION_BOUNDARY_EVENTS),
        None,
    )
    if last is None or _SESSION_BOUNDARY_EVENTS[last] is not session.status:
        if await app.session_store.load(session.id) is None:
            # Deleted since it was loaded, and its events with it.
            raise _deleted_run(session.id)
        raise RunOnceSessionNotFinished(
            session.id,
            session.status,
            reason="its latest run's terminal event was never published",
        )
    outcome = RunOutcome.from_events(latest, session_id=session.id)
    return outcome, events, records[-1].sequence


def _require_matching_request(session: Session, request: RunRequest) -> None:
    from cayu.execution_profiles import ExecutionProfileComponentClass
    from cayu.runtime._resume_configuration import _structured_component
    from cayu.sessions._execution_profile_checkpoint import (
        execution_profile_from_session_metadata,
    )

    if session.agent_name != request.agent_name:
        raise RunOnceMismatch(
            session.id,
            "agent_name",
            f"Session {session.id!r} was run by agent {session.agent_name!r}, not "
            f"{request.agent_name!r}. Use a different session id for different work.",
        )
    try:
        profile = execution_profile_from_session_metadata(session.metadata)
        stored = profile.component(ExecutionProfileComponentClass.STRUCTURED_OUTPUT)
    except (KeyError, ValueError):
        stored = None
    if stored is None or stored != _structured_component(request.structured_output):
        reason = (
            "has no recorded structured output to compare with this request"
            if stored is None
            else "was run with a different structured output than this request (schema, "
            "name, strategy, retries, repair prompt, check or check argument)"
        )
        raise RunOnceMismatch(
            session.id,
            "structured_output",
            f"Session {session.id!r} {reason}. Use a different session id for different work.",
        )
