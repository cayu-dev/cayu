"""Run an inline dispatch once per chosen ``dispatch_id`` and session.

The id of the ``interaction.started`` event, which the admission itself writes, is made
from the session and the dispatch id. So the store decides between two callers, and the
event shows later that the dispatch was admitted.

One rule holds at both entrances: the id is looked up before any other check, and again
after every refusal, because another caller may have been admitted in between.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from hashlib import sha256
from typing import TYPE_CHECKING, NamedTuple

from cayu._validation import canonical_durable_json_bytes
from cayu.deadlines import resumed_execution_deadline
from cayu.events import Event, EventType
from cayu.runtime._delegated_event_stream import _close_delegated_event_stream
from cayu.runtime._task_store_operation_boundary import raise_task_store_operation_failure
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.forks import ForkRefusalReason, ForkRefused
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import KEYED_RESUME_EVENT_ID_PREFIX, ResumeRequest
from cayu.tasks.contracts import TaskCompletionDecisionRequired
from cayu.tasks.dispatch import (
    DispatchAlreadyStarted,
    DispatchHandle,
    DispatchRequest,
    DispatchStatus,
    InlineDispatcher,
    _dispatch_status_after_event,
    _validate_dispatch_handle_for_request,
    copy_dispatch_handle,
    copy_dispatch_request,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.records import EventRecord, Session
    from cayu.sessions.store import SessionStore


class ChosenStart(NamedTuple):
    """The start event that a dispatch with a chosen id gets in one session."""

    event_id: str
    session_id: str
    session_instance_id: str
    dispatch_id: str


def _chosen_start(request: DispatchRequest, session: Session | None) -> ChosenStart | None:
    # Nobody can send an id again that Cayu made up for this one request.
    if session is None or "dispatch_id" not in request.model_fields_set:
        return None
    identity = canonical_durable_json_bytes(
        ["dispatch", session.instance_id, request.dispatch_id], "dispatch identity"
    )
    return ChosenStart(
        event_id=KEYED_RESUME_EVENT_ID_PREFIX + sha256(identity).hexdigest(),
        session_id=session.id,
        session_instance_id=session.instance_id,
        dispatch_id=request.dispatch_id,
    )


def named_start(request: ResumeRequest, start: ChosenStart | None) -> ResumeRequest:
    """Give the resume of a dispatch the id of its start event, for that session only."""

    if start is None:
        return request
    request = request.model_copy(update={"expected_session_instance_id": start.session_instance_id})
    request._start_event_id = start.event_id
    return request


async def submit_dispatch(app: CayuApp, request: DispatchRequest) -> tuple[DispatchHandle, str]:
    """Give ``request`` to the app's dispatcher. Returns the handle and the private session id."""

    request = copy_dispatch_request(request)
    # Resolve at the public boundary to reject malformed or unknown aliases. Keep
    # the public request value across dispatcher boundaries so durable queues do
    # not persist private session authority; dispatch_inline resolves it again in
    # the worker that owns execution.
    session_id, _ = await app._resolve_public_session_authority(request.session_id)
    session = await app.session_store.load(session_id)
    start = (
        _chosen_start(request, session) if isinstance(app.dispatcher, InlineDispatcher) else None
    )
    try:
        await _refuse_started(app.session_store, start)
        try:
            request = await _checked(app, request, session_id, session)
        except Exception as error:
            await _refuse_started(app.session_store, start, error)
            del request, session, session_id
            raise
    except DispatchAlreadyStarted as started:
        handle = InlineDispatcher.started_handle(request, started)
    else:
        handle = await app.dispatcher.submit(app, request)
    _validate_dispatch_handle_for_request(handle=handle, request=request)
    return copy_dispatch_handle(handle), session_id


async def _checked(
    app: CayuApp, request: DispatchRequest, session_id: str, session: Session | None
) -> DispatchRequest:
    if request.task_id is not None and app.task_store is None:
        raise RuntimeError("task_store is required when DispatchRequest.task_id is set.")
    request = app._with_application_run_defaults(request, session)
    if session is not None:
        await app._run_limit_controller.fork_lineage_budget_limits(
            session, price_session_caps=False
        )
        resumed_execution_deadline(session.execution_deadline).require_admission("dispatch")
    (
        contract_rejected,
        admission_failure,
    ) = await app._session_engine.verifier_aware_task_execution_outcome(
        request.task_id, session_id=session_id
    )
    if admission_failure is not None:
        del session_id, session, request
        raise_task_store_operation_failure(admission_failure)
    if contract_rejected:
        del session_id, session, request
        raise TaskCompletionDecisionRequired(
            "Contracted tasks require the verifier-aware execution entrance."
        ) from None
    return request


async def dispatch_inline(
    app: CayuApp,
    request: DispatchRequest,
    session_id: str,
    *,
    store_resolved_session_id: str | None,
) -> AsyncGenerator[Event, None]:
    """Run ``request``, or raise ``DispatchAlreadyStarted`` when its chosen id ran before."""

    session = await app.session_store.load(session_id)
    if session is None and "dispatch_id" in request.model_fields_set:
        # One that another process creates right now would run without its id.
        raise KeyError(f"Session not found: {request.session_id}")
    start = _chosen_start(request, session)
    await _refuse_started(app.session_store, start)
    yielded = False
    try:
        request = app._with_application_run_defaults(request, session)
        request = request.model_copy(update={"session_id": session_id}, deep=True)
        stream = app._dispatch_inline_private(
            request, store_resolved_session_id=store_resolved_session_id, start=start
        )
        async with _close_delegated_event_stream(stream) as events:
            async for event in events:
                yielded = True
                yield event
    except Exception as error:
        if yielded:
            raise
        await _refuse_started(app.session_store, start, error)
        if (
            start is not None
            and isinstance(error, ForkRefused)
            and error.reason is ForkRefusalReason.RESUME_CONTINUES_PENDING_WORK
        ):
            raise RuntimeError(
                f"Dispatch {start.dispatch_id!r} can't go on with the turn that the session left "
                "open: nothing would show later that this id ran. Finish that turn first, or "
                "send the request without a dispatch_id."
            ) from error
        raise


async def _refuse_started(
    store: SessionStore, start: ChosenStart | None, cause: Exception | None = None
) -> None:
    if start is None:
        return
    started = await store.query_events(
        EventQuery(session_id=start.session_id, event_id=start.event_id, limit=1)
    )
    if started:
        status = await _status_since(store, start, started[0])
        raise DispatchAlreadyStarted(start.dispatch_id, status) from cause
    # Pruning mostly moves the id from the event to an operation, so this is read second.
    try:
        pruned = await store.load_session_operation(start.session_id, start.event_id)
    except KeyError:  # The session is gone, and its dispatches with it.
        return
    if pruned is not None:
        raise DispatchAlreadyStarted(start.dispatch_id, None) from cause


async def _status_since(
    store: SessionStore, start: ChosenStart, started: EventRecord
) -> DispatchStatus | None:
    """How the run of this start ended its session, or ``None`` when nothing proves it.

    A session's end doesn't name its run. That run holds the session until its end, so the
    next end is its own, unless pruning kept the start and took the end. Whether anything
    after the start was pruned is read last.
    """

    active = active_invocation_execution_profile_from_checkpoint(
        await store.load_checkpoint(start.session_id)
    )
    session = await store.load(start.session_id)
    running = (
        active is not None
        and session is not None
        and session.status in (SessionStatus.RUNNING, SessionStatus.INTERRUPTING)
        and active.interaction_id == started.event.interaction_id
        and active.run_epoch == session.run_epoch
    )
    ended = await store.query_events(
        EventQuery(
            session_id=start.session_id,
            event_types=(
                EventType.SESSION_COMPLETED,
                EventType.SESSION_FAILED,
                EventType.SESSION_INTERRUPTED,
            ),
            after_sequence=started.sequence,
            limit=1,
        )
    )
    if not await nothing_pruned_since(store, start.session_id, started.sequence):
        return DispatchStatus.RUNNING if running and not ended else None
    if not ended:
        return DispatchStatus.RUNNING
    return _dispatch_status_after_event(ended[0].event, fallback=DispatchStatus.RUNNING)


async def nothing_pruned_since(store: SessionStore, session_id: str, sequence: int) -> bool:
    """Whether every event of the session after ``sequence`` is still stored."""

    # A prune moves the start of the session's event chain past the last event that it
    # took, in the same write, and nothing moves it back.
    read_chain = getattr(store, "read_event_chain_head", None)
    if read_chain is None:
        return not hasattr(store, "prune_events")
    try:
        chain = await read_chain(session_id)
    except KeyError:  # The session is gone.
        return False
    return chain.starts_after_sequence is None or chain.starts_after_sequence <= sequence
