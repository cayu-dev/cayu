"""Say that a session is closed for good when an entrance refuses to continue it.

An entrance keeps its own order: it first repeats what an earlier request already got, then
checks the application, the request and the session. The question comes after a refusal, so
a repeated answer survives the closing and no kind of refusal has to be known here.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from functools import wraps
from typing import TYPE_CHECKING, Any

from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.events import Event, EventType
from cayu.runtime._delegated_event_stream import _close_delegated_event_stream
from cayu.runtime._session_abandonment import stranded_approval_denial
from cayu.sessions._abandonment_checkpoint import require_not_closed
from cayu.sessions.records import SessionClosedConflict
from cayu.tasks.dispatch import _QueuedDispatchEnvelope
from cayu.tasks.records import TaskClaimLost

if TYPE_CHECKING:
    from cayu.applications import CayuApp

# What an entrance refuses with. A store's own errors, a lost connection and a cancellation
# are none of these.
_REFUSALS = (ValueError, TypeError, RuntimeError, LookupError, ExecutionDeadlineExceeded)
# A lost claim is about the worker's task, not about the session.
_KEPT = (SessionClosedConflict, TaskClaimLost)
# From the first of these on, the session was admitted and runs.
_STARTED = frozenset(
    {
        EventType.SESSION_STARTED,
        EventType.SESSION_RESUMED,
        EventType.INTERACTION_STARTED,
        EventType.INTERACTION_RESUMED,
    }
)


def says_closed(
    entrance: Callable[..., AsyncGenerator[Event, None]],
) -> Callable[..., AsyncGenerator[Event, None]]:
    """Let ``entrance`` raise ``SessionClosedConflict`` for what it refuses on a closed session.

    The original refusal is its cause. Reads one checkpoint, and only after a refusal. A
    caller without access keeps the ``PermissionError``: that a session is closed is for those
    who may see it. A queued dispatch has no such caller, so there it counts as a refusal.
    """

    @wraps(entrance)
    async def stream(app: CayuApp, request: Any, **options: Any) -> AsyncGenerator[Event, None]:
        queued = request if type(request) is _QueuedDispatchEnvelope else None
        session_id = request.session_id if queued is None else queued.request.session_id
        approval_id = getattr(request, "approval_id", None)
        refusals = _REFUSALS if queued is None else (*_REFUSALS, PermissionError)
        events = entrance(app, request, **options)
        del request, options
        started = False
        try:
            async with _close_delegated_event_stream(events, capture_run_fences=False) as owned:
                async for event in owned:
                    started = started or event.type in _STARTED
                    yield event
        except refusals as refusal:
            if started or isinstance(refusal, _KEPT):
                raise
            closed = await _closed_for_good(app, session_id, queued, approval_id)
            if closed is None:
                raise
            raise closed from refusal

    return stream


async def _closed_for_good(
    app: CayuApp,
    session_id: str,
    queued: _QueuedDispatchEnvelope | None,
    approval_id: str | None,
) -> SessionClosedConflict | None:
    try:
        private_id, _ = await app._resolve_public_session_authority(session_id)
        checkpoint = await app.session_store.load_checkpoint(private_id)
        if approval_id and stranded_approval_denial(checkpoint, approval_id) is not None:
            # Denying this approval is what closed the session, maybe just now: how that
            # went, or that it was denied already, says more.
            return None
        try:
            require_not_closed(checkpoint)
        except SessionClosedConflict as closed:
            if queued is not None:
                # Raises if the dispatch isn't valid for the session that is there now.
                await app._queued_dispatch_settlement_state(queued)
            return closed
    except Exception:  # The refusal is the error to report.
        pass
    return None
