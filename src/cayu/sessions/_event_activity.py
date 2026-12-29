"""One line per event of a session, without its payload.

A line has ids, states and exit codes. It never has an argument, a result, a path, an error's
text or a provider's metadata, so it can go where a session's content can't.

A value is taken from a payload only where Cayu's schema of that event type has it: never from
an application's own event, or from what a tool returned. ``outcome`` and ``failure_owner`` are words of Cayu's.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from cayu._event_outcomes import EventOutcome, event_outcome
from cayu._event_schema import event_payload_policy
from cayu._validation import DURABLE_EVENT_LIMITS
from cayu.events import Event, EventType
from cayu.sessions._rollup import tool_failure_owner
from cayu.sessions.event_queries import EventOrder, EventQuery, EventQueryResultTooLarge
from cayu.sessions.records import EventRecord
from cayu.sessions.store import SessionStore
from cayu.tools._failure_owners import ToolFailureOwner
from cayu.tools.outcomes import tool_call_held

#: The most a store lets one byte-bounded read ask for.
_PAGE_BYTES = 8 * 1024 * 1024


class EventActivity(BaseModel):
    """What one stored event says happened, without its payload.

    ``outcome`` is ``recorded`` for a fact beside the session's steps and for an
    application's own event, and ``unknown`` when nobody can say how a step went.
    ``exit_code`` is that of the command which a runner or a workflow's command step ran. A tool
    call can complete although its command failed: the runner's line has the call's
    ``tool_call_id`` and the code. ``failure_owner`` says who has to act on a failed or blocked
    tool call, as ``tool_failure_owner`` does. A line is what was recorded, not a check of
    what runs now.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str
    sequence: int
    event_id: str
    event_type: str
    timestamp: datetime
    outcome: EventOutcome
    interaction_id: str | None = None
    agent_name: str | None = None
    environment_name: str | None = None
    workflow_name: str | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None
    exit_code: int | None = None
    failure_owner: ToolFailureOwner | None = None


def event_activity(record: EventRecord) -> EventActivity:
    """The line for one stored event."""

    event = record.event
    # Any event can carry a member of this name; only these types say it is a call's id.
    owned = event_payload_policy(event.type).authority_keys
    call_id = event.payload.get("tool_call_id") if "tool_call_id" in owned else None
    return EventActivity(
        session_id=event.session_id,
        sequence=record.sequence,
        event_id=event.id,
        event_type=str(event.type),
        timestamp=event.timestamp,
        outcome=event_outcome(event),
        interaction_id=event.interaction_id,
        agent_name=event.agent_name,
        environment_name=event.environment_name,
        workflow_name=event.workflow_name,
        tool_name=event.tool_name,
        tool_call_id=call_id if type(call_id) is str and call_id else None,
        exit_code=_exit_code(event),
        failure_owner=tool_failure_owner(event)
        if event.type in (EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED)
        and not tool_call_held(event.payload)
        else None,
    )


async def session_activity(
    session_store: SessionStore,
    session_id: str,
    *,
    after_sequence: int | None = None,
    before_sequence: int | None = None,
    newest_first: bool = False,
    include_deltas: bool = False,
    limit: int = 100,
) -> tuple[EventActivity, ...]:
    """Up to ``limit`` lines of one session, read in pages bounded by their bytes.

    Continue after the last line's ``sequence``: with ``after_sequence``, or with
    ``before_sequence`` when ``newest_first``. Fewer lines than ``limit`` means that nothing
    more was stored at the time of the read. The text and thinking deltas of a model's answer
    are left out unless ``include_deltas``. Raises ``KeyError`` for a session that doesn't exist.
    """

    query = EventQuery(
        session_id=session_id,
        after_sequence=after_sequence,
        before_sequence=before_sequence,
        exclude_event_types=()
        if include_deltas
        else (EventType.MODEL_TEXT_DELTA, EventType.MODEL_THINKING_DELTA),
        order_by=EventOrder.SEQUENCE_DESC if newest_first else EventOrder.SEQUENCE_ASC,
        limit=limit,
    )
    if await session_store.load_state(session_id) is None:
        raise KeyError(f"Session not found: {session_id}")
    lines: list[EventActivity] = []
    asked = limit
    while len(lines) < limit:
        page = query.model_copy(update={"limit": min(asked, limit - len(lines))})
        try:
            records = await session_store.query_events_bounded(page, max_bytes=_PAGE_BYTES)
        except NotImplementedError:
            # As many as fit whatever their size, for a store that can't bound a read.
            asked = min(page.limit, _PAGE_BYTES // DURABLE_EVENT_LIMITS.max_bytes or 1)
            page = page.model_copy(update={"limit": asked})
            records = await session_store.query_events(page)
        except EventQueryResultTooLarge:
            if page.limit > 1:
                asked = page.limit // 2
                continue
            # One event is read whatever its size, or the lines after it could never be.
            records = await session_store.query_events(page)
        lines.extend(event_activity(record) for record in records)
        if len(records) < page.limit:
            break
        edge = "before_sequence" if newest_first else "after_sequence"
        query = query.model_copy(update={edge: records[-1].sequence})
    return tuple(lines)


def _exit_code(event: Event) -> int | None:
    command_step = (
        event.type == EventType.WORKFLOW_STEP_COMPLETED and event.payload.get("kind") == "command"
    )
    if event.type != EventType.RUNNER_EXEC_COMPLETED and not command_step:
        return None
    code = event.payload.get("exit_code")
    return code if type(code) is int else None
