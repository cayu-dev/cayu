"""Whether a session that has ended may be rolled over, and what it left unknown.

A successor carries the work on, so nothing of the source may still act or wait: whoever
answered it later would continue the old session beside the new one. ``run_once`` asks more
before it starts another attempt (``_own_ending``): a person or the application asked for a
rollover, so any ending will do, and any input the session received.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cayu.runtime._own_ending import environments_are_gone, model_request_ended
from cayu.runtime._session_abandonment import abandoned_session_from_checkpoint, held_work
from cayu.sessions._abandonment_checkpoint import (
    ABANDONED_SESSION_CHECKPOINT_KEY,
    next_session_of,
    require_not_closed,
)
from cayu.sessions._environment_evidence import environment_evidence
from cayu.sessions._page_reads import MAX_PAGE_READ_SESSIONS
from cayu.sessions._successor_seed import SuccessorSeed, source_moved
from cayu.sessions.invocation import SessionExecutionSource
from cayu.sessions.messaging import SessionMessageQuery, SessionMessageQueueStatus
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.rollover import UnknownToolCall

if TYPE_CHECKING:
    from cayu.applications import CayuApp

_WAITS_FOR = {
    "pending_tool_approval": "waits for an approval",
    "pending_user_input": "waits for a person's answer",
    "foreground_child_wait": "waits for a child session",
    "pending_wake": "is asleep",
    "pending_tool_round": "holds a tool round that isn't finished",
}
_WAY_OUT = "Answer, resume or recover it first, or close it for good (CayuApp.close_session)."


def unknown_calls_of(session_id: str, checkpoint: dict[str, Any] | None) -> list[UnknownToolCall]:
    """The calls of unknown outcome that the session was closed or abandoned with."""

    record = abandoned_session_from_checkpoint(checkpoint)
    return [
        UnknownToolCall(
            session_id=session_id, tool_name=call["tool_name"], tool_call_id=call["tool_call_id"]
        )
        for call in ([] if record is None else record["unknown_tool_calls"])
    ]


def require_work_not_elsewhere(checkpoint: dict[str, Any] | None) -> None:
    if next_session_of((checkpoint or {}).get(ABANDONED_SESSION_CHECKPOINT_KEY)) is not None:
        require_not_closed(checkpoint)


def require_rollover_checkpoint(
    source: Session, checkpoint: dict[str, Any] | None, seed: SuccessorSeed
) -> None:
    """Ask again in the fork's own write, which locks the source.

    ``run_once`` closes an attempt in favour of the next one under the same lock, so of a
    successor and a further attempt only the one that is first follows the session.
    """

    require_work_not_elsewhere(checkpoint)
    if (
        _held_reason(source, checkpoint) is not None
        or tuple(unknown_calls_of(source.id, checkpoint)) != seed.source_unknown_calls
    ):
        raise source_moved()


async def source_refusal(
    app: CayuApp, source: Session, checkpoint: dict[str, Any] | None
) -> ValueError | None:
    """The error for a source that something may still continue.

    The fork's own write checks that it didn't move since (``SourceEnding``).
    """

    reason, way_out = _held_reason(source, checkpoint), _WAY_OUT
    if source.status is SessionStatus.COMPLETED:
        return None  # It left nothing open.
    if reason is None:
        if await app._session_abandonment.foreground_parent_waits(source):
            reason = "is what the session above it waits for"
        elif await _has_an_unread_message(app, source):
            reason = "has a queued message that no run has read"
            way_out = "Resume it, or withdraw the message first."
        elif abandoned_session_from_checkpoint(checkpoint) is not None:
            return None  # Closed for good: no late answer is collected into it any more.
        elif not await model_request_ended(app.session_store, source):
            reason = "still has a model request open"
        elif source.status is SessionStatus.INTERRUPTED and await _keeps_a_sandbox(
            app, source, checkpoint
        ):
            public_id = app.project_session_id_for_exposure(source.id)
            reason = f"({public_id!r}) still keeps a sandbox, or nothing records its removal"
            way_out = (
                "Close it first (CayuApp.close_session, or `cayu session close`), then roll "
                "it over."
            )
    if reason is None:
        return None
    return ValueError(
        f"This {source.status.value} session can't be rolled over: it {reason}. {way_out}"
    )


async def read_below(
    app: CayuApp, source: Session
) -> tuple[ValueError | None, tuple[UnknownToolCall, ...]]:
    """The error for a session below that hasn't ended, and what the others left unknown.

    A fork does work of its own, so neither it nor what is below it counts. One that has
    ended can still be resumed by hand, as below any session that is closed for good.
    """

    if source.status is SessionStatus.COMPLETED:
        return None, ()
    cannot = f"This {source.status.value} session can't be rolled over:"
    ids = await app.session_descendant_ids(source.id)
    if ids is None:
        return ValueError(f"{cannot} the sessions below it could not all be listed."), ()
    refusal: ValueError | None = None
    unknown: list[UnknownToolCall] = []
    own = {source.id}
    for start in range(0, len(ids), MAX_PAGE_READ_SESSIONS):
        page = ids[start : start + MAX_PAGE_READ_SESSIONS]
        sessions = await app.session_store.load_sessions(page)
        for child in (sessions[each] for each in page if each in sessions):
            if (
                child.parent_session_id not in own
                or child.invocation.source is SessionExecutionSource.FORK
            ):
                continue
            own.add(child.id)
            if child.status is SessionStatus.COMPLETED:
                continue
            checkpoint = await app.session_store.load_checkpoint(child.id)
            unknown.extend(unknown_calls_of(child.id, checkpoint))
            # One that another attempt or a successor followed keeps its status.
            followed = child.status is SessionStatus.INTERRUPTED and next_session_of(
                abandoned_session_from_checkpoint(checkpoint)
            )
            if child.status is not SessionStatus.FAILED and not followed:
                public_id = app.project_session_id_for_exposure(child.id)
                refusal = refusal or ValueError(
                    f"{cannot} a session below it, {public_id!r}, is {child.status.value}. "
                    "Let it end, or close it (CayuApp.close_session)."
                )
    return refusal, tuple(unknown)


async def _has_an_unread_message(app: CayuApp, source: Session) -> bool:
    query = SessionMessageQuery(session_id=source.id)
    while True:
        page = await app.session_store.inspect_session_messages(query)
        if any(item.status is SessionMessageQueueStatus.QUEUED for item in page.records):
            return True
        if page.next_cursor is None:
            return False
        query = query.model_copy(update={"cursor": page.next_cursor})


async def _keeps_a_sandbox(
    app: CayuApp, source: Session, checkpoint: dict[str, Any] | None
) -> bool:
    [evidence] = await environment_evidence(app.session_store, session_ids=[source.id])
    return not environments_are_gone(checkpoint or {}, evidence)


def _held_reason(session: Session, checkpoint: dict[str, Any] | None) -> str | None:
    if session.status is SessionStatus.COMPLETED:
        return None
    held = held_work(checkpoint) - {ABANDONED_SESSION_CHECKPOINT_KEY}
    if not held:
        return None
    for key, reason in _WAITS_FOR.items():
        if key in held:
            return reason
    return f"has unfinished work on record ({', '.join(sorted(held))})"
