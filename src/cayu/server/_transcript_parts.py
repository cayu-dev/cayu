"""Transcript pages with long parts cut short, and one whole message by index.

A tool result can be megabytes and the first user message hundreds of
kilobytes, so a transcript page that carries them whole is slow to send and to
render. With ``max_part_bytes`` a page cuts each longer text or tool-result part
to that many UTF-8 bytes after redaction, leaves out a tool result's longer
structured data and artifacts, and marks the part with ``truncated`` and its
``full_bytes``. ``GET /sessions/{session_id}/transcript/{message_index}``
returns that message whole.

The runtime also sets ``is_error`` on the result of a call it never carried out. Such a
part gets an ``outcome`` here, read from the call's terminal event.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, HTTPException, Path
from pydantic import StringConstraints

from cayu._validation import MAX_DURABLE_JSON_INTEGER
from cayu.events import Event, EventType
from cayu.execution_units import ToolRoundIdentity
from cayu.messages import ToolResultPart
from cayu.runtime._never_ran_terminals import terminal_never_ran
from cayu.server.contracts import ApiTranscriptMessage
from cayu.sessions.store import SessionStore
from cayu.tools.base import _COMMAND_POLICY_DENIAL_SOURCE, _TOOL_POLICY_DENIAL_SOURCE
from cayu.tools.outcomes import HELD_TOOL_CALL_KEY, HELD_TOOL_CALL_STATUS_KEY, tool_call_held

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.transcript_queries import TranscriptPage, TranscriptSnapshot

NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

#: The member each part type keeps its long text in.
_LONG_TEXT_FIELDS = {"text": "text", "tool_result": "content"}
#: Tool-result members dropped, as their empty value, when longer than the cut.
_LONG_DATA_FIELDS = {"structured": None, "artifacts": []}
#: The smallest cut a page may ask for, so a truncated part still shows its start.
MIN_PART_BYTES = 256
TRANSCRIPT_DESCRIPTION = (
    "Return one page of a session's transcript. A tool result of a call that wasn't carried "
    "out has `is_error` and an `outcome`: `held` (a person decides it beside the conversation, "
    "in the session `held_session_id`), `denied` (by a policy or a person) or `not_run` (nobody "
    "answered its approval in time, its arguments were invalid, or a limit, a loop policy, a "
    "hook or the tool's exposure ended it). Any other error has none: the call failed, or "
    "whether it ran isn't known."
)

#: What a held call came to before the model was told, where nobody denied it. ``None``: it was
#: approved and failed, or whether it ran isn't known.
_HELD_CALL_ENDED: dict[object, str | None] = {
    "expired": "not_run",
    "closed": "not_run",
    "failed": None,
    "unknown": None,
    "deleted": None,
}
#: Who denies a call, as ``denied_by`` says. The other sources are limits.
_DENIERS = frozenset({_TOOL_POLICY_DENIAL_SOURCE, _COMMAND_POLICY_DENIAL_SOURCE})


def _json_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def truncate_message_parts(message: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    """Bound each text and tool-result part of a projected message by ``max_bytes``.

    A longer text, or tool-result ``content``, is cut on a character boundary.
    A tool result's ``structured`` data or ``artifacts`` longer than
    ``max_bytes`` as JSON are left out, as ``null`` and ``[]``. A part changed
    either way carries ``truncated: true`` and ``full_bytes``, the size of the
    whole projected part as JSON. Other parts are unchanged.
    """

    content = []
    for part in message["content"]:
        part_type = part.get("type") if isinstance(part, dict) else ""
        field = _LONG_TEXT_FIELDS.get(part_type)
        if field is None:
            content.append(part)
            continue
        cut = dict(part)
        value = part.get(field)
        if isinstance(value, str) and len(value) > max_bytes // 4:
            encoded = value.encode()
            if len(encoded) > max_bytes:
                cut[field] = encoded[:max_bytes].decode(errors="ignore")
        if part_type == "tool_result":
            for name, empty in _LONG_DATA_FIELDS.items():
                if part.get(name) and _json_bytes(part[name]) > max_bytes:
                    cut[name] = empty
        if cut != part:
            cut["truncated"] = True
            cut["full_bytes"] = _json_bytes(part)
        content.append(cut)
    return {**message, "content": content}


def _outcome(terminal: Event, project_session: Callable[[str], str]) -> dict[str, str]:
    """What became of a call that ended with this error, or nothing when it failed.

    The runtime publishes a blocked or denied call only when its tool wasn't carried out. A
    failed one it does also for calls it rejects before dispatch, which it marks.
    """

    payload = terminal.payload
    if terminal.type == EventType.TOOL_CALL_APPROVAL_DENIED:
        return {"outcome": "not_run" if payload.get("expired") is True else "denied"}
    if terminal.type != EventType.TOOL_CALL_BLOCKED:
        answered = payload.get("short_circuited_by") is not None
        return {"outcome": "not_run"} if answered or terminal_never_ran(terminal) else {}
    found = payload.get("metadata")
    metadata = found if type(found) is dict else {}
    if tool_call_held(payload):
        waits_in = metadata.get(HELD_TOOL_CALL_KEY)
        where = {"held_session_id": project_session(waits_in)} if type(waits_in) is str else {}
        return {"outcome": "held", **where}
    status = metadata.get(HELD_TOOL_CALL_STATUS_KEY)
    if type(status) is str and status in _HELD_CALL_ENDED:
        ended = _HELD_CALL_ENDED[status]
        return {"outcome": ended} if ended else {}
    denied = payload.get("denied_by") in _DENIERS and metadata.get("reason") != "invalid_arguments"
    return {"outcome": "denied" if denied else "not_run"}


async def add_outcomes(
    store: SessionStore,
    session_id: str,
    page: TranscriptPage | TranscriptSnapshot,
    projected: list[dict[str, Any]],
    app: CayuApp,
) -> None:
    """Give the projected messages the outcome of each call that wasn't carried out.

    Only the events prove it: a tool can write anything into its result. They are read for the
    errors on the page alone, by the calls of each tool round.
    """

    rounds: dict[tuple[str, str, str], dict[str, tuple[int, int]]] = {}
    for at, record in enumerate(page.records):
        for index, part in enumerate(record.message.content):
            if (
                isinstance(part, ToolResultPart)
                and part.is_error
                and part.model_step_id is not None
                and part.model_attempt_id is not None
                and part.tool_round_id is not None
            ):
                identity = (part.model_step_id, part.model_attempt_id, part.tool_round_id)
                rounds.setdefault(identity, {})[part.tool_call_id] = (at, index)
    for (step, attempt, tool_round_id), places in rounds.items():
        try:
            events = await store.load_tool_round_lifecycle_events_for_round(
                session_id,
                tuple(places),
                tool_round_identity=ToolRoundIdentity(
                    model_step_id=step, model_attempt_id=attempt, tool_round_id=tool_round_id
                ),
            )
        except (KeyError, ValueError):
            # The session was deleted meanwhile, or the round's record can't be read whole.
            continue
        # The newest terminal of a call is the one its result came from.
        terminals = {
            event.payload.get("tool_call_id"): event
            for event in events
            if event.type != EventType.TOOL_CALL_STARTED
            and event.payload.get("tool_round_id") == tool_round_id
        }
        for call_id, (at, index) in places.items():
            if (terminal := terminals.get(call_id)) is None:
                continue
            content = list(projected[at]["content"])
            content[index] = {
                **content[index],
                **_outcome(terminal, app.project_session_id_for_exposure),
            }
            projected[at] = {**projected[at], "content": content}


def register_transcript_message(
    router: APIRouter,
    *,
    protected: list[Any],
    store: SessionStore,
    resolve_session: Callable[[str], Awaitable[str]],
    serialize_message: Callable[..., dict[str, Any]],
    app: CayuApp,
) -> None:
    @router.get(
        "/sessions/{session_id}/transcript/{message_index}",
        response_model=ApiTranscriptMessage,
        dependencies=protected,
        description=(
            "Return one transcript message whole, by its index, including any part a "
            "transcript page cut short with `max_part_bytes`."
        ),
    )
    async def get_session_transcript_message(
        session_id: NonBlankString,
        message_index: Annotated[int, Path(ge=0, le=MAX_DURABLE_JSON_INTEGER)],
    ):
        session_id = await resolve_session(session_id)
        if await store.load_state(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        # The index is absolute: retention removes messages without renumbering them.
        window = await store.load_transcript_window(session_id, start_index=message_index, limit=1)
        record = next((item for item in window.records if item.index == message_index), None)
        if record is None:
            raise HTTPException(status_code=404, detail="Transcript message not found")
        message = serialize_message(session_id, record.index, record.message, record.interaction_id)
        page = [message]
        await add_outcomes(store, session_id, window, page, app)
        return page[0]
