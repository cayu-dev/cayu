"""Where a tool's inner tools may have started when its call was cut off.

``ctx.tools.run`` stores one event before a tool with an effect starts in a place, and a
second one if that tool was then refused. The outer call's end names its places itself, so
these events matter for a call without an end: a person, or recovery, reads from them where
something may have changed. A process that dies between the first event and the tool's own
code leaves a start that didn't happen; nothing stored can tell the two apart.

The types' values are ``custom.cayu.`` ones because an earlier release can't load a session that
holds an event type it doesn't know outside ``custom.``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from cayu.events import Event, EventType
from cayu.sessions.event_queries import EventQuery

if TYPE_CHECKING:
    from cayu.sessions.store import SessionStore
    from cayu.tools.base import ToolEffect

_PAGE = 100


def place_event(
    event_type: EventType,
    *,
    session_id: str,
    agent_name: str,
    environment_name: str | None,
    tool_name: str,
    place: dict[str, Any],
    key: str,
    effect: ToolEffect,
) -> Event:
    return Event(
        type=event_type,
        session_id=session_id,
        agent_name=agent_name,
        environment_name=environment_name,
        tool_name=tool_name,
        payload={"schema_version": 1, "place": place, "key": key, "effect": effect.value},
    )


async def load_started_places(
    store: SessionStore, session_id: str, call: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Each place and inner tool that may have started in this call, with the number of starts.

    ``call`` holds the ids that name the outer call: its model step, model attempt, tool
    round and tool call.
    """

    # A run's key is unique within its call.
    started: dict[str, tuple[Any, ...]] = {}
    after = None
    while True:
        rows = await store.query_events(
            EventQuery(
                session_id=session_id,
                model_step_id=call["model_step_id"],
                event_types=(EventType.TOOL_PLACE_STARTED, EventType.TOOL_PLACE_NOT_STARTED),
                after_sequence=after,
                limit=_PAGE,
            )
        )
        for row in rows:
            payload = row.event.payload
            if any(payload.get(name) != value for name, value in call.items()):
                continue
            key, place = payload.get("key"), payload.get("place")
            if not isinstance(key, str) or not isinstance(place, dict):
                continue
            if row.event.type == EventType.TOOL_PLACE_NOT_STARTED:
                started.pop(key, None)
            else:
                started[key] = (place.get("name"), place.get("workspace_id"), place.get("tool"))
        if len(rows) < _PAGE:
            break
        after = rows[-1].sequence
    return [
        {"place": place, "workspace_id": workspace_id, "tool": tool, "runs": runs}
        for (place, workspace_id, tool), runs in Counter(started.values()).items()
    ]
