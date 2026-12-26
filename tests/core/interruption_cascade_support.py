"""Read what a stop leaves once its background cascade is done with it."""

from __future__ import annotations

import asyncio
from typing import Any

_WAIT_SECONDS = 20


async def checkpoint_after_the_cascade(sessions: Any, session_id: str) -> dict[str, Any]:
    """Load the checkpoint after the cascade of a stop, if one ran, cleared its marker.

    A stop returns when ``session.interrupted`` is stored. Its cascade to the
    session's children goes on in the background and removes its marker at its own
    pace, so a read right after the stop finds the marker or not. A marker that
    nothing removes comes back, for the caller to refuse.
    """

    deadline = asyncio.get_running_loop().time() + _WAIT_SECONDS
    while True:
        checkpoint = await sessions.load_checkpoint(session_id) or {}
        waited = asyncio.get_running_loop().time() >= deadline
        if "pending_interruption_cascade" not in checkpoint or waited:
            return checkpoint
        await asyncio.sleep(0.01)
