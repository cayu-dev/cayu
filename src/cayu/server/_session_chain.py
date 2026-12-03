"""HTTP route that verifies one session's event chain."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import StringConstraints

from cayu._validation import MAX_DURABLE_JSON_INTEGER
from cayu.server.contracts import SessionEventChainResponse
from cayu.storage._event_chain import event_chain_document

NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def register_session_chain(
    router: APIRouter,
    *,
    protected: list[Any],
    store: Any,
    resolve_session: Callable[[str], Awaitable[str]],
    project_session: Callable[[str], str],
) -> None:
    @router.get(
        "/sessions/{session_id}/chain",
        response_model=SessionEventChainResponse,
        dependencies=protected,
        description=(
            "Walk the session's event chain and report that it holds, or the first "
            "sequence where it breaks and why. With `through_sequence` the walk stops "
            "there and `chain_hash` is the hash recomputed at that event, to compare "
            "with one recorded outside the store."
        ),
    )
    async def get_session_chain(
        session_id: NonBlankString,
        through_sequence: int | None = Query(default=None, ge=1, le=MAX_DURABLE_JSON_INTEGER),
    ):
        verify = getattr(store, "verify_event_chain", None)
        if verify is None:
            raise HTTPException(status_code=501, detail="This session store keeps no event chain.")
        session_id = await resolve_session(session_id)
        try:
            result = await verify(session_id, through_sequence=through_sequence)
        except KeyError:
            raise HTTPException(status_code=404, detail="Session not found") from None
        return event_chain_document(result, project=project_session)
