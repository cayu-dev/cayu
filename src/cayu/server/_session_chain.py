"""HTTP route that verifies one session's event chain."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import StringConstraints

from cayu._validation import MAX_DURABLE_JSON_INTEGER
from cayu.server.contracts import (
    EventChainHeadsResponse,
    SessionEventChainHeadResponse,
    SessionEventChainResponse,
)
from cayu.storage._event_chain import event_chain_document
from cayu.storage._event_chain_heads import MAX_EVENT_CHAIN_HEADS_PAGE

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

    def _chain_store(name: str) -> Any:
        method = getattr(store, name, None)
        if method is None:
            raise HTTPException(status_code=501, detail="This session store keeps no event chain.")
        return method

    @router.get(
        "/sessions/{session_id}/chain/head",
        response_model=SessionEventChainHeadResponse,
        dependencies=protected,
        description="The session's chain start and its latest chained event and hash.",
    )
    async def get_session_chain_head(session_id: NonBlankString):
        read = _chain_store("read_event_chain_head")
        session_id = await resolve_session(session_id)
        try:
            head = await read(session_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Session not found") from None
        document = asdict(head)
        document["session_id"] = project_session(head.session_id)
        if head.fork_parent_session_id is not None:
            document["fork_parent_session_id"] = project_session(head.fork_parent_session_id)
        return document

    @router.get(
        "/event-chains",
        response_model=EventChainHeadsResponse,
        dependencies=protected,
        description=(
            "Sessions whose latest event-chain hash changed after `after`, oldest change "
            "first, each once with its latest hash. Pass `next_cursor` as `after` to "
            "continue; it is returned also when the page is empty. `limit` is at most "
            "the number of heads that fit in the largest answer the Cayu client reads."
        ),
    )
    async def list_event_chain_heads(
        after: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
        limit: int = Query(default=MAX_EVENT_CHAIN_HEADS_PAGE, ge=1, le=MAX_EVENT_CHAIN_HEADS_PAGE),
    ):
        listing = _chain_store("list_event_chain_heads")
        try:
            page = await listing(after=after, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        return {
            "heads": [
                {**asdict(head), "session_id": project_session(head.session_id)}
                for head in page.heads
            ],
            "next_cursor": page.next_cursor,
            "has_more": page.has_more,
        }
