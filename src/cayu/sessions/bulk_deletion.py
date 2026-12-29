"""Delete every session a query matches, closing the unfinished ones first when asked.

``delete_sessions(app, SessionQuery(labels={"person": "ana"}), close_reason="Reset")``
composes the existing parts. Matches below another match are left to it. Each remaining
match that hasn't finished is closed once with ``close_reason``, as
``CayuApp.close_session`` closes one (which closes its open child sessions too); without a
reason, or when the close is refused, it is reported and nothing below it is touched.
Then it is deleted with ``CayuApp.delete_session(..., child_policy=RECURSIVE)``, the
dependent-first closure that takes its child sessions, events and records under its own
bounds and checks. Every refusal is one of those checks'.

Matches whose whole tree has finished by then are first deleted together, when the
session store can: the same closure, planned and checked once per tree, claimed and
deleted for many trees in a few statements a transaction. Whatever that set closure
doesn't take goes through ``delete_session`` one at a time, as above.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, PrivateAttr

from cayu.runtime.session_closure import SessionClosureChildPolicy
from cayu.sessions.invocation import SessionExecutionSource
from cayu.sessions.queries import (
    SessionOrder,
    SessionQuery,
    _session_matches,
    encode_session_cursor,
)
from cayu.sessions.records import SessionStatus

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.approvals.tools import ResolutionActor

#: The most sessions one call deletes; the rest are left, and ``has_more`` says so.
MAX_BULK_SESSION_DELETIONS = 1000
_FINISHED = frozenset({SessionStatus.COMPLETED, SessionStatus.FAILED})
_PAGE = 500
# The deepest ancestry walked to find a match below another match.
_MAX_ANCESTRY = 64


class SessionDeletionRefusal(BaseModel):
    """A matching session that was not deleted, and why."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str
    reason: str


class SessionBulkDeletion(BaseModel):
    """What ``delete_sessions`` did to the sessions its query matched."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Matching sessions that are gone, including ones a deleted match's closure took.
    deleted: tuple[str, ...] = ()
    #: Sessions closed with ``close_reason`` before they were deleted.
    closed: tuple[str, ...] = ()
    refused: tuple[SessionDeletionRefusal, ...] = ()
    #: More sessions match after the ones this call examined; call again with
    #: ``after=next_after`` for them. Refused sessions aren't examined again.
    has_more: bool = False
    #: The position after the last session this call examined, or ``None``.
    next_after: str | None = None
    _deleted_external_agent: bool = PrivateAttr(default=False)

    @property
    def done(self) -> bool:
        """Whether every matching session is gone."""
        return not self.refused and not self.has_more


async def _matching(
    app: CayuApp, query: SessionQuery, max_sessions: int, after: str | None
) -> tuple[list, bool]:
    # Read every match of this call before deleting any, so a deletion can't move one
    # across pages. The keyset position names values, not rows, so it stays valid
    # after the sessions before it are deleted.
    sessions: list = []
    page_query = query.model_copy(
        update={
            "limit": _PAGE,
            "offset": 0,
            "cursor": after,
            "include_total_count": False,
            "order_by": SessionOrder.CREATED_AT_ASC,
        }
    )
    while True:
        page = await app.session_store.list_sessions(page_query)
        for session in page.sessions:
            if len(sessions) == max_sessions:
                return sessions, True
            sessions.append(session)
        if page.next_cursor is None:
            return sessions, False
        page_query = page_query.model_copy(update={"cursor": page.next_cursor})


async def delete_sessions(
    app: CayuApp,
    query: SessionQuery,
    *,
    close_reason: str | None = None,
    closed_by: ResolutionActor | None = None,
    max_sessions: int = MAX_BULK_SESSION_DELETIONS,
    after: str | None = None,
) -> SessionBulkDeletion:
    """Delete each session ``query`` matches; see the module docstring.

    ``query``'s paging and order are ignored: matches are examined oldest first, up to
    ``max_sessions``, starting after ``after`` (a previous call's ``next_after``).
    ``closed_by`` is recorded on each session it closes.
    """

    if type(query) is not SessionQuery:
        raise TypeError("delete_sessions takes a SessionQuery.")
    if not 1 <= max_sessions <= MAX_BULK_SESSION_DELETIONS:
        raise ValueError(f"max_sessions must be 1 to {MAX_BULK_SESSION_DELETIONS}.")
    if close_reason is not None and not close_reason.strip():
        raise ValueError("close_reason must not be blank.")
    sessions, has_more = await _matching(app, query, max_sessions, after)
    matched = {session.id: session for session in sessions}
    deleted: list[str] = []
    closed: list[str] = []
    refused: list[SessionDeletionRefusal] = []
    # Each match's nearest matching ancestor, if any: its closure takes the match. An
    # ancestor that matches but was examined on an earlier page (and so is still here,
    # refused) decides the match too, so it is left as that ancestor left things.
    owner: dict[str, str] = {}
    covered: set[str] = set()
    for session in sessions:
        parent_id, depth = session.parent_session_id, 0
        while parent_id is not None and depth < _MAX_ANCESTRY:
            if parent_id in matched:
                owner[session.id] = parent_id
                break
            parent = await app.session_store.load(parent_id)
            if parent is None:
                break
            if await _ancestor_matches(app, parent, query):
                covered.add(session.id)
                break
            parent_id, depth = parent.parent_session_id, depth + 1
    roots = [
        session.id for session in sessions if session.id not in covered and session.id not in owner
    ]
    outcomes: dict[str, str | None] = {}
    ready: list[str] = []
    for root in roots:
        is_ready, outcome = await _prepare_root(app, root, close_reason, closed_by, closed)
        if is_ready:
            ready.append(root)
        else:
            outcomes[root] = outcome
    # The finished trees go as a set; the rest, and any the set leaves, one at a time.
    together = set(await app._delete_finished_session_set(ready)) if ready else set()
    for root in ready:
        outcomes[root] = None if root in together else await _delete_root(app, root)
    gone: set[str] = set()
    for session in sessions:
        if session.id in covered:
            refused.append(
                SessionDeletionRefusal(
                    session_id=session.id, reason="A matching session above it was not deleted."
                )
            )
            continue
        if session.id in owner:
            continue
        refusal = outcomes[session.id]
        if refusal is None:
            deleted.append(session.id)
            gone.add(session.id)
        else:
            refused.append(SessionDeletionRefusal(session_id=session.id, reason=refusal))
    for session in sessions:
        root = owner.get(session.id)
        while root is not None and root in owner:
            root = owner[root]
        if root is None:
            continue
        if root in gone and await app.session_store.load(session.id) is None:
            deleted.append(session.id)
        else:
            refused.append(
                SessionDeletionRefusal(
                    session_id=session.id, reason="A matching session above it was not deleted."
                )
            )
    bulk = SessionBulkDeletion(
        deleted=tuple(deleted),
        closed=tuple(closed),
        refused=tuple(refused),
        has_more=has_more,
        next_after=(
            encode_session_cursor(sessions[-1], SessionOrder.CREATED_AT_ASC)
            if has_more and sessions
            else None
        ),
    )
    bulk._deleted_external_agent = any(
        matched[session_id].runtime_name == "external_agent"
        for session_id in deleted
        if session_id in matched
    )
    return bulk


async def _ancestor_matches(app: CayuApp, session, query: SessionQuery) -> bool:
    """Whether ``session`` matches ``query``, as the store would list it."""

    try:
        return _session_matches(session, query)
    except ValueError:
        pass
    # Filters only the store resolves (inactivity, debug state): check the rest here,
    # then ask the store about the window that holds just this session's creation.
    store_only = {"debug_state": None, "inactive_for_seconds": None}
    if not _session_matches(session, query.model_copy(update=store_only)):
        return False
    since = session.created_at
    before = since + timedelta(milliseconds=1)
    if query.created_before is not None:
        before = min(before, query.created_before)
    if since >= before:
        return False
    page_query = query.model_copy(
        update={
            "created_since": since,
            "created_before": before,
            "limit": _PAGE,
            "offset": 0,
            "cursor": None,
            "include_total_count": False,
        }
    )
    for _page in range(_MAX_ANCESTRY):
        page = await app.session_store.list_sessions(page_query)
        if any(listed.id == session.id for listed in page.sessions):
            return True
        if page.next_cursor is None:
            return False
        page_query = page_query.model_copy(update={"cursor": page.next_cursor})
    # Past the bound: keep the session below rather than delete it out from under it.
    return True


async def _prepare_root(
    app: CayuApp,
    session_id: str,
    close_reason: str | None,
    closed_by: ResolutionActor | None,
    closed: list[str],
) -> tuple[bool, str | None]:
    """Close one match and everything below it: whether to delete it, else its outcome.

    An outcome of ``None`` means it is already gone; a string is the refusal.
    """

    current = await app.session_store.load(session_id)
    if current is None:
        return False, None
    # The recursive closure erases descendants whatever their state, so an unfinished
    # one needs the same close a matching session does. They are found as the closure
    # finds them. When it can't list them all (past its bounds, or because another
    # deletion changed the tree mid-walk), nothing proves none is unfinished.
    descendants = await app.session_descendant_ids(session_id)
    if descendants is None:
        if await app.session_store.load(session_id) is None:
            return False, None
        return False, "The sessions below it could not all be listed; delete it again."
    unfinished = await _unfinished(app, descendants)
    open_itself = bool(await _unfinished(app, [session_id]))
    if close_reason is None and (open_itself or unfinished):
        which = (
            f"The session is {current.status.value}"
            if open_itself
            else f"A session below it is {unfinished[0][1].value}"
        )
        return False, f"{which}; give a close reason."
    forks = [item for item, _status, is_fork in unfinished if is_fork]
    if open_itself:
        # A close leaves forks alone, but the deletion takes them too: one that couldn't
        # be closed refuses it before anything is closed.
        try:
            await app._session_abandonment.require_closable_apart(forks)
        except (KeyError, RuntimeError, ValueError) as exc:
            return False, str(app.redact_json(f"A fork below it can't be closed: {exc}"))
        # Its close also closes its open child sessions, forks excepted.
        refusal = await _close(app, session_id, close_reason, closed_by, closed)
        if refusal is not None:
            return False, refusal
    # Any still open below it: the forks, deepest first, since no close takes them along,
    # then the rest from the top, since a session closes the child it waits on.
    for descendant_id in (*reversed(forks), *descendants):
        if not await _unfinished(app, [descendant_id]):
            continue
        refusal = await _close(app, descendant_id, close_reason, closed_by, closed)
        if refusal is not None:
            return False, refusal
    return True, None


async def _delete_root(app: CayuApp, session_id: str) -> str | None:
    """Delete one match with everything below it; the refusal, or ``None``."""

    try:
        await app.delete_session(
            session_id, finished_only=False, child_policy=SessionClosureChildPolicy.RECURSIVE
        )
    except (ValueError, NotImplementedError) as exc:
        return str(app.redact_json(str(exc)))
    return None


async def _unfinished(app: CayuApp, session_ids) -> list[tuple[str, SessionStatus, bool]]:
    """The ones that haven't ended, with their status and whether each is a fork.

    One whose work went on in another session has ended, though it keeps its status.
    """

    found = []
    for session_id in session_ids:
        session = await app.session_store.load(session_id)
        if session is None or session.status in _FINISHED:
            continue
        if not await app._session_abandonment.superseded(session):
            is_fork = session.invocation.source is SessionExecutionSource.FORK
            found.append((session_id, session.status, is_fork))
    return found


async def _close(
    app: CayuApp,
    session_id: str,
    close_reason: str | None,
    closed_by: ResolutionActor | None,
    closed: list[str],
) -> str | None:
    assert close_reason is not None
    try:
        await app.close_session(session_id, reason=close_reason, closed_by=closed_by)
    except KeyError:
        return None
    except (RuntimeError, ValueError) as exc:
        return str(app.redact_json(str(exc)))
    closed.append(session_id)
    return None


__all__ = [
    "MAX_BULK_SESSION_DELETIONS",
    "SessionBulkDeletion",
    "SessionDeletionRefusal",
    "delete_sessions",
]
