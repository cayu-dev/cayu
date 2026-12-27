"""One read-only seam that `cayu session` commands read sessions through.

A `SessionReader` answers the handful of reads the inspection commands need. `StoreSessionReader`
reads a local SQLite or PostgreSQL store through the `SessionStore` contract;
`AgentSessionReader` (`cayu.cli._agent_session_reader`) reads a deployed Agent's
`/api/sessions/...` endpoints. The commands build their tables from what a reader returns, so a
local store and a Cloud Agent show the same rows.

Records cross the seam as Cayu's own types where the HTTP API returns them losslessly (event
records) and as plain JSON shapes otherwise (session rows, transcript messages, the `show`
overview), because the API withholds private parts of messages a store would return.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol

from cayu.budgets.pricing import PriceBook
from cayu.budgets.usage import AggregateUsageMetrics
from cayu.messages import _inspect_message_part
from cayu.runtime._checkpoint_store import runtime_checkpoint_session_store
from cayu.runtime._model_stage_inspection import inspect_model_stage
from cayu.runtime.provider_operations import inspect_provider_operation
from cayu.sessions._call_inspection import (
    InspectionWindow,
    inspect_model_calls,
    inspect_tool_calls,
    redact_inspection_value,
)
from cayu.sessions._environment_evidence import environment_evidence
from cayu.sessions._event_loop_lag import read_event_loop_lag
from cayu.sessions._inbox_item_ids import PENDING_INBOX_KINDS, inbox_session_item_id
from cayu.sessions._rollup import RollupPage, SessionRollupQuery, rollup_page, session_timing
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.fork_comparison import SessionForkComparison, compare_session_forks
from cayu.sessions.interactions import INTERACTION_TERMINAL_EVENT_TYPES, InteractionSummaryEvidence
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import EventRecord, Session, SessionStatus
from cayu.sessions.store import SessionStore
from cayu.sessions.transcript_queries import TranscriptQuery
from cayu.storage._event_chain import event_chain_document

#: The most inbox item ids `session show` lists for one session's pending actions.
MAX_SHOWN_INBOX_ITEMS = 50


@dataclass(frozen=True)
class SessionListPage:
    """One page of `session list` rows, newest activity first unless the query says otherwise."""

    rows: list[dict[str, Any]]
    next_cursor: str | None
    total_count: int | None


@dataclass(frozen=True)
class TranscriptEntry:
    """One transcript message as JSON: `content` is a list of serialized message parts."""

    index: int
    interaction_id: str | None
    role: str
    content: list[dict[str, Any]]


@dataclass(frozen=True)
class TranscriptView:
    entries: list[TranscriptEntry]
    total_records: int


@dataclass(frozen=True)
class InteractionPage:
    rows: list[dict[str, Any]]
    has_more: bool
    next_sequence: int | None


@dataclass(frozen=True)
class OwnerLostPage:
    """Sessions whose execution owner is gone, each row carrying its ``execution``."""

    rows: list[dict[str, Any]]
    #: How many running or interrupting sessions were checked.
    scanned: int
    #: True when ``limit`` was reached before every candidate was checked.
    has_more: bool


#: The statuses a session with a lost owner can have: a pending one hasn't started, and
#: the others have settled (`cayu.sessions.execution.execution_state`).
OWNER_LOST_STATUSES = (SessionStatus.RUNNING, SessionStatus.INTERRUPTING)
_OWNER_LOST_SCAN_PAGE = 500


class SessionReader(Protocol):
    """The reads `cayu session` inspection commands make, from any source."""

    async def list_sessions(
        self, query: SessionQuery, *, overview: bool = False, pricing: PriceBook | None = None
    ) -> SessionListPage:
        """One page of rows; with ``overview``, each row also carries its ``overview``.

        The overview is the `GET /api/sessions?include=overview&include=first_message`
        projection. ``pricing`` prices a local store's overview costs; an Agent prices
        its own.
        """
        ...

    async def require_session(self, session_id: str) -> None:
        """Raise `ValueError("Session not found: ...")` unless the session exists."""
        ...

    async def session_status(self, session_id: str) -> str:
        """The session's status, such as ``completed``; raises like `require_session`."""
        ...

    async def overview(self, session_id: str) -> dict[str, Any]: ...

    async def execution(self, session_id: str) -> dict[str, Any] | None:
        """The session's execution presence, a `SessionExecutionState` as JSON.

        Who holds the running session, until when its lease runs and whether that owner
        is gone (``state == "owner_lost"``). ``None`` when the source can't report it, as
        an Agent whose Cayu predates it. Raises like `require_session`.
        """
        ...

    async def latest_interactions(
        self, session_id: str, *, before_sequence: int | None, limit: int
    ) -> InteractionPage: ...

    async def model_calls(
        self,
        session_id: str,
        window: InspectionWindow,
        *,
        offset: int,
        limit: int,
        pricing: PriceBook | None = None,
    ) -> dict[str, Any]:
        """`inspect_model_calls`: usage (and cost) per model call, unclaimed ledger, aggregate."""
        ...

    async def tool_calls(
        self, session_id: str, window: InspectionWindow, *, offset: int, limit: int
    ) -> dict[str, Any]:
        """`inspect_tool_calls`: paired tool calls without result bodies."""
        ...

    async def environments(self, session_id: str) -> dict[str, Any]:
        """What the session's events prove about its sandboxes and bindings."""
        ...

    async def rollup_page(self, query: SessionRollupQuery) -> RollupPage:
        """One page of `rollup_page`: groups for the next sessions and where to continue."""
        ...

    async def fork_comparison(
        self, source_session_id: str, *, pricing: PriceBook, limit: int
    ) -> SessionForkComparison:
        """`compare_session_forks`; raises like `require_session` for a missing source."""
        ...

    async def query_events(self, query: EventQuery) -> list[EventRecord]: ...

    async def query_transcript(self, query: TranscriptQuery) -> TranscriptView: ...

    async def transcript_message(self, session_id: str, index: int) -> TranscriptEntry: ...

    async def event_chain(self, session_id: str, *, through_sequence: int | None) -> dict[str, Any]:
        """The `GET /api/sessions/{id}/chain` verification; raises like `require_session`."""
        ...

    async def event_chain_head(self, session_id: str) -> dict[str, Any]:
        """`GET /api/sessions/{id}/chain/head`; raises like `require_session`."""
        ...

    async def event_chain_heads(self, *, after: str | None, limit: int) -> dict[str, Any]:
        """`GET /api/event-chains`: sessions whose latest chain hash changed after ``after``."""
        ...

    async def close(self) -> None: ...


async def owner_lost_sessions(
    reader: SessionReader,
    query: SessionQuery,
    *,
    statuses: tuple[SessionStatus, ...] = OWNER_LOST_STATUSES,
) -> OwnerLostPage:
    """Find the sessions whose execution owner is gone, up to ``query.limit`` of them.

    Pages through the sessions ``query`` matches, newest activity first, and reads the
    execution presence of each one in ``statuses``: one store read, or one
    `GET /api/sessions/{id}/state` request to an Agent, per session checked. With one
    status the list is filtered by it; with several, every session is listed in one
    stream and the others are skipped, so the newest are checked first whatever their
    status. ``query``'s status, offset and cursor are replaced.
    """

    for status in statuses:
        if status not in OWNER_LOST_STATUSES:
            raise ValueError(
                f"A {status.value} session can't have lost its owner; only running and "
                "interrupting sessions can."
            )
    candidates = {status.value for status in statuses}
    rows: list[dict[str, Any]] = []
    scanned = 0
    cursor: str | None = None
    while True:
        page = await reader.list_sessions(
            query.model_copy(
                update={
                    "status": statuses[0] if len(statuses) == 1 else None,
                    "offset": 0,
                    "cursor": cursor,
                    "limit": _OWNER_LOST_SCAN_PAGE,
                    "include_total_count": False,
                }
            )
        )
        for row in page.rows:
            if row.get("status") not in candidates:
                continue
            if len(rows) >= query.limit:
                return OwnerLostPage(rows=rows, scanned=scanned, has_more=True)
            scanned += 1
            try:
                execution = await reader.execution(str(row["id"]))
            except ValueError:
                # The session was deleted after the list was read.
                continue
            if execution is None:
                raise ValueError(
                    "This source doesn't report sessions' execution presence, so their "
                    "owners can't be checked; an Agent needs a newer cayu release."
                )
            if execution.get("state") == "owner_lost":
                rows.append({**row, "execution": execution})
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    return OwnerLostPage(rows=rows, scanned=scanned, has_more=False)


def session_list_row(session: Session) -> dict[str, Any]:
    return {
        "id": session.id,
        "status": session.status.value,
        "agent": session.agent_name,
        "provider": session.provider_name,
        "model": session.model,
        "environment": session.environment_name,
        "created_at": session.created_at.isoformat(),
        "updated_at": session.updated_at.isoformat(),
        "last_activity_at": session.last_activity_at.isoformat(),
        "run_epoch": session.run_epoch,
    }


def interaction_row(record: EventRecord) -> dict[str, Any]:
    event = record.event
    if event.interaction_id is None:
        raise ValueError("Interaction lifecycle event has no interaction identity.")
    evidence = InteractionSummaryEvidence.model_validate(event.payload)
    terminal = event.type in INTERACTION_TERMINAL_EVENT_TYPES
    return {
        "interaction_id": event.interaction_id,
        "session_id": event.session_id,
        **evidence.model_dump(mode="json"),
        "start_event_sequence": evidence.start_event_sequence or record.sequence,
        "terminal_event_id": event.id if terminal else None,
        "terminal_event_sequence": record.sequence if terminal else None,
        "updated_at": event.timestamp.isoformat(),
    }


def aggregate_usage_cli_payload(usage: AggregateUsageMetrics) -> dict[str, str]:
    """Project validated aggregate counters through their lossless JSON representation."""

    if type(usage) is not AggregateUsageMetrics:
        raise TypeError("CLI aggregate usage must be an AggregateUsageMetrics instance.")
    serialized = usage.model_dump(mode="json")
    cache = serialized["cache"]
    return {
        "input_tokens": serialized["input_tokens"],
        "output_tokens": serialized["output_tokens"],
        "total_tokens": serialized["total_tokens"],
        "reasoning_tokens": serialized["reasoning_output_tokens"],
        "cache_read_tokens": cache["read_tokens"],
        "cache_write_tokens": cache["write_tokens"],
        "cached_input_tokens": cache["cached_input_tokens"],
        "uncached_input_tokens": cache["uncached_input_tokens"],
    }


class StoreSessionReader:
    """Read a local session store opened read-only."""

    def __init__(self, store: SessionStore) -> None:
        self.store = store

    async def list_sessions(
        self, query: SessionQuery, *, overview: bool = False, pricing: PriceBook | None = None
    ) -> SessionListPage:
        result = await self.store.list_sessions(query)
        rows = (
            await self._overview_rows(result.sessions, pricing)
            if overview
            else [session_list_row(session) for session in result.sessions]
        )
        return SessionListPage(
            rows=rows, next_cursor=result.next_cursor, total_count=result.total_count
        )

    async def _overview_rows(
        self, sessions: list[Session], pricing: PriceBook | None
    ) -> list[dict[str, Any]]:
        """The rows with the overview the server's list route would add to them.

        The server's projection is composed with what a bare store can supply:
        private session IDs, the CLI's pattern redaction instead of the
        application's registered secrets, and no artifact stores, so
        ``uses.artifacts`` is ``None``. Rows whose session changed meanwhile are
        dropped, as the route drops them.
        """

        from cayu.server._session_overview import SessionOverviewService

        service = SessionOverviewService(
            store=self.store,
            pricing=pricing,
            project_session=lambda session_id: session_id,
            redact=redact_inspection_value,
            artifact_stores=dict,
        )
        kept, overviews = await service.read(sessions)
        overviews = await service.with_first_messages(kept, overviews)
        current = await self.store.load_session_instance_ids(tuple(session.id for session in kept))
        rows = []
        for session, projected in zip(kept, overviews, strict=True):
            if current.get(session.id) != session.instance_id:
                continue
            payload = projected.model_dump(mode="json")
            payload["uses"]["artifacts"] = None
            rows.append({**session_list_row(session), "overview": payload})
        return rows

    async def require_session(self, session_id: str) -> None:
        if await self.store.load(session_id) is None:
            raise ValueError(f"Session not found: {session_id}")

    async def session_status(self, session_id: str) -> str:
        state = await self.store.load_state(session_id)
        if state is None:
            raise ValueError(f"Session not found: {session_id}")
        return state.status.value

    async def _inbox_items(self, session_id: str) -> list[dict[str, str]] | None:
        """The inbox items the session's pending actions are listed as, in `cayu inbox`.

        None for a session id the output would redact: an item id encodes it, where redaction
        can't see it (`cayu inbox list --session` names those items).
        """

        if redact_inspection_value(session_id) != session_id:
            return None
        items: list[dict[str, str]] = []
        cursor: str | None = None
        while len(items) < MAX_SHOWN_INBOX_ITEMS:
            page = await self.store.query_pending_actions(
                PendingActionQuery(session_id=session_id, cursor=cursor, limit=200)
            )
            for action in page.actions:
                kind = PENDING_INBOX_KINDS.get(action.kind)
                if kind is None or action.attention_id is None:
                    continue
                item_id = inbox_session_item_id(
                    kind, session_id, action.event.sequence, action.attention_id
                )
                items.append({"id": item_id, "kind": kind})
            if not page.has_more or page.next_cursor is None:
                break
            cursor = page.next_cursor
        return items[:MAX_SHOWN_INBOX_ITEMS]

    async def overview(self, session_id: str) -> dict[str, Any]:
        try:
            summary = await runtime_checkpoint_session_store(self.store).inspect_summary(session_id)
        except KeyError as exc:
            raise ValueError(f"Session not found: {session_id}") from exc
        identity = summary.session
        provider_operation = await inspect_provider_operation(self.store, session_id)
        model_stage = await inspect_model_stage(self.store, session_id)
        return {
            "session": {
                "id": identity.id,
                "parent_session_id": identity.parent_session_id,
                "causal_budget_id": identity.causal_budget_id,
                "agent": identity.agent_name,
                "provider": identity.provider_name,
                "model": identity.model,
                "runtime_name": identity.runtime_name,
                "runtime_version": identity.runtime_version,
                "runtime_build_provenance": identity.runtime_build_provenance.model_dump(
                    mode="json"
                ),
                "environment": identity.environment_name,
                "status": identity.status.value,
                "created_at": identity.created_at.isoformat(),
                "updated_at": identity.updated_at.isoformat(),
                "last_activity_at": identity.last_activity_at.isoformat(),
                "run_epoch": identity.run_epoch,
                "labels": identity.labels,
                "label_count": identity.label_count,
                "labels_truncated": identity.labels_truncated,
            },
            "transcript": {
                "message_count": summary.transcript.record_count,
                "total_message_bytes": summary.transcript.total_bytes,
                "largest_message_bytes": summary.transcript.largest_record_bytes,
            },
            "events": {
                "event_count": summary.events.record_count,
                "total_payload_bytes": summary.events.total_bytes,
                "largest_payload_bytes": summary.events.largest_record_bytes,
            },
            "activity": {
                "model_calls": summary.model_calls,
                "model_calls_with_usage": summary.model_calls_with_usage,
                "tool_calls": summary.tool_calls,
            },
            "usage": aggregate_usage_cli_payload(summary.usage.usage),
            "pending_action": {
                "count": summary.pending_action_count,
                "kinds": [kind.value for kind in summary.pending_action_kinds],
                "issue_count": summary.pending_action_issue_count,
                "inbox_items": await self._inbox_items(session_id)
                if summary.pending_action_count
                else [],
            },
            "queue": {
                "queued": summary.queued_message_count,
                "delivered": summary.delivered_message_count,
                "outstanding": summary.outstanding_message_count,
            },
            "operation": {
                "accepted_event_count": summary.operation_event_count,
                "state": "present" if summary.operation_event_count else "none",
            },
            "provider_operation": provider_operation.model_dump(mode="json"),
            "model_stage": None if model_stage is None else model_stage.model_dump(mode="json"),
            "event_loop_lag": await read_event_loop_lag(self.store, session_id),
            "terminal_failure": {"state": summary.terminal_failure_state},
            "budget": summary.budget.model_dump(mode="json"),
            "timing": (await session_timing(self.store, session_id)).model_dump(mode="json"),
            "execution": await self.execution(session_id),
        }

    async def execution(self, session_id: str) -> dict[str, Any] | None:
        # A store answers without the process's own view: `local_owner` is always false.
        try:
            state = await self.store.inspect_session_execution(session_id)
        except KeyError:
            raise ValueError(f"Session not found: {session_id}") from None
        return state.model_dump(mode="json")

    async def latest_interactions(
        self, session_id: str, *, before_sequence: int | None, limit: int
    ) -> InteractionPage:
        await self.require_session(session_id)
        records = await self.store.query_latest_interaction_events(
            session_id, before_sequence=before_sequence, limit=limit + 1
        )
        has_more = len(records) > limit
        page = records[:limit]
        return InteractionPage(
            rows=[interaction_row(record) for record in page],
            has_more=has_more,
            next_sequence=page[-1].sequence if has_more and page else None,
        )

    async def model_calls(
        self,
        session_id: str,
        window: InspectionWindow,
        *,
        offset: int,
        limit: int,
        pricing: PriceBook | None = None,
    ) -> dict[str, Any]:
        return await inspect_model_calls(
            self.store, session_id, window, offset=offset, limit=limit, pricing=pricing
        )

    async def tool_calls(
        self, session_id: str, window: InspectionWindow, *, offset: int, limit: int
    ) -> dict[str, Any]:
        return await inspect_tool_calls(self.store, session_id, window, offset=offset, limit=limit)

    async def environments(self, session_id: str) -> dict[str, Any]:
        (evidence,) = await environment_evidence(self.store, session_ids=(session_id,))
        return evidence.model_dump(mode="json")

    async def rollup_page(self, query: SessionRollupQuery) -> RollupPage:
        return await rollup_page(self.store, query)

    async def fork_comparison(
        self, source_session_id: str, *, pricing: PriceBook, limit: int
    ) -> SessionForkComparison:
        try:
            return await compare_session_forks(
                self.store, source_session_id, pricing=pricing, limit=limit
            )
        except KeyError:
            raise ValueError(f"Session not found: {source_session_id}") from None

    async def query_events(self, query: EventQuery) -> list[EventRecord]:
        return await self.store.query_events(query)

    async def event_chain(self, session_id: str, *, through_sequence: int | None) -> dict[str, Any]:
        verify = getattr(self.store, "verify_event_chain", None)
        if verify is None:
            raise ValueError("This session store keeps no event chain.")
        try:
            result = await verify(session_id, through_sequence=through_sequence)
        except KeyError:
            raise ValueError(f"Session not found: {session_id}") from None
        return event_chain_document(result)

    async def event_chain_head(self, session_id: str) -> dict[str, Any]:
        read = getattr(self.store, "read_event_chain_head", None)
        if read is None:
            raise ValueError("This session store keeps no event chain.")
        try:
            return asdict(await read(session_id))
        except KeyError:
            raise ValueError(f"Session not found: {session_id}") from None

    async def event_chain_heads(self, *, after: str | None, limit: int) -> dict[str, Any]:
        listing = getattr(self.store, "list_event_chain_heads", None)
        if listing is None:
            raise ValueError("This session store keeps no event chain.")
        return asdict(await listing(after=after, limit=limit))

    async def query_transcript(self, query: TranscriptQuery) -> TranscriptView:
        page = await self.store.query_transcript(query)
        return TranscriptView(
            entries=[
                TranscriptEntry(
                    index=record.index,
                    interaction_id=record.interaction_id,
                    role=str(record.message.role),
                    content=[part.model_dump(mode="json") for part in record.message.content],
                )
                for record in page.records
            ],
            total_records=page.total_records,
        )

    async def transcript_message(self, session_id: str, index: int) -> TranscriptEntry:
        await self.require_session(session_id)
        # A page offset counts surviving messages. An index keeps its original value.
        window = await self.store.load_transcript_window(session_id, start_index=index, limit=1)
        if not window.records or window.records[0].index != index:
            raise ValueError(f"Transcript message not found at index {index}.")
        record = window.records[0]
        return TranscriptEntry(
            index=record.index,
            interaction_id=record.interaction_id,
            role=str(record.message.role),
            content=[_inspect_message_part(part) for part in record.message.content],
        )

    async def close(self) -> None:
        close = getattr(self.store, "close", None)
        if close is not None:
            await close()
