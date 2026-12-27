"""`SessionReader` over a deployed Agent's `/api/sessions/...` endpoints.

The Agent API pages each read with its own bounds (events and transcripts up to 1000 records,
interactions up to 100), filters events by one type at a time and omits a few private fields a
local store reports (`run_epoch`, record byte sizes, queue and budget details). This reader
follows the API's pages to answer the same queries the CLI asks a local store, reads one stream
per requested event type and merges them in sequence order (either way), applies
`since`/`until` to events itself, and leaves what the API doesn't report as `None`.
"""

from __future__ import annotations

import heapq
import json
from collections.abc import Iterator, Mapping
from datetime import datetime
from itertools import islice
from typing import Any, cast
from urllib.parse import quote

from cayu.budgets.pricing import PriceBook
from cayu.budgets.usage import AggregateUsageMetrics
from cayu.cli._cloud_agent_api import CayuApi, CayuApiError, CayuApiNotFound
from cayu.cli._session_reader import (
    MAX_SHOWN_INBOX_ITEMS,
    InteractionPage,
    SessionListPage,
    TranscriptEntry,
    TranscriptView,
    aggregate_usage_cli_payload,
)
from cayu.events import Event
from cayu.session_metadata import TASK_METADATA_KEY
from cayu.sessions._call_inspection import InspectionWindow
from cayu.sessions._event_loop_lag import read_event_loop_lag
from cayu.sessions._rollup import RollupPage, SessionRollupQuery, SessionTiming
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.execution import SessionExecutionState
from cayu.sessions.fork_comparison import SessionForkComparison
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import EventRecord
from cayu.sessions.transcript_queries import TranscriptQuery

_EVENT_PAGE_LIMIT = 1000
_INTERACTION_PAGE_LIMIT = 100
_PENDING_ACTION_PAGE_LIMIT = 200
_MAX_SHOWN_LABELS = 200
_SESSION_NOT_FOUND = "Session not found"


class AgentSessionReader:
    """Read one Cloud Agent's sessions through its Cayu API."""

    def __init__(self, api: CayuApi) -> None:
        self.api = api
        # Set once an Agent refuses a priced rollup page; later pages are asked unpriced.
        self.rollup_pricing_unsupported = False

    async def list_sessions(
        self, query: SessionQuery, *, overview: bool = False, pricing: PriceBook | None = None
    ) -> SessionListPage:
        # The Agent prices overview costs with its own price book.
        del pricing
        params: dict[str, Any] = {
            "limit": query.limit,
            "offset": query.offset or None,
            "cursor": query.cursor,
            "status": None if query.status is None else query.status.value,
            "agent_name": query.agent_name,
            "provider_name": query.provider_name,
            "model": query.model,
            "environment_name": query.environment_name,
            "parent_session_id": query.parent_session_id,
            "causal_budget_id": query.causal_budget_id,
            "task_id": query.task_id,
            "label": [f"{key}={value}" for key, value in query.labels.items()],
            "order_by": query.order_by.value,
            "created_since": _instant(query.created_since),
            "created_before": _instant(query.created_before),
            # The total is opt-in on the API; ask only when the caller wants it.
            "include": (
                [
                    *(["overview", "first_message"] if overview else []),
                    *(["total"] if query.include_total_count else []),
                ]
                or None
            ),
        }
        previews = overview
        windowed = query.created_since is not None or query.created_before is not None
        # An Agent whose Cayu predates the creation-time filter ignores it, so with a window
        # the CLI filters rows itself and applies the offset to the filtered rows.
        skip = query.offset if windowed else 0
        if skip:
            params["offset"] = None
        rows: list[dict[str, Any]] = []
        filtered_here = False
        task_checked = False
        while True:
            # Ask only for what the page still needs, so no row is read past the cursor.
            params["limit"] = min(query.limit - len(rows) + skip, 1000)
            try:
                body = self.api.get("/sessions", query=_query(params), resource="sessions")
            except CayuApiError as exc:
                asked_total = "total" in (params["include"] or [])
                if exc.category != "request_rejected" or not (previews or asked_total):
                    raise
                # An Agent whose Cayu predates first-message previews or the opt-in total
                # rejects them; it lists overviews without previews and always returns
                # the total.
                previews = False
                params["include"] = ["overview"] if overview else None
                body = self.api.get("/sessions", query=_query(params), resource="sessions")
            sessions = body.get("sessions")
            if not isinstance(sessions, list):
                raise CayuApiError("not_cayu", "The Agent's session list is invalid.")
            overviews = body.get("overviews") if overview else None
            if overview and (not isinstance(overviews, list) or len(overviews) != len(sessions)):
                raise CayuApiError(
                    "not_cayu", "The Agent's session list has no overview for every session."
                )
            if query.task_id is not None and not task_checked and sessions:
                self._require_task_filter(sessions[0], query.task_id)
                task_checked = True
            for index, item in enumerate(cast("list[Any]", sessions)):
                if not isinstance(item, dict):
                    continue
                row = _session_list_row(cast("dict[str, Any]", item))
                if overviews is not None:
                    row["overview"] = _overview(overviews[index], previews=previews)
                if not _created_in_window(row, query):
                    filtered_here = True
                elif skip:
                    skip -= 1
                else:
                    rows.append(row)
            next_cursor = body.get("next_cursor")
            next_cursor = next_cursor if isinstance(next_cursor, str) else None
            if (
                not (filtered_here or (query.offset and windowed))
                or len(rows) >= query.limit
                or next_cursor is None
            ):
                break
            params = {**params, "offset": None, "cursor": next_cursor}
        total_count = body.get("total_count")
        return SessionListPage(
            rows=rows,
            next_cursor=next_cursor,
            # Matching rows don't prove an Agent applied the window, so a windowed total
            # from the Agent is never trusted.
            total_count=None if windowed or type(total_count) is not int else total_count,
        )

    def _require_task_filter(self, item: object, task_id: str) -> None:
        """Refuse a list an Agent didn't filter by task: its Cayu predates the filter, so it
        ignores it, and it never marked a session with the task it runs under either."""

        session_id = _mapping(item).get("id")
        detail = self._session_get(session_id) if isinstance(session_id, str) else {}
        if _mapping(detail.get("metadata")).get(TASK_METADATA_KEY) != task_id:
            raise CayuApiError(
                "unsupported",
                "This Agent's Cayu doesn't list sessions by task yet; redeploy it with a "
                "newer cayu release to read them from the CLI.",
            )

    async def require_session(self, session_id: str) -> None:
        self._session_get(session_id)

    async def session_status(self, session_id: str) -> str:
        status = self._session_get(session_id).get("status")
        if not isinstance(status, str):
            raise CayuApiError("not_cayu", "The Agent's session has no status.")
        return status

    async def overview(self, session_id: str) -> dict[str, Any]:
        detail = self._session_get(session_id)
        summary = self._session_get(session_id, "summary")
        state = self._session_get(session_id, "state")
        pending = self._get_supported(
            "/pending-actions",
            {"session_id": session_id, "limit": _PENDING_ACTION_PAGE_LIMIT},
        )
        usage = _mapping(summary.get("usage"))
        labels = _mapping(detail.get("labels"))
        shown_labels = dict(sorted(labels.items())[:_MAX_SHOWN_LABELS])
        actions = [item for item in pending.get("actions", []) if isinstance(item, dict)]
        issues = [item for item in pending.get("issues", []) if isinstance(item, dict)]
        status = state.get("status", detail.get("status"))
        return {
            "session": {
                "id": detail.get("id"),
                "parent_session_id": detail.get("parent_session_id"),
                "causal_budget_id": detail.get("causal_budget_id"),
                "agent": detail.get("agent_name"),
                "provider": detail.get("provider_name"),
                "model": detail.get("model"),
                "runtime_name": detail.get("runtime_name"),
                "runtime_version": detail.get("runtime_version"),
                "runtime_build_provenance": detail.get("runtime_build_provenance"),
                "environment": detail.get("environment_name"),
                "status": status,
                "created_at": _iso(detail.get("created_at")),
                "updated_at": _iso(state.get("updated_at", detail.get("updated_at"))),
                "last_activity_at": _iso(state.get("last_activity_at")),
                "run_epoch": _mapping(state.get("execution")).get("run_epoch"),
                "labels": shown_labels,
                "label_count": len(labels),
                "labels_truncated": len(labels) > len(shown_labels),
            },
            "transcript": {
                "message_count": _mapping(summary.get("transcript")).get("total_messages"),
                "total_message_bytes": None,
                "largest_message_bytes": None,
            },
            "events": {
                "event_count": _mapping(summary.get("events")).get("total_events"),
                "total_payload_bytes": None,
                "largest_payload_bytes": None,
            },
            "activity": {
                "model_calls": usage.get("model_steps"),
                "model_calls_with_usage": None,
                "tool_calls": usage.get("tool_calls"),
            },
            "usage": aggregate_usage_cli_payload(_aggregate_usage(usage.get("usage") or {})),
            "pending_action": {
                "count": len(actions),
                "kinds": sorted({str(item["kind"]) for item in actions if "kind" in item}),
                "issue_count": len(issues),
                "inbox_items": self._inbox_items(session_id) if actions else [],
            },
            "queue": {"queued": None, "delivered": None, "outstanding": None},
            "operation": {"accepted_event_count": None, "state": None},
            "provider_operation": state.get("provider_operation"),
            # None from an Agent whose Cayu predates it, as from a run with no model call.
            "model_stage": state.get("model_stage"),
            "event_loop_lag": await self.event_loop_lag(session_id),
            "terminal_failure": {
                "state": status if status in {"failed", "interrupted"} else "none"
            },
            "budget": None,
            "timing": self.timing(session_id),
            "execution": _execution(state),
        }

    async def execution(self, session_id: str) -> dict[str, Any] | None:
        return _execution(self._session_get(session_id, "state"))

    async def event_loop_lag(self, session_id: str) -> dict[str, Any] | None:
        """The worker's event-loop lag recorded on the session; ``None`` from an Agent whose
        Cayu predates the record, which refuses its event type."""

        try:
            return await read_event_loop_lag(self, session_id)
        except CayuApiError as exc:
            if exc.category in {"request_rejected", "unsupported"}:
                return None
            raise

    def timing(self, session_id: str) -> dict[str, Any] | None:
        """The session's time breakdown; ``None`` from an Agent whose Cayu predates it."""

        try:
            body = self._session_get(session_id, "timing")
        except CayuApiError as exc:
            if exc.category == "unsupported" or exc.status_code in {404, 405}:
                return None
            raise
        try:
            timing = SessionTiming.model_validate_json(json.dumps(body))
        except ValueError as exc:
            raise CayuApiError("not_cayu", "The Agent's session timing is invalid.") from exc
        return timing.model_dump(mode="json")

    async def latest_interactions(
        self, session_id: str, *, before_sequence: int | None, limit: int
    ) -> InteractionPage:
        rows: list[dict[str, Any]] = []
        next_sequence = before_sequence
        has_more = True
        while has_more and len(rows) < limit:
            body = self._session_get(
                session_id,
                "interactions",
                params={
                    "before_sequence": next_sequence,
                    "limit": min(_INTERACTION_PAGE_LIMIT, limit - len(rows)),
                },
            )
            page = [
                {**item, "updated_at": _iso(item.get("updated_at"))}
                for item in body.get("interactions", [])
                if isinstance(item, dict)
            ]
            rows.extend(page)
            raw_next = body.get("next_sequence")
            next_sequence = raw_next if type(raw_next) is int else None
            has_more = body.get("has_more") is True and bool(page) and next_sequence is not None
        return InteractionPage(
            rows=rows, has_more=has_more, next_sequence=next_sequence if has_more else None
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
        params = _window_params(window, offset, limit)
        body = None
        if pricing is not None:
            try:
                body = self._session_post(
                    session_id,
                    "model-calls",
                    params=params,
                    body={"pricing": pricing.model_dump(mode="json")},
                )
            except CayuApiError as exc:
                # An Agent whose Cayu predates pricing here serves only GET; its calls
                # come back without cost.
                if exc.status_code != 405:
                    raise
        if body is None:
            body = self._session_get(session_id, "model-calls", params=params)
        aggregate = _mapping(body.get("aggregate"))
        return {
            **body,
            "aggregate": {**aggregate, "usage": _aggregate_usage(aggregate.get("usage"))},
        }

    async def tool_calls(
        self, session_id: str, window: InspectionWindow, *, offset: int, limit: int
    ) -> dict[str, Any]:
        return self._session_get(
            session_id, "tool-calls", params=_window_params(window, offset, limit)
        )

    async def environments(self, session_id: str) -> dict[str, Any]:
        return self._session_get(session_id, "environments")

    async def rollup_page(self, query: SessionRollupQuery) -> RollupPage:
        if self.rollup_pricing_unsupported:
            query = query.model_copy(update={"pricing": None})
        try:
            try:
                body = self.api.post(
                    "/sessions/rollup", _rollup_body(query), resource="session rollups"
                )
            except CayuApiError as exc:
                if exc.status_code in {400, 422} and (
                    query.causal_budget_id is not None
                    or query.root_session_id is not None
                    or query.task_id is not None
                ):
                    raise CayuApiError(
                        "request_rejected",
                        f"{exc} The Agent's Cayu may predate rollups scoped by "
                        "--causal-budget, --root or --task; redeploy it with a newer cayu "
                        "release, or run `cayu session rollup --sqlite PATH` on a copy of its "
                        "session store.",
                        status_code=exc.status_code,
                        detail=exc.detail,
                    ) from None
                # An Agent whose Cayu predates priced rollups rejects the `pricing` field;
                # its pages come back without cost.
                if query.pricing is None or exc.status_code not in {400, 422}:
                    raise
                self.rollup_pricing_unsupported = True
                query = query.model_copy(update={"pricing": None})
                body = self.api.post(
                    "/sessions/rollup", _rollup_body(query), resource="session rollups"
                )
        except CayuApiError as exc:
            if exc.category == "unsupported" or exc.status_code in {404, 405}:
                raise CayuApiError(
                    "unsupported",
                    "This Agent's Cayu doesn't serve session rollups yet; redeploy it with a "
                    "newer cayu release, or run `cayu session rollup --sqlite PATH` on a copy "
                    "of its session store.",
                    status_code=exc.status_code,
                ) from None
            raise
        try:
            return RollupPage.model_validate_json(json.dumps(body))
        except ValueError as exc:
            raise CayuApiError("not_cayu", "The Agent's session rollup is invalid.") from exc

    async def fork_comparison(
        self, source_session_id: str, *, pricing: PriceBook, limit: int
    ) -> SessionForkComparison:
        body = self._session_post(
            source_session_id,
            "forks",
            params={},
            body={"limit": limit, "pricing": pricing.model_dump(mode="json")},
        )
        try:
            return SessionForkComparison.model_validate_json(json.dumps(body))
        except ValueError as exc:
            raise CayuApiError("not_cayu", "The Agent's fork comparison is invalid.") from exc

    async def query_events(self, query: EventQuery) -> list[EventRecord]:
        if query.session_id is None:
            raise ValueError("Cloud Agent event reads name one session.")
        if query.task_id is not None or query.labels:
            # The session events route takes neither, so it would return every event.
            raise ValueError("--task and --label event filters read a local session store.")
        types: tuple[str | None, ...] = tuple(str(item) for item in query.event_types) or (
            (str(query.event_type),) if query.event_type is not None else (None,)
        )
        if len(types) > 1 and query.before_sequence is None:
            # Separate per-type reads of a live session must share one upper bound, or an
            # event appended between them could fall behind the merged page's cursor.
            latest = self._session_get(
                query.session_id,
                "events",
                params={"order_by": EventOrder.SEQUENCE_DESC.value, "limit": 1},
            )
            newest = [item for item in latest.get("events", []) if isinstance(item, dict)]
            if not newest:
                return []
            query = query.model_copy(update={"before_sequence": int(newest[0]["sequence"]) + 1})
        streams = [self._event_stream(query, event_type) for event_type in types]
        merged = heapq.merge(
            *streams,
            key=lambda record: record.sequence,
            reverse=query.order_by is EventOrder.SEQUENCE_DESC,
        )
        return list(islice(merged, query.limit))

    async def event_chain(self, session_id: str, *, through_sequence: int | None) -> dict[str, Any]:
        return self._session_get(session_id, "chain", params={"through_sequence": through_sequence})

    async def event_chain_head(self, session_id: str) -> dict[str, Any]:
        return self._session_get(session_id, "chain", "head")

    async def event_chain_heads(self, *, after: str | None, limit: int) -> dict[str, Any]:
        return self._get_supported(_path("event-chains"), {"after": after, "limit": limit})

    async def query_transcript(self, query: TranscriptQuery) -> TranscriptView:
        body = self._session_get(
            query.session_id,
            "transcript",
            params={
                "offset": query.offset,
                "limit": query.limit,
                "interaction_id": query.interaction_id,
                "role": None if query.role is None else str(query.role),
            },
        )
        entries = [
            TranscriptEntry(
                index=item["index"],
                interaction_id=item.get("interaction_id"),
                role=str(item.get("role")),
                content=[part for part in item.get("content", []) if isinstance(part, dict)],
            )
            for item in body.get("messages", [])
            if isinstance(item, dict) and type(item.get("index")) is int
        ]
        total = body.get("total_messages")
        return TranscriptView(entries=entries, total_records=total if type(total) is int else 0)

    async def transcript_message(self, session_id: str, index: int) -> TranscriptEntry:
        path = _path("sessions", session_id, "transcript", str(index))
        try:
            body = self.api.get(path, resource="transcript message")
        except CayuApiNotFound as exc:
            if _SESSION_NOT_FOUND in str(exc):
                raise ValueError(f"Session not found: {session_id}") from None
            if "Transcript message not found" in str(exc):
                raise ValueError(f"Transcript message not found at index {index}.") from None
            raise _unsupported(path) from None
        if not isinstance(body, dict) or body.get("content_truncated"):
            raise CayuApiError("not_cayu", "The transcript message is invalid or incomplete.")
        content = body.get("content")
        role = body.get("role")
        interaction_id = body.get("interaction_id")
        if (
            type(body.get("index")) is not int
            or body["index"] != index
            or not isinstance(role, str)
            or (interaction_id is not None and not isinstance(interaction_id, str))
            or not isinstance(content, list)
            or not content
            or any(
                not isinstance(part, dict)
                or not isinstance(part.get("type"), str)
                or part.get("truncated")
                or (
                    part["type"] == "text"
                    and (not isinstance(part.get("text"), str) or not part["text"].strip())
                )
                for part in content
            )
        ):
            raise CayuApiError("not_cayu", "The transcript message is invalid or incomplete.")
        return TranscriptEntry(
            index=index, interaction_id=interaction_id, role=role, content=content
        )

    async def close(self) -> None:
        self.api.close()

    def _event_stream(self, query: EventQuery, event_type: str | None) -> Iterator[EventRecord]:
        descending = query.order_by is EventOrder.SEQUENCE_DESC
        after, before = query.after_sequence, query.before_sequence
        page_size = min(_EVENT_PAGE_LIMIT, query.limit)
        while True:
            body = self._session_get(
                query.session_id or "",
                "events",
                params={
                    "event_type": event_type,
                    "interaction_id": query.interaction_id,
                    "tool_name": query.tool_name,
                    "agent_name": query.agent_name,
                    "environment_name": query.environment_name,
                    "after_sequence": after,
                    "before_sequence": before,
                    "order_by": query.order_by.value,
                    "limit": page_size,
                },
            )
            page = [
                _event_record(item) for item in body.get("events", []) if isinstance(item, dict)
            ]
            for record in page:
                timestamp = record.event.timestamp
                if query.since is not None and timestamp < query.since:
                    continue
                if query.until is not None and timestamp >= query.until:
                    continue
                yield record
            if not page or body.get("has_more") is not True:
                return
            if descending:
                before = page[-1].sequence
            else:
                after = page[-1].sequence

    def _session_get(
        self,
        session_id: str,
        *resource: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        path = _path("sessions", session_id, *resource)
        try:
            return self.api.get(path, query=_query(params), resource=_resource(path))
        except CayuApiNotFound as exc:
            if _SESSION_NOT_FOUND in str(exc):
                raise ValueError(f"Session not found: {session_id}") from None
            raise _unsupported(path) from None

    def _session_post(
        self,
        session_id: str,
        *resource: str,
        params: dict[str, Any],
        body: dict[str, Any],
    ) -> dict[str, Any]:
        path = _path("sessions", session_id, *resource)
        try:
            return self.api.post(path, body, query=_query(params), resource=_resource(path))
        except CayuApiNotFound as exc:
            if _SESSION_NOT_FOUND in str(exc):
                raise ValueError(f"Session not found: {session_id}") from None
            raise _unsupported(path) from None

    def _inbox_items(self, session_id: str) -> list[dict[str, str]] | None:
        """The session's inbox items, read from the Agent's inbox for this one session;
        ``None`` when the Agent serves no inbox."""

        try:
            body = self._get_supported(
                "/inbox", {"session_id": session_id, "limit": MAX_SHOWN_INBOX_ITEMS}
            )
        except CayuApiError as exc:
            if exc.category == "unsupported":
                return None
            raise
        return [
            {"id": str(item["id"]), "kind": str(item.get("kind"))}
            for item in body.get("items", [])
            if isinstance(item, dict)
            and isinstance(item.get("id"), str)
            and item.get("session_id") == session_id
            and item.get("kind") != "knowledge"
        ][:MAX_SHOWN_INBOX_ITEMS]

    def _get_supported(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            return self.api.get(path, query=_query(params), resource=_resource(path))
        except CayuApiNotFound:
            raise _unsupported(path) from None


def _execution(state: dict[str, Any]) -> dict[str, Any] | None:
    """The `execution` of a `GET /api/sessions/{id}/state` body; ``None`` from an Agent
    whose Cayu predates it."""

    if "execution" not in state:
        return None
    # A later Cayu may add fields; read the ones this CLI knows.
    known = {
        key: value
        for key, value in _mapping(state["execution"]).items()
        if key in SessionExecutionState.model_fields
    }
    try:
        execution = SessionExecutionState.model_validate_json(json.dumps(known))
    except ValueError as exc:
        raise CayuApiError("not_cayu", "The Agent's session execution state is invalid.") from exc
    return execution.model_dump(mode="json")


def _instant(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _created_in_window(row: dict[str, Any], query: SessionQuery) -> bool:
    if query.created_since is None and query.created_before is None:
        return True
    try:
        created = datetime.fromisoformat(str(row.get("created_at")))
    except ValueError:
        return False
    return (query.created_since is None or created >= query.created_since) and (
        query.created_before is None or created < query.created_before
    )


def _window_params(window: InspectionWindow, offset: int, limit: int) -> dict[str, Any]:
    return {
        "offset": offset,
        "limit": limit,
        "after_sequence": window.after_sequence,
        "before_sequence": window.before_sequence,
        "interaction_id": window.interaction_id,
    }


def _session_list_row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "status": item.get("status"),
        "agent": item.get("agent_name"),
        "provider": item.get("provider_name"),
        "model": item.get("model"),
        "environment": item.get("environment_name"),
        "created_at": _iso(item.get("created_at")),
        "updated_at": _iso(item.get("updated_at")),
        "last_activity_at": _iso(item.get("last_activity_at")),
        "run_epoch": item.get("run_epoch"),
    }


def _overview(item: object, *, previews: bool) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise CayuApiError("not_cayu", "The Agent returned a session overview the CLI can't read.")
    overview = cast("dict[str, Any]", item)
    if previews:
        return overview
    return {**overview, "first_message": None, "first_message_unavailable": True}


def _event_record(item: dict[str, Any]) -> EventRecord:
    sequence = item.get("sequence")
    fields = {key: value for key, value in item.items() if key != "sequence"}
    try:
        return EventRecord.model_validate(
            {"sequence": sequence, "event": Event.model_validate(fields)}
        )
    except ValueError as exc:
        raise CayuApiError(
            "not_cayu", f"The Agent returned an event the CLI can't read (sequence {sequence})."
        ) from exc


def _aggregate_usage(value: object) -> AggregateUsageMetrics:
    # Aggregate counters travel as decimal strings; JSON-mode validation reads them back.
    try:
        return AggregateUsageMetrics.model_validate_json(json.dumps(value))
    except ValueError as exc:
        raise CayuApiError("not_cayu", "The Agent's usage counters are invalid.") from exc


def _iso(value: object) -> object:
    """A timestamp in the form a local store reports it (`+00:00`, not `Z`)."""

    if not isinstance(value, str):
        return value
    try:
        return datetime.fromisoformat(value).isoformat()
    except ValueError:
        return value


def _mapping(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


# Rollup fields a later Cayu added; an older Agent rejects them whatever their value.
_OPTIONAL_ROLLUP_FIELDS = ("pricing", "causal_budget_id", "root_session_id", "task_id")


def _rollup_body(query: SessionRollupQuery) -> dict[str, Any]:
    """A rollup page request; unset later fields are left out, since an older Agent
    rejects them whatever their value."""

    body = query.model_dump(mode="json")
    for name in _OPTIONAL_ROLLUP_FIELDS:
        if getattr(query, name) is None:
            body.pop(name, None)
    return body


def _unsupported(path: str) -> CayuApiError:
    return CayuApiError(
        "unsupported",
        f"This Agent's Cayu doesn't serve session {path.split('/')[-1]} yet; "
        "redeploy it with a newer cayu release to read them from the CLI.",
        status_code=404,
    )


def _path(*segments: str) -> str:
    """An API path whose variable segments (such as a session id) are escaped."""

    return "".join("/" + quote(segment, safe="") for segment in segments)


def _resource(path: str) -> str:
    """How messages name what ``path`` reads, for example ``session events``."""

    segments = path.strip("/").split("/")
    return "the session" if len(segments) <= 2 else f"session {segments[-1]}"


def _query(params: Mapping[str, Any] | None) -> dict[str, str | list[str]]:
    """Query parameters as strings, leaving out unset ones."""

    query: dict[str, str | list[str]] = {}
    for key, value in (params or {}).items():
        if value is None:
            continue
        values = list(value) if isinstance(value, list | tuple) else [value]
        strings = ["true" if v is True else "false" if v is False else str(v) for v in values]
        if isinstance(value, list | tuple):
            if strings:
                query[key] = strings
        else:
            query[key] = strings[0]
    return query
