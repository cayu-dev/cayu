"""HTTP assembly for one session's model-call usage, paired tool calls, timing, and rollups.

`GET /sessions/{id}/model-calls` and `GET /sessions/{id}/tool-calls` serve the views behind
`cayu session usage` and `cayu session tools` (`cayu.sessions._call_inspection`), and
`GET /sessions/{id}/timing` the time breakdown `cayu session show` reports. They pair
events by private identity on the server and publish only what the public event API does: a
tool call is named by its `tool_call_correlation_id`, and model step, attempt, round and
budget reservation ids are withheld.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, field_validator

from cayu._validation import MAX_DURABLE_JSON_INTEGER
from cayu.budgets.pricing import PriceBook
from cayu.runtime._tool_call_correlation import public_tool_call_handle
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicSessionAliasNotFound
from cayu.server.contracts import (
    SessionEnvironmentsResponse,
    SessionModelCallsRequest,
    SessionModelCallsResponse,
    SessionTimingResponse,
    SessionToolCallsResponse,
)
from cayu.sessions._call_inspection import (
    ArgumentDisclosure,
    InspectionTooLarge,
    InspectionWindow,
    bounded_price_book,
    inspect_model_calls,
    inspect_tool_calls,
)
from cayu.sessions._environment_evidence import environment_evidence
from cayu.sessions._rollup import RollupPage, SessionRollupQuery, rollup_page, session_timing
from cayu.sessions.fork_comparison import MAX_COMPARED_FORKS, SessionForkComparison
from cayu.sessions.store import SessionStore

NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_PAGE_LIMIT_MAX = 1000
_PRIVATE_ALLOCATION_FIELDS = {"allocation_id", "resource_id", "resource_name"}
_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {"description": "The session does not exist."},
    413: {"description": "The event window holds more than one view reads; narrow it."},
}


def register_session_call_routes(
    router: APIRouter,
    *,
    protected: list[Any],
    store: SessionStore,
    resolve_session: Callable[[str], Awaitable[str]],
    resolve_interaction: Callable[[str, str], Awaitable[str]],
    project_session: Callable[[str], str],
    redact: Callable[[Any], Any],
    codec: Callable[[], PublicAuthorityAliasCodec | None],
    pricing_route: type[APIRoute] = APIRoute,
) -> None:
    async def window(
        session_id: str,
        after_sequence: int | None,
        before_sequence: int | None,
        interaction_id: str | None,
    ) -> tuple[str, InspectionWindow]:
        private_id = await resolve_session(session_id)
        if await store.load_state(private_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if interaction_id is not None:
            interaction_id = await resolve_interaction(private_id, interaction_id)
        return private_id, InspectionWindow(
            after_sequence=after_sequence,
            before_sequence=before_sequence,
            interaction_id=interaction_id,
        )

    async def model_calls(
        session_id: str,
        response: Response,
        *,
        offset: int,
        limit: int,
        after_sequence: int | None,
        before_sequence: int | None,
        interaction_id: str | None,
        pricing: PriceBook | None,
    ) -> dict[str, Any]:
        private_id, selected = await window(
            session_id, after_sequence, before_sequence, interaction_id
        )
        try:
            result = await inspect_model_calls(
                store, private_id, selected, offset=offset, limit=limit, pricing=pricing
            )
        except InspectionTooLarge as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from None
        response.headers["Cache-Control"] = "private, no-store"
        return {
            "session_id": project_session(private_id),
            **result,
            "unmatched_ledger": [
                {**ledger, "reservation_id": None} for ledger in result["unmatched_ledger"]
            ],
        }

    @router.get(
        "/sessions/{session_id}/model-calls",
        response_model=SessionModelCallsResponse,
        responses=_RESPONSES,
        dependencies=protected,
        description=(
            "Per-model-call token usage, budget reservations no call claims, and aggregate "
            "counters for one session, as `cayu session usage` reports them. `offset` and "
            "`limit` page the calls and the reservations alike. POST a price book to price "
            "each call as well."
        ),
    )
    async def get_session_model_calls(
        session_id: NonBlankString,
        response: Response,
        offset: Annotated[int, Query(ge=0, le=MAX_DURABLE_JSON_INTEGER)] = 0,
        limit: Annotated[int, Query(ge=1, le=_PAGE_LIMIT_MAX)] = 100,
        after_sequence: Annotated[int | None, Query(ge=0)] = None,
        before_sequence: Annotated[int | None, Query(ge=1)] = None,
        interaction_id: Annotated[NonBlankString | None, Query()] = None,
    ):
        return await model_calls(
            session_id,
            response,
            offset=offset,
            limit=limit,
            after_sequence=after_sequence,
            before_sequence=before_sequence,
            interaction_id=interaction_id,
            pricing=None,
        )

    async def post_session_model_calls(
        session_id: NonBlankString,
        body: SessionModelCallsRequest,
        response: Response,
        offset: Annotated[int, Query(ge=0, le=MAX_DURABLE_JSON_INTEGER)] = 0,
        limit: Annotated[int, Query(ge=1, le=_PAGE_LIMIT_MAX)] = 100,
        after_sequence: Annotated[int | None, Query(ge=0)] = None,
        before_sequence: Annotated[int | None, Query(ge=1)] = None,
        interaction_id: Annotated[NonBlankString | None, Query()] = None,
    ):
        return await model_calls(
            session_id,
            response,
            offset=offset,
            limit=limit,
            after_sequence=after_sequence,
            before_sequence=before_sequence,
            interaction_id=interaction_id,
            pricing=body.pricing,
        )

    router.add_api_route(
        "/sessions/{session_id}/model-calls",
        post_session_model_calls,
        methods=["POST"],
        response_model=SessionModelCallsResponse,
        responses=_RESPONSES,
        dependencies=protected,
        route_class_override=pricing_route,
        description=(
            "The same view as `GET`, with every call priced on its own date from the "
            "body's price book. `aggregate.estimated_cost` sums priced calls per currency "
            "and `aggregate.unpriced_calls` counts calls the book has no price for."
        ),
    )

    @router.get(
        "/sessions/{session_id}/tool-calls",
        response_model=SessionToolCallsResponse,
        responses=_RESPONSES,
        dependencies=protected,
        description=(
            "One session's tool calls, each start paired with its outcome and approval, "
            "without result bodies, as `cayu session tools` reports them. `tool_call_id` "
            "is the call's `tool_call_correlation_id` from its tool events."
        ),
    )
    async def get_session_tool_calls(
        session_id: NonBlankString,
        response: Response,
        offset: Annotated[int, Query(ge=0, le=MAX_DURABLE_JSON_INTEGER)] = 0,
        limit: Annotated[int, Query(ge=1, le=_PAGE_LIMIT_MAX)] = 100,
        after_sequence: Annotated[int | None, Query(ge=0)] = None,
        before_sequence: Annotated[int | None, Query(ge=1)] = None,
        interaction_id: Annotated[NonBlankString | None, Query()] = None,
    ):
        private_id, selected = await window(
            session_id, after_sequence, before_sequence, interaction_id
        )
        try:
            result = await inspect_tool_calls(
                store,
                private_id,
                selected,
                offset=offset,
                limit=limit,
                disclosure=ArgumentDisclosure(quarantine_pre_execution=True, redact=redact),
            )
        except InspectionTooLarge as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from None
        alias_codec = codec()
        response.headers["Cache-Control"] = "private, no-store"
        return {
            "session_id": project_session(private_id),
            **result,
            "calls": [_public_tool_call(row, private_id, alias_codec) for row in result["calls"]],
        }

    @router.get(
        "/sessions/{session_id}/timing",
        response_model=SessionTimingResponse,
        responses={404: _RESPONSES[404]},
        dependencies=protected,
        description=(
            "Where one session's time went, as `cayu session show` reports it: its elapsed "
            "time split into environment setup, model calls, tool calls, teardown, waits for "
            "a person, the runtime's own work and idle time between turns, the gaps after "
            "the first model call when no call ran, how long single model and tool calls "
            "took, plus each environment operation with the steps it timed."
        ),
    )
    async def get_session_timing(session_id: NonBlankString, response: Response):
        private_id = await resolve_session(session_id)
        if await store.load_state(private_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        timing = (await session_timing(store, private_id)).model_dump(mode="json")
        response.headers["Cache-Control"] = "private, no-store"
        return {
            "session_id": project_session(private_id),
            **timing,
            "environment": [
                {**operation, "environment": redact(operation["environment"])}
                for operation in timing["environment"]
            ],
            "per_tool": [{**tool, "tool": redact(tool["tool"])} for tool in timing["per_tool"]],
        }

    @router.get(
        "/sessions/{session_id}/environments",
        response_model=SessionEnvironmentsResponse,
        responses={404: _RESPONSES[404]},
        dependencies=protected,
        description=(
            "Which sandboxes one session was given, whether its events prove that each is "
            "gone, and what each workspace binding copied back, as `cayu session environments` "
            "reports them. `unknown` means that no event proves it. The allocation ids and "
            "the provider's own ids and names stay in the store."
        ),
    )
    async def get_session_environments(session_id: NonBlankString, response: Response):
        private_id = await resolve_session(session_id)
        try:
            (evidence,) = await environment_evidence(store, session_ids=(private_id,))
        except KeyError:
            raise HTTPException(status_code=404, detail="Session not found") from None
        response.headers["Cache-Control"] = "private, no-store"
        return {
            "session_id": project_session(private_id),
            "session_start_stored": evidence.session_start_stored,
            "allocations": [
                {
                    **redact(item.model_dump(mode="json", exclude=_PRIVATE_ALLOCATION_FIELDS)),
                    "resource_named": bool(item.resource_id or item.resource_name),
                }
                for item in evidence.allocations
            ],
            "bindings": [
                redact(item.model_dump(mode="json", exclude={"binding_generation_id"}))
                for item in evidence.bindings
            ],
        }


def _public_tool_call(
    row: dict[str, Any],
    session_id: str,
    codec: PublicAuthorityAliasCodec | None,
) -> dict[str, Any]:
    round_id, call_id = row.get("tool_round_id"), row.get("tool_call_id")
    handle = (
        public_tool_call_handle(
            session_id=session_id, round_id=round_id, call_id=call_id, codec=codec
        )
        if isinstance(round_id, str) and isinstance(call_id, str)
        else None
    )
    return {
        **row,
        "tool_call_id": handle,
        "model_step_id": None,
        "model_attempt_id": None,
        "tool_round_id": None,
    }


def register_session_rollup_route(
    router: APIRouter,
    *,
    protected: list[Any],
    store: SessionStore,
    redact: Callable[[Any], Any],
    serialize_cursor: Callable[[str | None], str | None],
    pricing_route: type[APIRoute] = APIRoute,
    resolve_scope: Callable[[SessionRollupQuery], Awaitable[SessionRollupQuery]] | None = None,
) -> None:
    async def post_session_rollup(query: SessionRollupQuery, response: Response):
        if resolve_scope is not None:
            # Public session aliases in the causal-budget and root filters name private ids.
            query = await resolve_scope(query)
        try:
            page = await rollup_page(store, query)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        response.headers["Cache-Control"] = "private, no-store"
        return RollupPage(
            groups=[
                group.model_copy(
                    update={
                        "key": redact(group.key),
                        "failure_kinds": [
                            kind.model_copy(update={"tool": redact(kind.tool)})
                            for kind in group.failure_kinds
                        ],
                    }
                )
                for group in page.groups
            ],
            sessions_read=page.sessions_read,
            next_cursor=serialize_cursor(page.next_cursor),
        )

    router.add_api_route(
        "/sessions/rollup",
        post_session_rollup,
        methods=["POST"],
        response_model=RollupPage,
        dependencies=protected,
        route_class_override=pricing_route,
        description=(
            "One page of `cayu session rollup`: usage, cost, time by phase and tool failures "
            "by error kind and owner for up to `max_sessions` sessions created in the window, "
            "grouped by agent, UTC day, Release or `label:KEY`. `causal_budget_id` and "
            "`root_session_id` keep one run's sessions. Groups merge by adding; pass "
            "`next_cursor` back as `cursor` for the next page."
        ),
    )


class SessionForksRequest(BaseModel):
    """`POST /sessions/{id}/forks`: how many forks to compare and an optional price book."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    limit: StrictInt = Field(default=50, ge=1, le=MAX_COMPARED_FORKS)
    pricing: PriceBook | None = None

    @field_validator("pricing")
    @classmethod
    def validate_pricing(cls, value: PriceBook | None) -> PriceBook | None:
        return bounded_price_book(value)


def register_session_forks_route(
    router: APIRouter,
    *,
    protected: list[Any],
    compare: Callable[..., Awaitable[SessionForkComparison]],
    redact: Callable[[Any], Any],
    pricing_route: type[APIRoute] = APIRoute,
) -> None:
    async def post_session_forks(
        session_id: NonBlankString, body: SessionForksRequest, response: Response
    ):
        try:
            comparison = await compare(session_id, pricing=body.pricing, limit=body.limit)
        except (KeyError, PublicSessionAliasNotFound):
            raise HTTPException(status_code=404, detail="Session not found") from None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        response.headers["Cache-Control"] = "private, no-store"
        payload = comparison.model_dump(mode="json")
        # Stored names, paths and codes pass through the application's secret redaction,
        # as the session endpoints' fields do; typed status and time fields are kept.
        payload["forks"] = [_redacted(row, redact) for row in payload["forks"]]
        payload["source_verification"] = _redacted(payload["source_verification"], redact)
        return SessionForkComparison.model_validate_json(json.dumps(payload))

    router.add_api_route(
        "/sessions/{session_id}/forks",
        post_session_forks,
        methods=["POST"],
        response_model=SessionForkComparison,
        responses={404: _RESPONSES[404]},
        dependencies=protected,
        route_class_override=pricing_route,
        description=(
            "The direct forks of one source session side by side, as `cayu session forks` "
            "reports them: each fork's status, fork point, workspace lineage, its own "
            "usage, cost (priced from the body's price book) and time since the fork, and "
            "the workspace paths its tool calls were recorded changing, with the verifier "
            "decisions of the verified tasks the source and each fork ran."
        ),
    )


_UNREDACTED_FORK_FIELDS = frozenset({"status", "created_at", "change", "verdict", "decided_at"})


def _redacted(value: Any, redact: Callable[[Any], Any], key: str | None = None) -> Any:
    if type(value) is str:
        return value if key in _UNREDACTED_FORK_FIELDS else redact(value)
    if type(value) is list:
        return [_redacted(item, redact, key) for item in value]
    if type(value) is dict:
        return {name: _redacted(item, redact, name) for name, item in value.items()}
    return value
