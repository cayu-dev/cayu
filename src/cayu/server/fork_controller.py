"""HTTP entrance for enrolled fork controllers.

Mount this router in a host application that authenticates its callers. The
host's ``authenticate`` callback names the subject; request bodies never select
the controller or carry its authority. ``ForkControllerBearerAuth`` is a stock
``authenticate`` callback that maps bearer tokens to subjects. Read routes use
the control plane's serializers and byte limits; the store applies the
controller's read limit to every read.
"""

from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable, Mapping
from contextlib import aclosing, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError

from cayu.server._extra import reraise_missing_server_extra

try:
    from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
    from fastapi.responses import StreamingResponse
except ModuleNotFoundError as exc:
    reraise_missing_server_extra(exc)

from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    json_utf8_size_within_limit,
    require_durable_clean_nonblank,
)
from cayu.applications import CayuApp
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.budgets.base import BudgetLimit, BudgetReservation
from cayu.budgets.pricing import PriceBook, load_price_book
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.events import EventType
from cayu.fork_controllers import (
    FORK_CONTROLLER_READ_DEFAULT_BYTES,
    FORK_CONTROLLER_READ_MAX_BYTES,
    ForkCapPricing,
    ForkController,
    ForkControllerAccess,
    ForkControllerDenied,
    ForkControllerEnrollment,
    ForkControllerMode,
    ForkHostToolRule,
    gateway_fork_cap_pricing,
)
from cayu.providers.gateway import GatewayPrices, GatewayProvider
from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionRejected,
    ExecutionProfileMigrationRequired,
    ExecutionProfileMismatchError,
    ExecutionProfileRunSettingsMismatch,
)
from cayu.server._bearer_digests import (
    BEARER_CREDENTIAL,
    configured_digest,
    matching_value,
    presented_bearer_digest,
    token_digest,
)
from cayu.server.auth import AuthConfigurationError
from cayu.server.contracts import (
    ApiEventRecord,
    ApiSessionDetail,
    ApiSupervisionEvent,
    ListSessionsResponse,
    SupervisionEventsRequest,
)
from cayu.server.routes import (
    _BoundedPrivateJsonBodyRoute,
    _BoundedSupervisionEventsRoute,
    _serialize_event_record,
    _serialize_session_base,
    _serialize_session_cursor,
    _serialize_session_detail,
    _serialize_supervision_event,
    _supervision_event_query_from_request,
)
from cayu.sessions._correlation import CORRELATION_FIELDS
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventOrder, EventQuery, EventQueryResultTooLarge
from cayu.sessions.forks import (
    ForkRefusalReason,
    ForkRefused,
    ForkRequestConflict,
    ForkWorkspaceUnavailable,
)
from cayu.sessions.queries import SessionOrder, SessionQuery
from cayu.sessions.records import (
    EventRecord,
    SessionApprovalCheckpointPending,
    SessionInputCheckpointPending,
    SessionInterruptionCascadePending,
    SessionStatus,
    SessionStatusConflict,
    SessionToolEffectPending,
    SessionWakeCheckpointPending,
)
from cayu.sessions.requests import ForkSessionRequest, ResumeRequest
from cayu.sessions.supervision_events import (
    SupervisionEventCursorInvalid,
    SupervisionEventResultTooLarge,
)

_DENIED = "Fork controller access denied."
_NO_STORE = {"Cache-Control": "private, no-store"}
FORK_CONTROLLER_EVENT_PAGE_MAX = 1000
FORK_CONTROLLER_EVENT_QUERY_MAX_SESSION_IDS = 500
FORK_CONTROLLER_EVENT_QUERY_MAX_REQUEST_BYTES = 64 * 1024
FORK_CONTROLLER_TOKENS_VARIABLE = "CAYU_FORK_CONTROLLER_TOKENS"
FORK_CONTROLLER_TOKEN_MIN_CHARS = 32
FORK_CONTROLLER_MAX_TOKENS = 64


class ForkControllerBearerAuth:
    """Stock ``authenticate`` callback mapping bearer tokens to controller subjects.

    ``tokens`` maps each token to the subject it authenticates; two tokens may
    name one subject, for rotation. Only SHA-256 digests of the tokens are kept,
    and a presented token is compared with every entry in constant time. A
    missing, malformed, repeated or unknown ``Authorization`` header returns
    ``""``, which the router answers with 401. Tokens never appear in errors,
    logs or ``repr``.
    """

    __slots__ = ("_entries",)

    def __init__(self, tokens: Mapping[str, str]) -> None:
        if not isinstance(tokens, Mapping):
            raise TypeError("tokens must map bearer tokens to subjects.")
        _require_token_count(len(tokens))
        entries: list[tuple[bytes, str]] = []
        for index, (token, subject) in enumerate(tokens.items()):
            if (
                type(token) is not str
                or len(token) < FORK_CONTROLLER_TOKEN_MIN_CHARS
                or BEARER_CREDENTIAL.fullmatch(token) is None
            ):
                raise AuthConfigurationError(
                    f"Fork-controller bearer token {index} must be a bearer credential of at "
                    f"least {FORK_CONTROLLER_TOKEN_MIN_CHARS} characters."
                )
            entries.append((token_digest(token), _entry_subject(subject, index)))
        self._entries = tuple(entries)

    @classmethod
    def from_token_digests(cls, digests: Mapping[str, str]) -> ForkControllerBearerAuth:
        """Map lowercase hex SHA-256 digests of bearer tokens to subjects.

        Use it when the host holds only digests, so the tokens themselves never
        reach the process. Cayu can't check a token's length from its digest;
        issue tokens of at least ``FORK_CONTROLLER_TOKEN_MIN_CHARS`` random
        characters. Digests never appear in errors, logs or ``repr``.
        """

        if not isinstance(digests, Mapping):
            raise TypeError("digests must map token digests to subjects.")
        _require_token_count(len(digests))
        entries: list[tuple[bytes, str]] = []
        for index, (digest, subject) in enumerate(digests.items()):
            configured = configured_digest(digest)
            if configured is None:
                raise AuthConfigurationError(
                    f"Fork-controller token digest {index} must be a lowercase hex SHA-256 digest."
                )
            entries.append((configured, _entry_subject(subject, index)))
        auth = cls.__new__(cls)
        auth._entries = tuple(entries)
        return auth

    @classmethod
    def from_environment(
        cls,
        variable: str = FORK_CONTROLLER_TOKENS_VARIABLE,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> ForkControllerBearerAuth:
        """Read a JSON object of ``{"<token>": "<subject>"}`` from one environment variable.

        The variable is read once, when this method is called. ``environ``
        replaces ``os.environ`` for tests and for callers that resolve secrets
        into a mapping first.
        """

        source: Mapping[str, str] = os.environ if environ is None else environ
        raw = source.get(variable)
        if not isinstance(raw, str) or not raw.strip():
            raise AuthConfigurationError(f"{variable} must be set to a JSON object of tokens.")
        return cls(_token_mapping(raw, variable))

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> ForkControllerBearerAuth:
        """Read a JSON object of ``{"<token>": "<subject>"}`` from a file, such as a mounted secret."""

        # Decode errors hold the file's bytes, tokens included, so the
        # configuration error is raised outside the handler: it must not chain them.
        raw: str | None = None
        with suppress(OSError, UnicodeDecodeError):
            raw = Path(path).read_text(encoding="utf-8")
        if raw is None:
            raise AuthConfigurationError("The fork-controller token file could not be read.")
        return cls(_token_mapping(raw, "The fork-controller token file"))

    async def __call__(self, request: Request) -> str:
        presented = presented_bearer_digest(request)
        if presented is None:
            return ""
        return matching_value(presented, self._entries) or ""

    def __repr__(self) -> str:
        return f"ForkControllerBearerAuth(tokens={len(self._entries)})"


def _require_token_count(count: int) -> None:
    if not count:
        raise AuthConfigurationError("At least one fork-controller bearer token is required.")
    if count > FORK_CONTROLLER_MAX_TOKENS:
        raise AuthConfigurationError(
            f"At most {FORK_CONTROLLER_MAX_TOKENS} fork-controller bearer tokens are allowed."
        )


def _entry_subject(subject: object, index: int) -> str:
    if type(subject) is not str:
        raise AuthConfigurationError(
            f"The subject for fork-controller bearer token {index} must be a string."
        )
    try:
        return require_durable_clean_nonblank(subject, "subject")
    except ValueError:
        raise AuthConfigurationError(
            f"The subject for fork-controller bearer token {index} is not a valid subject."
        ) from None


def _token_mapping(raw: str, source_name: str) -> dict[str, str]:
    # A JSON error keeps the whole document, tokens included, so it is not chained.
    parsed = True
    try:
        value = json.loads(raw)
    except ValueError:
        parsed = False
    if not parsed:
        raise AuthConfigurationError(f"{source_name} is not valid JSON.")
    if type(value) is not dict:
        raise AuthConfigurationError(f"{source_name} must be a JSON object of tokens to subjects.")
    return value


# Each refusal's status and message are fixed here, never taken from the
# exception, whose text may name private ids. 409: the source's state stops the
# request and may change. 422: the request cannot work as asked.
_FORK_REFUSALS: dict[ForkRefusalReason, tuple[int, str]] = {
    ForkRefusalReason.SOURCE_NOT_SETTLED: (
        409,
        "The source is still running; fork it once it is completed, failed or interrupted.",
    ),
    ForkRefusalReason.SOURCE_AWAITING_APPROVAL: (
        409,
        "The source is waiting on a tool approval; it can be forked once that is resolved.",
    ),
    ForkRefusalReason.SOURCE_AWAITING_USER_INPUT: (
        409,
        "The source is waiting on user input; it can be forked once that is answered.",
    ),
    ForkRefusalReason.SOURCE_PENDING_TOOL_ROUND: (
        409,
        "The source has a pending tool round; it can be forked once it is resumed or recovered.",
    ),
    ForkRefusalReason.SOURCE_OPERATION_IN_PROGRESS: (
        409,
        "An operation is still in progress on the source; retry once it finishes.",
    ),
    ForkRefusalReason.SOURCE_NEEDS_RECOVERY: (
        409,
        "The source has an incomplete interruption; it can be forked once it is recovered.",
    ),
    ForkRefusalReason.SOURCE_CHECKPOINT_MISSING: (
        409,
        "The interrupted source has no checkpoint state to fork from.",
    ),
    ForkRefusalReason.SOURCE_INTERRUPTED_NEEDS_CHECKPOINT: (
        422,
        "An interrupted source keeps its checkpoint unless the fork starts at a transcript_cursor.",
    ),
    ForkRefusalReason.CURSOR_REQUIRES_NO_CHECKPOINT: (
        422,
        "A fork with transcript_cursor needs copy_checkpoint set to false.",
    ),
    ForkRefusalReason.CURSOR_OUT_OF_RANGE: (
        422,
        "transcript_cursor is past the end of the source transcript.",
    ),
    ForkRefusalReason.MAX_FORKS_REACHED: (
        409,
        "The controller has as many forks as its host allows; no fork was created.",
    ),
    ForkRefusalReason.RESUME_ALREADY_ADMITTED: (
        409,
        "A resume with this Idempotency-Key was already admitted; read the fork for its outcome.",
    ),
    ForkRefusalReason.RESUME_CONTINUES_PENDING_WORK: (
        409,
        "The fork has an unfinished model or tool step, which a resume with an Idempotency-Key "
        "cannot continue. No work was admitted.",
    ),
}


_WAITING_ERRORS = (
    SessionApprovalCheckpointPending,
    SessionInputCheckpointPending,
    SessionToolEffectPending,
    SessionWakeCheckpointPending,
)


def _conflict(code: str, message: str, status_code: int = 409) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _refused(error: ForkRefused) -> HTTPException:
    status_code, message = _FORK_REFUSALS[error.reason]
    return _conflict(error.reason.value, message, status_code)


def _profile_mismatch(error: ExecutionProfileMismatchError) -> HTTPException:
    # Only the component classes are published: the exception's text names the
    # private session id and the host's code.
    if isinstance(error, ExecutionProfileMigrationRequired):
        code = "execution_profile_migration_required"
        message = "The host requires an execution-profile migration before this session runs."
    elif isinstance(error, ExecutionProfileRunSettingsMismatch):
        code = "run_settings_mismatch"
        message = (
            "This resume's run settings differ from those the session was admitted with, in "
            "the listed component classes. Resume with the settings it last ran with; a "
            "controller has no other way to run this turn. A new fork whose initial_invocation "
            "carries the turn runs only once the host dispatches it. No work was admitted."
        )
    else:
        code = "execution_profile_mismatch"
        message = (
            "The session's execution profile differs from this resume's, in the listed "
            "component classes: the host changed since the session last ran or, for "
            "provider_request_policy, this resume leaves out the thinking or failover "
            "settings the session ran with. No work was admitted."
        )
    return HTTPException(
        status_code=409,
        detail={
            "code": code,
            "message": message,
            "changed_component_classes": [
                component.value for component in error.changed_component_classes
            ],
        },
    )


def _answer(error: Exception) -> HTTPException | None:
    """The answer for an error a controller can act on, the same on every route.

    Details are fixed: an absent session and a foreign one look the same. ``None`` is
    for an error the route reads its own way, or that is unexpected and stays a 500.
    """

    if isinstance(error, ForkControllerDenied | KeyError):
        return HTTPException(status_code=403, detail=_DENIED)
    if isinstance(error, ForkRefused):
        return _refused(error)
    if isinstance(error, ExecutionDeadlineExceeded):
        return _conflict(
            "execution_deadline_expired",
            "The execution deadline for this operation has expired.",
            422,
        )
    if isinstance(error, ExecutionProfileAdoptionRejected):
        return _conflict(
            "execution_profile_adoption_rejected", "The fork's execution profile was not adopted."
        )
    if isinstance(error, ExecutionProfileMismatchError):
        return _profile_mismatch(error)
    if isinstance(error, ForkRequestConflict):
        return _conflict(
            "fork_request_conflict", "The fork destination exists with a different request."
        )
    if isinstance(error, SessionRunFenced):
        # For example, the source moved after the controller's exact snapshot.
        return _conflict(
            "session_run_fenced", "The session changed during the request; read it again."
        )
    if isinstance(error, SessionStatusConflict):
        # For example, a resume of a fork that is still running.
        return _conflict("session_status_conflict", "Invalid fork-controller request.", 422)
    if isinstance(error, _WAITING_ERRORS):
        return _conflict(
            "session_awaiting_settlement",
            "The fork waits on an approval, an answer, a wake or a tool call of unknown "
            "outcome; it can be resumed once that is settled. No work was admitted.",
        )
    if isinstance(error, SessionInterruptionCascadePending):
        return _conflict(
            "interruption_cascade_pending",
            "The fork has an incomplete background interruption cascade; retry the "
            "interruption before resuming. No work was admitted.",
        )
    if isinstance(error, ForkWorkspaceUnavailable):
        return _conflict(
            "fork_workspace_unavailable",
            "The fork's isolated workspace is gone, so it can't run again; make a new fork.",
        )
    if isinstance(error, ApplicationAdmissionsSealed):
        return _conflict("shutting_down", "The host is shutting down; send it again later.", 503)
    return None


async def _stream(events):
    # Admission failures surface before any successful HTTP headers are sent.
    try:
        first = await anext(events)
    except StopAsyncIteration:
        return StreamingResponse(iter(()), media_type="text/event-stream")
    except Exception as error:
        await events.aclose()
        answer = _answer(error)
        if answer is None and isinstance(error, ValueError):
            answer = HTTPException(status_code=422, detail="Invalid fork-controller request.")
        if answer is None:
            raise
        raise answer from None

    async def body():
        async with aclosing(events):
            yield "data: " + first.model_dump_json() + "\n\n"
            async for event in events:
                yield "data: " + event.model_dump_json() + "\n\n"

    return StreamingResponse(body(), media_type="text/event-stream")


class ForkControllerEventQueryRequest(BaseModel):
    """Cross-session event query for a controller; host-authority fields do not exist here.

    ``since`` may be omitted; the page is bounded by ``after_sequence``,
    ``limit`` and ``max_bytes``. A query that is not for exactly one session
    reads in ascending order only and starts after ``after_sequence``, 0 when
    omitted. Session ids the controller may not read match nothing.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    session_id: str | None = None
    session_ids: tuple[str, ...] = Field(
        default=(), max_length=FORK_CONTROLLER_EVENT_QUERY_MAX_SESSION_IDS
    )
    event_type: EventType | str | None = None
    event_types: tuple[EventType | str, ...] = Field(default=(), max_length=len(EventType))
    exclude_event_types: tuple[EventType | str, ...] = Field(default=(), max_length=len(EventType))
    agent_name: str | None = None
    environment_name: str | None = None
    tool_name: str | None = None
    since: datetime | None = None
    until: datetime | None = None
    after_sequence: StrictInt | None = None
    before_sequence: StrictInt | None = None
    limit: StrictInt = Field(default=100, ge=1, le=FORK_CONTROLLER_EVENT_PAGE_MAX)
    order_by: EventOrder = EventOrder.SEQUENCE_ASC
    exclude_forked_sessions: StrictBool = False
    max_bytes: StrictInt = Field(
        default=FORK_CONTROLLER_READ_DEFAULT_BYTES, ge=1, le=FORK_CONTROLLER_READ_MAX_BYTES
    )


class ForkControllerEventsResponse(BaseModel):
    """One page of events; ``next_sequence`` continues it in ``order_by`` order."""

    events: list[ApiEventRecord]
    order_by: EventOrder
    next_sequence: StrictInt | None
    has_more: StrictBool


class ForkControllerSessionEventsResponse(ForkControllerEventsResponse):
    session_id: str


class ForkControllerSupervisionEvent(ApiSupervisionEvent):
    """One supervision touch plus keyed correlation values that join its events.

    ``tool_call_correlation_ids`` follow the touched calls in order and equal
    their tool events' ``tool_call_correlation_id``. The other values equal the
    same-named fields on the session's tool and model events. None of them is
    resolution authority. Without a configured alias keyring the four fields
    are absent from the response.
    """

    tool_call_correlation_ids: list[str] = Field(default_factory=list)
    tool_round_correlation_id: str | None = None
    model_step_correlation_id: str | None = None
    model_attempt_correlation_id: str | None = None


class ForkControllerSupervisionEventsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[ForkControllerSupervisionEvent]
    next_cursor: str
    has_more: StrictBool


class _BoundedEventQueryRoute(_BoundedPrivateJsonBodyRoute):
    """Bound controller event queries before FastAPI parses their filters."""

    max_request_bytes = FORK_CONTROLLER_EVENT_QUERY_MAX_REQUEST_BYTES
    invalid_request_detail = "Invalid fork-controller event query."
    oversized_request_detail = "Fork-controller event query exceeds the server byte limit."


def _too_large() -> HTTPException:
    return HTTPException(
        status_code=413,
        detail="The result exceeds the byte limit; request a smaller page.",
        headers=_NO_STORE,
    )


async def _read(operation: Awaitable[Any]) -> Any:
    """Map read failures to fixed details; an absent session and a foreign one look the same."""

    try:
        return await operation
    except NotImplementedError:
        raise HTTPException(
            status_code=501,
            detail="The configured session store does not support fork-controller reads.",
            headers=_NO_STORE,
        ) from None
    except (EventQueryResultTooLarge, SupervisionEventResultTooLarge):
        raise _too_large() from None
    except SupervisionEventCursorInvalid:
        raise HTTPException(
            status_code=422, detail="Invalid supervision event cursor.", headers=_NO_STORE
        ) from None
    except Exception as error:
        answer = _answer(error)
        if answer is None and isinstance(error, ValueError):
            answer = HTTPException(status_code=422, detail="Invalid fork-controller read.")
        if answer is None:
            raise
        answer.headers = _NO_STORE
        raise answer from None


def _controller_event(
    app: CayuApp, handle: ForkControllerAccess, record: EventRecord
) -> dict[str, Any]:
    """Serialize like the control plane, then publish only derived correlation values.

    Every correlation field is dropped first, including the control plane's own
    ``tool_call_correlation_id``, which a host without a keyring derives from a
    process-local key; only keyed values are added back.
    """

    serialized = _serialize_event_record(app, record)
    payload = serialized["payload"]
    for field in CORRELATION_FIELDS:
        payload.pop(field, None)
    payload.update(handle.event_correlation_ids(record))
    return serialized


def _event_page(
    app: CayuApp,
    handle: ForkControllerAccess,
    page: tuple[list[EventRecord], bool],
    *,
    order_by: EventOrder,
    after_sequence: int | None,
    before_sequence: int | None,
    max_bytes: int,
) -> dict[str, Any]:
    records, has_more = page
    cursor = after_sequence if order_by is EventOrder.SEQUENCE_ASC else before_sequence
    payload = {
        "events": [_controller_event(app, handle, record) for record in records],
        "order_by": order_by,
        "next_sequence": records[-1].sequence if records else cursor,
        "has_more": has_more,
    }
    if not json_utf8_size_within_limit(payload["events"], max_bytes):
        raise _too_large()
    return payload


def _with_authenticated_actor(body, subject: str):
    """Adoption provenance comes from authentication, never from the request body."""

    intent = body.profile_adoption
    if intent is None:
        return body
    if intent.requested_by.subject != subject:
        # Never silently replace a claimed actor; the audit trail would disagree.
        raise HTTPException(status_code=403, detail=_DENIED)
    return body.model_copy(
        update={
            "profile_adoption": intent.model_copy(
                update={
                    "requested_by": ResolutionActor(
                        subject=subject, source=ResolutionActorSource.HTTP_AUTH
                    )
                }
            )
        }
    )


def create_fork_controller_router(
    app: CayuApp,
    *,
    authenticate: Callable[[Request], Awaitable[str]],
    prefix: str = "/fork-controller",
) -> APIRouter:
    """Mount enrollment, source snapshots, forks, resumes and read routes for controllers."""

    if not callable(authenticate):
        raise TypeError("A trusted authentication callback is required.")
    router = APIRouter(prefix=prefix)

    async def access(request: Request) -> ForkControllerAccess:
        subject = await authenticate(request)
        if type(subject) is not str or not subject.strip() or subject != subject.strip():
            raise HTTPException(status_code=401, detail="Authentication required.")
        try:
            return app.fork_controller_access(subject)
        except ForkControllerDenied:
            raise HTTPException(status_code=403, detail=_DENIED) from None

    access_dependency = Depends(access)

    @router.get("/enrollment", response_model=ForkControllerEnrollment)
    async def enrollment(handle: ForkControllerAccess = access_dependency):
        # Caps that follow live prices report availability at the current prices;
        # when they can't be read, at the prices they last had.
        with suppress(ForkControllerDenied):
            await app._agent_registry.price_fork_controller_caps(handle.controller_name)
        return handle.enrollment()

    @router.get("/sources/{session_id}/snapshot")
    async def snapshot(session_id: str, handle: ForkControllerAccess = access_dependency):
        try:
            return await handle.snapshot_source(session_id)
        except Exception as error:
            answer = _answer(error)
            if answer is None and isinstance(error, ValueError):
                # A malformed id is refused exactly like an absent or foreign one.
                answer = HTTPException(status_code=403, detail=_DENIED)
            if answer is None:
                raise
            raise answer from None

    @router.post("/fork")
    async def fork(body: ForkSessionRequest, handle: ForkControllerAccess = access_dependency):
        return await _stream(handle.fork(_with_authenticated_actor(body, handle.subject)))

    @router.post("/resume")
    async def resume(
        body: ResumeRequest,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
        handle: ForkControllerAccess = access_dependency,
    ):
        request = _with_authenticated_actor(body, handle.subject)
        return await _stream(handle.resume(request, idempotency_key=idempotency_key))

    @router.get("/sessions", response_model=ListSessionsResponse)
    async def sessions(
        limit: Annotated[int, Query(ge=1, le=1000)] = 50,
        cursor: Annotated[str | None, Query(min_length=1, max_length=4096)] = None,
        status: SessionStatus | None = None,
        agent_name: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
        created_after: datetime | None = None,
        order_by: SessionOrder = SessionOrder.UPDATED_AT_DESC,
        handle: ForkControllerAccess = access_dependency,
    ):
        async def listed():
            return await handle.sessions(
                SessionQuery(
                    status=status,
                    agent_name=agent_name,
                    created_after=created_after,
                    limit=limit,
                    cursor=cursor,
                    include_total_count=True,
                    order_by=order_by,
                )
            )

        result = await _read(listed())
        return {
            "sessions": [_serialize_session_base(app, session) for session in result.sessions],
            "next_cursor": _serialize_session_cursor(app, result.next_cursor),
            "total_count": result.total_count,
        }

    @router.get("/sessions/{session_id}", response_model=ApiSessionDetail)
    async def session(session_id: str, handle: ForkControllerAccess = access_dependency):
        return _serialize_session_detail(app, await _read(handle.session(session_id)))

    @router.get("/sessions/{session_id}/events", response_model=ForkControllerSessionEventsResponse)
    async def session_events(
        session_id: str,
        after_sequence: Annotated[int | None, Query(ge=0, le=MAX_DURABLE_JSON_INTEGER)] = None,
        before_sequence: Annotated[int | None, Query(ge=1, le=MAX_DURABLE_JSON_INTEGER)] = None,
        order_by: EventOrder = EventOrder.SEQUENCE_ASC,
        limit: Annotated[int, Query(ge=1, le=FORK_CONTROLLER_EVENT_PAGE_MAX)] = 100,
        max_bytes: Annotated[
            int, Query(ge=1, le=FORK_CONTROLLER_READ_MAX_BYTES)
        ] = FORK_CONTROLLER_READ_DEFAULT_BYTES,
        handle: ForkControllerAccess = access_dependency,
    ):
        loaded = await _read(handle.session(session_id))

        async def queried():
            # Built inside the guarded read, so an invalid range is a 422, not a 500.
            return await handle._query_event_page(
                EventQuery(
                    session_id=loaded.id,
                    after_sequence=after_sequence,
                    before_sequence=before_sequence,
                    order_by=order_by,
                    limit=limit,
                ),
                exclude_forked_sessions=False,
                max_bytes=max_bytes,
            )

        page = await _read(queried())
        return {
            "session_id": app.project_session_id_for_exposure(loaded.id),
            **_event_page(
                app,
                handle,
                page,
                order_by=order_by,
                after_sequence=after_sequence,
                before_sequence=before_sequence,
                max_bytes=max_bytes,
            ),
        }

    async def query_events(
        body: ForkControllerEventQueryRequest, handle: ForkControllerAccess = access_dependency
    ):
        fields = body.model_dump(
            exclude={"exclude_forked_sessions", "max_bytes", "limit"}, exclude_defaults=True
        )

        async def queried():
            return await handle._query_event_page(
                EventQuery(**fields, limit=body.limit),
                exclude_forked_sessions=body.exclude_forked_sessions,
                max_bytes=body.max_bytes,
            )

        page = await _read(queried())
        return _event_page(
            app,
            handle,
            page,
            order_by=body.order_by,
            after_sequence=body.after_sequence,
            before_sequence=body.before_sequence,
            max_bytes=body.max_bytes,
        )

    router.add_api_route(
        "/events/query",
        query_events,
        methods=["POST"],
        response_model=ForkControllerEventsResponse,
        route_class_override=_BoundedEventQueryRoute,
    )

    async def query_supervision_events(
        body: SupervisionEventsRequest, handle: ForkControllerAccess = access_dependency
    ):
        async def paged():
            return await handle._supervision_page_with_anchors(
                _supervision_event_query_from_request(body)
            )

        page, anchors = await _read(paged())
        events = [
            {
                **_serialize_supervision_event(app, event, anchors[event.sequence]),
                **handle.supervision_correlation_ids(event),
            }
            for event in page.events
        ]
        response = ForkControllerSupervisionEventsResponse.model_validate(
            {"events": events, "next_cursor": page.next_cursor, "has_more": page.has_more}
        )
        # The store bounds the whole private page; correlation values add bytes,
        # so the whole published page, envelope included, is bounded again in
        # the exact form the route returns.
        if not json_utf8_size_within_limit(
            response.model_dump(mode="json", exclude_unset=True), body.max_bytes
        ):
            raise _too_large()
        return response

    router.add_api_route(
        "/supervision-events/query",
        query_supervision_events,
        methods=["POST"],
        response_model=ForkControllerSupervisionEventsResponse,
        # The serializer sets every control-plane field, so only correlation
        # fields a keyless host withholds are left unset and omitted.
        response_model_exclude_unset=True,
        route_class_override=_BoundedSupervisionEventsRoute,
    )

    return router


FORK_CONTROLLER_NAME_VARIABLE = "CAYU_FORK_CONTROLLER_NAME"
FORK_CONTROLLER_AGENTS_VARIABLE = "CAYU_FORK_CONTROLLER_AGENTS"
FORK_CONTROLLER_TOKEN_SHA256_VARIABLE = "CAYU_FORK_CONTROLLER_TOKEN_SHA256"
FORK_CONTROLLER_MODE_VARIABLE = "CAYU_FORK_CONTROLLER_MODE"
FORK_CONTROLLER_HOST_TOOLS_VARIABLE = "CAYU_FORK_CONTROLLER_HOST_TOOLS"
FORK_CONTROLLER_HOST_TOOL_RULE_VARIABLE = "CAYU_FORK_CONTROLLER_HOST_TOOL_RULE"
FORK_CONTROLLER_EXCLUDED_HOST_TOOLS_VARIABLE = "CAYU_FORK_CONTROLLER_EXCLUDED_HOST_TOOLS"
FORK_CONTROLLER_ALLOW_MODEL_RUNS_VARIABLE = "CAYU_FORK_CONTROLLER_ALLOW_MODEL_RUNS"
FORK_CONTROLLER_SIMULATE_HOST_TOOLS_VARIABLE = "CAYU_FORK_CONTROLLER_SIMULATE_HOST_TOOLS"
FORK_CONTROLLER_STAND_IN_TOOLS_VARIABLE = "CAYU_FORK_CONTROLLER_STAND_IN_TOOLS"
FORK_CONTROLLER_MAX_TOOL_CALLS_PER_FORK_VARIABLE = "CAYU_FORK_CONTROLLER_MAX_TOOL_CALLS_PER_FORK"
FORK_CONTROLLER_MAX_FORKS_VARIABLE = "CAYU_FORK_CONTROLLER_MAX_FORKS"
FORK_CONTROLLER_FORK_BUDGET_USD_VARIABLE = "CAYU_FORK_CONTROLLER_FORK_BUDGET_USD"
FORK_CONTROLLER_FORK_RESERVATION_INPUT_TOKENS_VARIABLE = (
    "CAYU_FORK_CONTROLLER_FORK_RESERVATION_INPUT_TOKENS"
)
FORK_CONTROLLER_FORK_RESERVATION_OUTPUT_TOKENS_VARIABLE = (
    "CAYU_FORK_CONTROLLER_FORK_RESERVATION_OUTPUT_TOKENS"
)
_FORK_BUDGET_VARIABLES = (
    FORK_CONTROLLER_FORK_BUDGET_USD_VARIABLE,
    FORK_CONTROLLER_FORK_RESERVATION_INPUT_TOKENS_VARIABLE,
    FORK_CONTROLLER_FORK_RESERVATION_OUTPUT_TOKENS_VARIABLE,
)
FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE = "CAYU_FORK_CONTROLLER_TOTAL_BUDGET_USD"
FORK_CONTROLLER_TOTAL_BUDGET_EPOCH_VARIABLE = "CAYU_FORK_CONTROLLER_TOTAL_BUDGET_EPOCH"
FORK_CONTROLLER_TOTAL_BUDGET_PERIOD_VARIABLE = "CAYU_FORK_CONTROLLER_TOTAL_BUDGET_PERIOD"
FORK_CONTROLLER_PRICE_BOOK_VARIABLE = "CAYU_FORK_CONTROLLER_PRICE_BOOK"
#: The variables ``fork_controller_from_environment`` reads, all reserved for it.
FORK_CONTROLLER_ENVIRONMENT_VARIABLES = (
    FORK_CONTROLLER_NAME_VARIABLE,
    FORK_CONTROLLER_AGENTS_VARIABLE,
    FORK_CONTROLLER_TOKEN_SHA256_VARIABLE,
    FORK_CONTROLLER_MODE_VARIABLE,
    FORK_CONTROLLER_HOST_TOOLS_VARIABLE,
    FORK_CONTROLLER_HOST_TOOL_RULE_VARIABLE,
    FORK_CONTROLLER_EXCLUDED_HOST_TOOLS_VARIABLE,
    FORK_CONTROLLER_ALLOW_MODEL_RUNS_VARIABLE,
    FORK_CONTROLLER_SIMULATE_HOST_TOOLS_VARIABLE,
    FORK_CONTROLLER_STAND_IN_TOOLS_VARIABLE,
    FORK_CONTROLLER_MAX_TOOL_CALLS_PER_FORK_VARIABLE,
    FORK_CONTROLLER_MAX_FORKS_VARIABLE,
    *_FORK_BUDGET_VARIABLES,
    FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE,
    FORK_CONTROLLER_TOTAL_BUDGET_EPOCH_VARIABLE,
    FORK_CONTROLLER_TOTAL_BUDGET_PERIOD_VARIABLE,
    FORK_CONTROLLER_PRICE_BOOK_VARIABLE,
)
#: A controller enrolled from the environment acts as ``fork-controller:<name>``.
ENVIRONMENT_FORK_CONTROLLER_SUBJECT_PREFIX = "fork-controller:"


@dataclass(frozen=True, slots=True, repr=False)
class EnvironmentForkController:
    """One controller and its bearer authentication, read from the environment."""

    controller: ForkController
    authenticate: ForkControllerBearerAuth

    def __repr__(self) -> str:
        return f"EnvironmentForkController(controller={self.controller.name!r})"


def _environment_names(raw: str, variable: str, *, allow_empty: bool) -> tuple[str, ...]:
    if not raw.strip():
        if allow_empty:
            return ()
        raise ValueError(f"{variable} must name at least one entry.")
    names = tuple(item.strip() for item in raw.split(","))
    if any(not name for name in names):
        raise ValueError(f"{variable} must be a comma-separated list without empty entries.")
    return names


def _environment_price_book(configured: Mapping[str, str]) -> PriceBook | None:
    """Load the caps' price book from its path, or nothing to keep the bundled book."""

    if FORK_CONTROLLER_PRICE_BOOK_VARIABLE not in configured:
        return None
    path = configured[FORK_CONTROLLER_PRICE_BOOK_VARIABLE].strip()
    if not path:
        raise ValueError(f"{FORK_CONTROLLER_PRICE_BOOK_VARIABLE} must be a path to a price book.")
    try:
        return load_price_book(path)
    except OSError as exc:
        raise ValueError(
            f"{FORK_CONTROLLER_PRICE_BOOK_VARIABLE} cannot be read: {exc.strerror or exc}."
        ) from None
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "the file"
        raise ValueError(
            f"{FORK_CONTROLLER_PRICE_BOOK_VARIABLE} is not a valid price book: "
            f"{where}: {first['msg']}."
        ) from None


_FORK_RESERVATION_VARIABLES = _FORK_BUDGET_VARIABLES[1:]
_CAP_AMOUNT_VARIABLES = (
    FORK_CONTROLLER_FORK_BUDGET_USD_VARIABLE,
    FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE,
)


def _require_a_cap_for_cap_variables(configured: Mapping[str, str]) -> None:
    """Refuse the reservation or price book when no cap is set, since nothing would use them.

    Without either amount the controller has no cap: its forks run uncapped by it.
    """

    if any(name in configured for name in _CAP_AMOUNT_VARIABLES):
        return
    for variable in (*_FORK_RESERVATION_VARIABLES, FORK_CONTROLLER_PRICE_BOOK_VARIABLE):
        if variable in configured:
            raise ValueError(
                f"{variable} needs {FORK_CONTROLLER_FORK_BUDGET_USD_VARIABLE} or "
                f"{FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE}, a cap for it to apply to."
            )


def _environment_reservation_tokens(configured: Mapping[str, str]) -> tuple[int, int]:
    """Read the reservation: the most input and output tokens one model step of a fork may use.

    It belongs to the step, not to one cap, so the per-fork cap and the total share it.
    """

    tokens: list[int] = []
    for variable in _FORK_RESERVATION_VARIABLES:
        raw = configured[variable].strip()
        if not raw.isdigit():
            raise ValueError(f"{variable} must be a whole number of tokens.")
        tokens.append(int(raw))
    return tokens[0], tokens[1]


def _environment_fork_budget_limit(
    configured: Mapping[str, str], pricing: PriceBook | None
) -> BudgetLimit | None:
    """Build the per-fork cap from its three variables, or nothing without its amount."""

    if FORK_CONTROLLER_FORK_BUDGET_USD_VARIABLE not in configured:
        return None
    present = [name for name in _FORK_BUDGET_VARIABLES if name in configured]
    if len(present) != len(_FORK_BUDGET_VARIABLES):
        raise ValueError("The per-fork cap needs all of " + ", ".join(_FORK_BUDGET_VARIABLES) + ".")
    tokens = _environment_reservation_tokens(configured)
    try:
        return BudgetLimit.usd(
            configured[FORK_CONTROLLER_FORK_BUDGET_USD_VARIABLE].strip(),
            pricing=pricing,
            reservation=BudgetReservation(max_input_tokens=tokens[0], max_output_tokens=tokens[1]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"The per-fork cap is invalid: {exc}") from None


def _environment_total_budget_limit(
    configured: Mapping[str, str],
    fork_budget_limit: BudgetLimit | None,
    pricing: PriceBook | None = None,
) -> BudgetLimit | None:
    """Build the controller total from its variable, sharing the per-fork cap's reservation.

    It shares the per-fork cap's price book too, so both caps price a model alike.
    Without a per-fork cap it reads the same reservation variables and price book itself.
    """

    if FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE not in configured:
        return None
    if fork_budget_limit is None and any(
        name not in configured for name in _FORK_RESERVATION_VARIABLES
    ):
        raise ValueError(
            f"{FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE} without a per-fork cap needs "
            + " and ".join(_FORK_RESERVATION_VARIABLES)
            + ", the most tokens one model step may use, which the total reserves."
        )
    try:
        if fork_budget_limit is not None:
            pricing, reservation = fork_budget_limit.pricing, fork_budget_limit.reservation
        else:
            tokens = _environment_reservation_tokens(configured)
            reservation = BudgetReservation(max_input_tokens=tokens[0], max_output_tokens=tokens[1])
        return BudgetLimit.usd(
            configured[FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE].strip(),
            pricing=pricing,
            reservation=reservation,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"The controller total is invalid: {exc}") from None


def _monthly_period(configured: Mapping[str, str]) -> Literal["month"] | None:
    raw = configured.get(FORK_CONTROLLER_TOTAL_BUDGET_PERIOD_VARIABLE)
    if raw is None:
        return None
    if raw.strip() != "month":
        raise ValueError(f"{FORK_CONTROLLER_TOTAL_BUDGET_PERIOD_VARIABLE} must be 'month'.")
    return "month"


def _environment_total_budget_epoch(configured: Mapping[str, str]) -> str | None:
    """Read the total's epoch, which names the ledger the total charges."""

    if FORK_CONTROLLER_TOTAL_BUDGET_EPOCH_VARIABLE not in configured:
        return None
    if FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE not in configured:
        raise ValueError(
            f"{FORK_CONTROLLER_TOTAL_BUDGET_EPOCH_VARIABLE} needs "
            f"{FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE}, the total whose ledger it names."
        )
    return configured[FORK_CONTROLLER_TOTAL_BUDGET_EPOCH_VARIABLE].strip()


def _environment_limit(configured: Mapping[str, str], variable: str) -> int | None:
    """Read one optional whole-number limit; unset or empty is no limit."""

    raw = configured.get(variable, "").strip()
    if not raw:
        return None
    if not raw.isascii() or not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{variable} must be a whole number of at least 1, or unset for no limit.")
    return int(raw)


def fork_controller_from_environment(
    environ: Mapping[str, str] | None = None,
) -> EnvironmentForkController | None:
    """Read one fork controller from the reserved ``CAYU_FORK_CONTROLLER_*`` variables.

    Returns ``None`` when none of them is set. ``CAYU_FORK_CONTROLLER_NAME``,
    ``CAYU_FORK_CONTROLLER_AGENTS`` (comma-separated) and
    ``CAYU_FORK_CONTROLLER_TOKEN_SHA256`` (comma-separated lowercase hex
    SHA-256 digests of the bearer tokens) are required. ``_MODE`` (``observe``),
    ``_HOST_TOOLS`` (comma-separated, default none), ``_HOST_TOOL_RULE``
    (``effect_free_without_approval``; unset or empty is no rule),
    ``_EXCLUDED_HOST_TOOLS`` (comma-separated names the rule never admits; it
    needs the rule), ``_SIMULATE_HOST_TOOLS`` (``true`` or ``false``, default
    ``false``: forks may hold the agent's other tools as simulated),
    ``_STAND_IN_TOOLS`` (comma-separated simulated tools whose stand-in the host
    trusts to answer; needs ``_SIMULATE_HOST_TOOLS=true``),
    ``_MAX_TOOL_CALLS_PER_FORK`` (a whole number of at least 1; unset or empty
    is no limit), ``_MAX_FORKS`` (the same, for how many forks may exist) and
    ``_ALLOW_MODEL_RUNS`` (``true`` or ``false``, default ``false``) are optional. ``_ALLOW_MODEL_RUNS=true``
    sets no cap of its own: without a cap the controller's forks run uncapped by it.
    The per-fork cap is ``_FORK_BUDGET_USD`` with the reservation's
    ``_FORK_RESERVATION_INPUT_TOKENS`` and ``_FORK_RESERVATION_OUTPUT_TOKENS``.
    The caps are priced with Cayu's bundled price book, or with the book at the
    path ``_PRICE_BOOK`` names (a JSON file ``load_price_book`` reads, such as
    one ``dump_price_book`` wrote), which needs a cap. Without
    ``_PRICE_BOOK``, ``environment_fork_controller_router`` adds the live
    prices of any Cayu Gateway the controller's agents run on. A model the
    book does not price, under its provider's billing name or registered name,
    stops the fork, and the enrollment reports its agent ``model_unpriced``.
    ``_TOTAL_BUDGET_USD`` optionally caps what all of the controller's forks
    spend together; with the per-fork cap it shares its reservation and
    price book, and without one it needs the two reservation variables itself.
    The reservation or price book without either amount is refused. ``_TOTAL_BUDGET_EPOCH`` optionally names the period the total
    is for: each epoch charges its own ledger, so a new epoch starts the total
    from nothing. It needs ``_TOTAL_BUDGET_USD``. The controller acts
    as subject ``fork-controller:<name>``. Any malformed or partial
    configuration raises, and errors never include digests. ``environ``
    replaces ``os.environ``.
    """

    source: Mapping[str, str] = os.environ if environ is None else environ
    configured = {
        name: source[name] for name in FORK_CONTROLLER_ENVIRONMENT_VARIABLES if name in source
    }
    if not configured:
        return None
    name = configured.get(FORK_CONTROLLER_NAME_VARIABLE, "").strip()
    if not name:
        raise ValueError(
            f"{FORK_CONTROLLER_NAME_VARIABLE} must be set when any CAYU_FORK_CONTROLLER_* "
            "enrollment variable is set."
        )
    for required in (FORK_CONTROLLER_AGENTS_VARIABLE, FORK_CONTROLLER_TOKEN_SHA256_VARIABLE):
        if required not in configured:
            raise ValueError(f"{required} must be set to enroll a fork controller.")
    agents = _environment_names(
        configured[FORK_CONTROLLER_AGENTS_VARIABLE],
        FORK_CONTROLLER_AGENTS_VARIABLE,
        allow_empty=False,
    )
    host_tools = _environment_names(
        configured.get(FORK_CONTROLLER_HOST_TOOLS_VARIABLE, ""),
        FORK_CONTROLLER_HOST_TOOLS_VARIABLE,
        allow_empty=True,
    )
    stand_in_tools = _environment_names(
        configured.get(FORK_CONTROLLER_STAND_IN_TOOLS_VARIABLE, ""),
        FORK_CONTROLLER_STAND_IN_TOOLS_VARIABLE,
        allow_empty=True,
    )
    excluded_host_tools = _environment_names(
        configured.get(FORK_CONTROLLER_EXCLUDED_HOST_TOOLS_VARIABLE, ""),
        FORK_CONTROLLER_EXCLUDED_HOST_TOOLS_VARIABLE,
        allow_empty=True,
    )
    host_tool_rule = configured.get(FORK_CONTROLLER_HOST_TOOL_RULE_VARIABLE, "").strip() or None
    if host_tool_rule is not None and host_tool_rule not in {
        item.value for item in ForkHostToolRule
    }:
        raise ValueError(
            f"{FORK_CONTROLLER_HOST_TOOL_RULE_VARIABLE} must be "
            + " or ".join(repr(item.value) for item in ForkHostToolRule)
            + "."
        )
    allow_model_runs = configured.get(FORK_CONTROLLER_ALLOW_MODEL_RUNS_VARIABLE, "false")
    if allow_model_runs not in {"true", "false"}:
        raise ValueError(f"{FORK_CONTROLLER_ALLOW_MODEL_RUNS_VARIABLE} must be true or false.")
    simulate_host_tools = configured.get(FORK_CONTROLLER_SIMULATE_HOST_TOOLS_VARIABLE, "false")
    if simulate_host_tools not in {"true", "false"}:
        raise ValueError(f"{FORK_CONTROLLER_SIMULATE_HOST_TOOLS_VARIABLE} must be true or false.")
    mode = configured.get(FORK_CONTROLLER_MODE_VARIABLE, ForkControllerMode.OBSERVE.value)
    if mode not in {item.value for item in ForkControllerMode}:
        raise ValueError(f"{FORK_CONTROLLER_MODE_VARIABLE} must be 'observe'.")
    try:
        _require_a_cap_for_cap_variables(configured)
        cap_pricing = _environment_price_book(configured)
        fork_budget_limit = _environment_fork_budget_limit(configured, cap_pricing)
        controller = ForkController(
            name=name,
            subjects=(ENVIRONMENT_FORK_CONTROLLER_SUBJECT_PREFIX + name,),
            agents=agents,
            host_tools=host_tools,
            host_tool_rule=None if host_tool_rule is None else ForkHostToolRule(host_tool_rule),
            excluded_host_tools=excluded_host_tools,
            mode=ForkControllerMode(mode),
            allow_model_runs=allow_model_runs == "true",
            simulate_host_tools=simulate_host_tools == "true",
            stand_in_tools=stand_in_tools,
            max_tool_calls_per_fork=_environment_limit(
                configured, FORK_CONTROLLER_MAX_TOOL_CALLS_PER_FORK_VARIABLE
            ),
            max_forks=_environment_limit(configured, FORK_CONTROLLER_MAX_FORKS_VARIABLE),
            fork_budget_limit=fork_budget_limit,
            total_budget_limit=_environment_total_budget_limit(
                configured, fork_budget_limit, cap_pricing
            ),
            total_budget_epoch=_environment_total_budget_epoch(configured),
            total_budget_period=_monthly_period(configured),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"The CAYU_FORK_CONTROLLER_* enrollment is invalid: {exc}") from None
    raw_digests = configured[FORK_CONTROLLER_TOKEN_SHA256_VARIABLE]
    # Digests are split without echoing them; each is validated by position only.
    digests = [item.strip() for item in raw_digests.split(",")] if raw_digests.strip() else []
    if len(digests) != len(set(digests)):
        raise AuthConfigurationError(f"{FORK_CONTROLLER_TOKEN_SHA256_VARIABLE} repeats a digest.")
    subject = controller.subjects[0]
    try:
        authenticate = ForkControllerBearerAuth.from_token_digests(dict.fromkeys(digests, subject))
    except AuthConfigurationError as exc:
        raise AuthConfigurationError(f"{FORK_CONTROLLER_TOKEN_SHA256_VARIABLE}: {exc}") from None
    return EnvironmentForkController(controller=controller, authenticate=authenticate)


def _environment_gateway_cap_pricing(
    app: CayuApp, controller: ForkController
) -> ForkCapPricing | None:
    """Price the controller's caps from every Cayu Gateway provider the app registers.

    Every registered Gateway counts, not only the ones the agents' current
    models resolve to: a fork keeps the provider and model it started with, so
    after a model slot moves an agent off the Gateway, or after a restart under a
    new binding, the forks already on the Gateway still need its prices. The
    providers are listed each time the caps are priced, so one registered later,
    or a slot read after the router is built, counts from then on. A Gateway
    once seen is never dropped; a Gateway registered again under the same name
    replaces the one it replaced. Without any Gateway the caps keep their own book.
    """

    # Both caps read from the environment share one price book, so either one gives it.
    limit = controller.fork_budget_limit
    if limit is None:
        limit = controller.total_budget_limit
    if limit is None:
        return None
    base = limit.pricing
    # Each Gateway's catalog reader by provider name, kept with the provider it reads.
    known: dict[str, tuple[GatewayProvider, GatewayPrices]] = {}
    hooks: dict[tuple[tuple[str, int], ...], ForkCapPricing] = {}

    async def pricing() -> PriceBook:
        for name in app.list_providers():
            try:
                provider = app.get_provider(name)
            except (LookupError, RuntimeError, ValueError):
                continue
            if not isinstance(provider, GatewayProvider):
                continue
            seen = known.get(name)
            if seen is None or seen[0] is not provider:
                known[name] = (provider, GatewayPrices(provider))
        if not known:
            return base
        key = tuple((name, id(known[name][0])) for name in sorted(known))
        hook = hooks.get(key)
        if hook is None:
            hook = gateway_fork_cap_pricing((known[name][1] for name in sorted(known)), base=base)
            hooks.clear()
            hooks[key] = hook
        return await hook()

    return pricing


def environment_fork_controller_router(
    app: CayuApp,
    *,
    prefix: str = "/fork-controller",
    environ: Mapping[str, str] | None = None,
) -> APIRouter | None:
    """Enroll the environment's fork controller on ``app`` and return its router.

    Returns ``None`` when the environment names no controller. The application's
    agents must already be registered. When the controller has caps and no
    ``CAYU_FORK_CONTROLLER_PRICE_BOOK``, the caps are priced from the catalog of
    every Cayu Gateway provider the app registers as it refreshes
    (``gateway_fork_cap_pricing``), added to the bundled book. The providers are
    listed each time the caps are priced, so forks keep their Gateway's prices
    after a model slot moves an agent elsewhere. Calling
    it again with the same configuration reuses the enrollment; a controller
    enrolled in code under the same name with a different enrollment is a conflict.
    """

    configured = fork_controller_from_environment(environ)
    if configured is None:
        return None
    controller = configured.controller
    try:
        existing = app._agent_registry.fork_controller(controller.name)
    except KeyError:
        existing = None
    if existing is None:
        source: Mapping[str, str] = os.environ if environ is None else environ
        cap_pricing = None
        if FORK_CONTROLLER_PRICE_BOOK_VARIABLE not in source:
            cap_pricing = _environment_gateway_cap_pricing(app, controller)
        try:
            app.enroll_fork_controller(controller, cap_pricing=cap_pricing)
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"The fork controller named by {FORK_CONTROLLER_NAME_VARIABLE} cannot be "
                f"enrolled: {exc}"
            ) from None
    elif existing != controller:
        raise ValueError(
            f"{FORK_CONTROLLER_NAME_VARIABLE} names a fork controller the application already "
            "enrolled differently."
        )
    return create_fork_controller_router(app, authenticate=configured.authenticate, prefix=prefix)


__all__ = [
    "ENVIRONMENT_FORK_CONTROLLER_SUBJECT_PREFIX",
    "FORK_CONTROLLER_AGENTS_VARIABLE",
    "FORK_CONTROLLER_ALLOW_MODEL_RUNS_VARIABLE",
    "FORK_CONTROLLER_ENVIRONMENT_VARIABLES",
    "FORK_CONTROLLER_EXCLUDED_HOST_TOOLS_VARIABLE",
    "FORK_CONTROLLER_FORK_BUDGET_USD_VARIABLE",
    "FORK_CONTROLLER_FORK_RESERVATION_INPUT_TOKENS_VARIABLE",
    "FORK_CONTROLLER_FORK_RESERVATION_OUTPUT_TOKENS_VARIABLE",
    "FORK_CONTROLLER_HOST_TOOLS_VARIABLE",
    "FORK_CONTROLLER_HOST_TOOL_RULE_VARIABLE",
    "FORK_CONTROLLER_MAX_FORKS_VARIABLE",
    "FORK_CONTROLLER_MAX_TOOL_CALLS_PER_FORK_VARIABLE",
    "FORK_CONTROLLER_MODE_VARIABLE",
    "FORK_CONTROLLER_NAME_VARIABLE",
    "FORK_CONTROLLER_PRICE_BOOK_VARIABLE",
    "FORK_CONTROLLER_SIMULATE_HOST_TOOLS_VARIABLE",
    "FORK_CONTROLLER_STAND_IN_TOOLS_VARIABLE",
    "FORK_CONTROLLER_TOKENS_VARIABLE",
    "FORK_CONTROLLER_TOKEN_SHA256_VARIABLE",
    "FORK_CONTROLLER_TOTAL_BUDGET_EPOCH_VARIABLE",
    "FORK_CONTROLLER_TOTAL_BUDGET_USD_VARIABLE",
    "EnvironmentForkController",
    "ForkControllerBearerAuth",
    "ForkControllerEventQueryRequest",
    "ForkControllerEventsResponse",
    "ForkControllerSessionEventsResponse",
    "ForkControllerSupervisionEvent",
    "ForkControllerSupervisionEventsResponse",
    "create_fork_controller_router",
    "environment_fork_controller_router",
    "fork_controller_from_environment",
]
