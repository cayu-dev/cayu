"""API routes for the cayu server."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import inspect
import logging
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from math import isfinite
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar, cast
from unicodedata import category as unicode_category
from urllib.parse import quote
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.params import Body
from fastapi.responses import JSONResponse, Response
from fastapi.utils import create_model_field
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from sse_starlette.event import ServerSentEvent

from cayu.session_metadata import MAX_SESSION_TITLE_LENGTH, validate_title

if TYPE_CHECKING:
    from fastapi.routing import APIRoute
    from starlette.types import Receive, Scope, Send

from cayu import _application_accounting as accounting
from cayu._event_schema import private_event_linkage_value
from cayu._exception_groups import exception_tree_contains
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    compact_json_utf8_size,
    copy_durable_json_object,
    copy_json_value,
    copy_label_map,
    json_utf8_size_within_limit,
    require_clean_nonblank,
    require_durable_json_text,
    require_unicode_scalar_text,
    revalidate_model_input,
)
from cayu.approvals.review import (
    HumanReviewConflict,
    HumanReviewContext,
    HumanReviewDenied,
    HumanReviewLongFieldView,
    HumanReviewReference,
    HumanReviewView,
)
from cayu.approvals.tools import (
    ResolutionActor,
    ResolutionActorSource,
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import UserInputRecoveryRequest, UserInputResponse
from cayu.artifacts._scan import ArtifactScanFilter
from cayu.artifacts.base import (
    ArtifactScope,
    ArtifactStore,
    ArtifactStoreUnavailableError,
    InvalidArtifactIdError,
    copy_artifact_read_result,
)
from cayu.budgets.aggregates import (
    UsageRollupInconsistent,
    UsageRollupResultTooLarge,
    UsageRollupStoreResult,
    UsageSessionAggregateBreakdown,
    usage_session_display,
)
from cayu.budgets.base import BudgetLimit, copy_request_budget_limits
from cayu.budgets.pricing import (
    CausalBudgetCostSummary,
    PriceBook,
    SessionCostSummary,
)
from cayu.budgets.run_limits import RunLimits
from cayu.budgets.usage import (
    CausalBudgetUsageSummary,
    SessionUsageSummary,
)
from cayu.budgets.usage_costs import build_usage_cost_report
from cayu.configuration import DEFAULT_MAX_STEPS, MAX_STEPS
from cayu.context.structured_output import StructuredOutputSpec
from cayu.context.thinking import ThinkingConfig
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.evals.corpus import pricing_profile_identity
from cayu.evals.execution import evaluation_target_identity
from cayu.evals.memory_reporting import (
    MEMORY_EXPERIMENT_REPORT_MAX_BYTES,
    MemoryExperimentReportRequest,
)
from cayu.events import (
    Event,
    EventType,
    event_durable_sequence,
    event_id_is_runtime_generated,
    event_with_runtime_payload_authority,
)
from cayu.exceptions import TerminalEventPublicationUncertain
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
)
from cayu.knowledge.activation_contracts import KnowledgeActivationConflict, KnowledgeReviewApproval
from cayu.knowledge.evidence_confidence import lowered_from
from cayu.knowledge.records import (
    MAX_KNOWLEDGE_ACTIVATION_IDENTITY_BYTES,
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeStatus,
    KnowledgeVisibility,
)
from cayu.knowledge.search import KnowledgeListItem, encode_knowledge_list_cursor
from cayu.messages import Message, MessageRole, _inspect_message_part
from cayu.project_control_plane import ResolvedProjectControlPlaneContext
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._binding_cleanup import is_containable_cleanup_error
from cayu.runtime._event_projection import (
    PUBLIC_EVENT_ID_PREFIX,
    public_event_id,
    public_event_linkage_id,
    public_event_sequence,
)
from cayu.runtime._model_stage_inspection import ActiveModelStageInspection, inspect_model_stage
from cayu.runtime._session_drives import drive_session, observe_drive_cancellation
from cayu.runtime._usage_accounting import UsageAccountingSnapshot
from cayu.runtime.human_attention import (
    AttentionKind,
    AttentionReason,
    HumanAttentionObservation,
    HumanAttentionReference,
)
from cayu.runtime.loop_policies import LoopPolicy, validate_loop_policies
from cayu.runtime.provider_operations import (
    ProviderOperationResolutionAction,
    ProviderOperationResolutionRequest,
    copy_provider_operation_resolution_metadata,
    inspect_provider_operation,
)
from cayu.runtime.public_authority import PublicSessionAliasNotFound
from cayu.runtime.request_costs import (
    DEFAULT_REQUEST_COST_WINDOW_SECONDS,
    MAX_REQUEST_COST_WINDOW_SECONDS,
    RequestCostSummary,
    disabled_request_cost_summary,
)
from cayu.runtime.system_diagnostics import DeploymentKind, resolve_deployment_kind
from cayu.runtime.tool_completion import ToolCompletionPolicy
from cayu.server._app_info_routes import register_app_info_routes
from cayu.server._artifact_index_reads import ArtifactIndexReads, query_indexed_artifacts
from cayu.server._artifact_query import (
    ArtifactOrder,
    artifact_search_available,
    list_store_artifacts,
    query_artifacts,
)
from cayu.server._browser_client import (
    BROWSER_CLIENT_MODULE,
    BROWSER_CLIENT_TYPES,
    browser_client_url,
)
from cayu.server._budget_routes import register_budget_routes
from cayu.server._capabilities import inspect_control_plane_capabilities
from cayu.server._captured_evaluation_routes import (
    register_captured_evaluation_launch_routes,
    register_captured_evaluation_routes,
)
from cayu.server._corpus_routes import (
    register_corpus_launch_routes,
    register_corpus_management_routes,
)
from cayu.server._data_volume_routes import register_data_volume_routes
from cayu.server._diagnostics import SystemDiagnosticsSnapshot, inspect_system_diagnostics
from cayu.server._environment_details import artifact_storage_kind, environment_activity_details
from cayu.server._eval_addition_routes import register_eval_addition_routes
from cayu.server._eval_report_routes import reporting_router
from cayu.server._eval_view_routes import register_eval_view_routes
from cayu.server._evaluation_promotion_routes import register_evaluation_promotion_routes
from cayu.server._evaluation_result_routes import register_evaluation_result_routes
from cayu.server._evaluation_run_routes import register_evaluation_run_routes
from cayu.server._event_side_effect_health import EventSideEffectHealthResponse
from cayu.server._event_stream import EventSourceResponse
from cayu.server._fork_workspace_routes import register_fork_workspace_routes
from cayu.server._heavy_reads import HeavyReadLimiter
from cayu.server._http_json import (
    _PREPARSED_PRIVATE_JSON_SCOPE_KEY,
    _parse_json_without_duplicate_keys,
    _PreparsedPrivateJsonBody,
)
from cayu.server._inbox_access import InboxAccessGate
from cayu.server._inbox_cursor import InboxCursorSeal, share_inbox_cursor_seal
from cayu.server._inbox_merges import listed_total
from cayu.server._inbox_reliance import conflict_detail, with_approver_access
from cayu.server._inbox_routes import register_inbox_routes
from cayu.server._judge_calibration_routes import register_judge_calibration_routes
from cayu.server._kept_knowledge import (
    KNOWLEDGE_REVIEWER_VERSION,
    drop_proposal,
    register_kept_knowledge,
    settle_kept_correction,
)
from cayu.server._knowledge_additions import register_knowledge_addition
from cayu.server._knowledge_list_text import TEXT_QUERY, pending_rows, text_page_limit
from cayu.server._knowledge_routes import register_knowledge_routes
from cayu.server._memory_report_routes import register_memory_report_routes
from cayu.server._model_check_routes import register_model_check_route
from cayu.server._provider_setup_errors import provider_setup_http_error
from cayu.server._request_timing import RequestTimingRecorder
from cayu.server._request_validation import invalid_parameters_detail
from cayu.server._runtime_timing_routes import register_runtime_timing_route
from cayu.server._scenario_routes import (
    register_scenario_authoring_routes,
    register_scenario_launch_routes,
)
from cayu.server._session_call_routes import (
    register_session_call_routes,
    register_session_forks_route,
    register_session_rollup_route,
)
from cayu.server._session_chain import register_session_chain
from cayu.server._session_events import (
    REPLAY_ACTIVE_SESSION_STATUSES as _REPLAY_ACTIVE_SESSION_STATUSES,
)
from cayu.server._session_events import (
    REPLAY_POLL_INTERVAL_MIN_S as _REPLAY_POLL_INTERVAL_MIN_S,
)
from cayu.server._session_events import (
    next_replay_poll_interval as _next_replay_poll_interval,
)
from cayu.server._session_events import register_session_events
from cayu.server._session_ids import resolve_public_session_ids
from cayu.server._session_overview import (
    SessionOverviewService,
    overview_http_error,
    register_session_overview_counts,
)
from cayu.server._session_overview_query import SessionOverviewSelection
from cayu.server._session_rollover_body import RollOverSessionBody
from cayu.server._session_trace import register_session_trace
from cayu.server._shared_allocation_routes import register_shared_allocation_routes
from cayu.server._suite_authoring_routes import register_suite_authoring_routes
from cayu.server._suite_launch_routes import register_suite_launch_routes
from cayu.server._task_catalog_routes import register_task_catalog_routes
from cayu.server._task_controls_routes import register_task_controls_routes
from cayu.server._task_failure_scrub_routes import register_task_failure_scrub_routes
from cayu.server._task_index import (
    parse_task_value_filters,
    read_task_index,
    read_tasks_by_ids,
)
from cayu.server._task_latest_routes import register_task_latest_route
from cayu.server._task_series_routes import register_task_series_routes
from cayu.server._task_waits import with_waits_for
from cayu.server._transcript_parts import (
    MIN_PART_BYTES,
    TRANSCRIPT_DESCRIPTION,
    add_outcomes,
    register_transcript_message,
    truncate_message_parts,
)
from cayu.server._usage_recompute_routes import read_usage_rollup, register_usage_recompute_route
from cayu.server.auth import (
    AuthContext,
    AuthDependency,
    _resolution_actor_claims,
    server_auth_dependency,
)
from cayu.server.config import EvalsConfig, EvaluationPromotionConfig, normalize_api_path
from cayu.server.contracts import (
    AGGREGATE_ENDPOINT_RESPONSES,
    ARTIFACT_CONTENT_ENDPOINT_RESPONSES,
    ARTIFACT_ENDPOINT_ERROR_RESPONSES,
    BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    CAUSAL_BUDGET_SUMMARY_ENDPOINT_RESPONSES,
    HUMAN_ATTENTION_ENDPOINT_RESPONSES,
    KNOWLEDGE_DATE_ERRORS,
    MAX_CAPTURED_EVALUATION_REQUEST_BYTES,
    MAX_CONTROL_PLANE_METADATA_BYTES,
    MAX_CONTROL_PLANE_METADATA_MEMBERS,
    MAX_CONTROL_PLANE_METADATA_NESTING,
    MAX_CONTROL_PLANE_PROMPT_BYTES,
    MAX_CONTROL_PLANE_REQUEST_BYTES,
    MAX_EVALS_REQUEST_BYTES,
    MAX_EVALUATION_PROMOTION_REQUEST_BYTES,
    MAX_SESSION_TOPOLOGY_REQUEST_BYTES,
    MAX_SUPERVISION_EVENTS_REQUEST_BYTES,
    MAX_SYSTEM_ARTIFACT_STORE_REGISTRATIONS,
    MAX_USAGE_ROLLUP_REQUEST_BYTES,
    MAX_USAGE_ROLLUP_RESULT_BYTES,
    PENDING_ACTION_ENDPOINT_RESPONSES,
    RUN_ENDPOINT_RESPONSES,
    SERVER_API_PREFIX,
    SESSION_FOLLOW_ENDPOINT_RESPONSES,
    SESSION_FOLLOW_PATH,
    SESSION_FOLLOW_RETRY_AFTER_SECONDS,
    SESSION_STATE_ENDPOINT_RESPONSES,
    SESSION_TOPOLOGY_ENDPOINT_RESPONSES,
    STREAMING_ENDPOINT_RESPONSES,
    SUPERVISION_EVENTS_ENDPOINT_RESPONSES,
    TOOL_DISCOVERY_VIEW_ENDPOINT_RESPONSES,
    USAGE_ROLLUP_ENDPOINT_RESPONSES,
    AccountingContract,
    AgentsResponse,
    ApiErrorResponse,
    ApiInteractionSummary,
    ApiReviewedKnowledgeEntry,
    ApiSession,
    ApiSessionCloseResult,
    ApiSessionDetail,
    ApiTaskDetail,
    ApiTaskIndex,
    ApiTaskListItem,
    ApiTaskScheduleEvent,
    ApiTaskScheduleReceipt,
    ArtifactReadResponse,
    ArtifactsResponse,
    BrowserClientContract,
    CausalBudgetSummaryResponse,
    ClientGenerationContract,
    EnvironmentsResponse,
    HealthResponse,
    KnowledgeReviewDecisionRequest,
    ListSessionInteractionsResponse,
    ListSessionsResponse,
    OperationalSnapshotRequest,
    OperationalSnapshotResponse,
    PendingActionsResponse,
    PendingKnowledgeListResponse,
    RoleForbiddenDetail,
    RoleForbiddenResponse,
    ServerContractResponse,
    SessionCostEndpointContract,
    SessionFollowContract,
    SessionsSummaryResponse,
    SessionStateResponse,
    SessionSummaryResponse,
    SessionTopologyRequest,
    SessionTopologyResponse,
    SessionTranscriptResponse,
    SessionUsageEndpointContract,
    SseContract,
    SupervisionEventsRequest,
    SupervisionEventsResponse,
    SystemDiagnosticsResponse,
    UsageBreakdownItem,
    UsageRollupRequest,
    UsageRollupResponse,
)
from cayu.server.contracts import PendingActionKind as ApiPendingActionKind
from cayu.server.etag import if_none_match_matches, tagged_json
from cayu.server.eval_report_auth import EvalReportingAccess
from cayu.server.evals_registry import (
    EvalTargetRegistry,
    declared_eval_target_registrations,
    generated_eval_target_registry,
    resolved_evals_runtime,
)
from cayu.server.evals_worker import EvalRunCoordinator
from cayu.server.inbox import InboxAccess, InboxItemKind, KnowledgeSeen
from cayu.server.project_routes import register_project_routes
from cayu.server.proxy_identity import ControlPlaneRoles, _bind_routes, _ControlPlaneRoute
from cayu.server.sse import (
    SSE_ERROR_TEXT_MAX_BYTES,
    SSE_OBSERVER_MAX_BYTES,
    SSE_OBSERVER_MAX_FRAMES,
    SSE_REPLAY_PAGE_EVENTS,
    SSE_REPLAY_START_MARKER_FORMAT,
    SSE_SEND_TIMEOUT_SECONDS,
    SSE_SESSION_FOLLOW_HEARTBEAT_COMMENT,
    SseErrorCode,
    SseErrorKind,
    SseEventFrameTooLargeError,
    SseObserverLaggedError,
    error_to_sse_message,
    event_to_sse_message,
    parse_last_event_id,
    session_follow_end_message,
    sse_message_data_bytes,
)
from cayu.sessions._call_inspection import redact_inspection_value
from cayu.sessions._execution_profile_checkpoint import (
    SessionExecutionProfiles,
    session_execution_profiles,
)
from cayu.sessions._foreground_child_checkpoint import MAX_FOREGROUND_CHAIN_DEPTH
from cayu.sessions._label_filter_syntax import parse_label_filters, parse_label_selectors
from cayu.sessions._model_failover import ModelFailoverPolicy, ModelTarget
from cayu.sessions._rollup import SessionRollupQuery
from cayu.sessions._run_identity import RUN_LINEAGE_METADATA_KEY
from cayu.sessions._supervision_projection import supervision_page_with_anchors
from cayu.sessions.bulk_deletion import (
    MAX_BULK_SESSION_DELETIONS,
    SessionBulkDeletion,
    delete_sessions,
)
from cayu.sessions.checkpoints import CheckpointCompatibilityError
from cayu.sessions.event_delivery import PersistedEventSideEffectPage, PersistedEventSideEffectQuery
from cayu.sessions.event_delivery import Status as EventSideEffectStatus
from cayu.sessions.event_delivery import cursor_key as event_side_effect_cursor_key
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import (
    INTERACTION_LIFECYCLE_EVENT_TYPES,
    INTERACTION_TERMINAL_EVENT_TYPES,
    InteractionSummaryEvidence,
)
from cayu.sessions.invocation import (
    InvocationOrigin,
    InvocationOriginTrust,
    SessionExecutionSource,
    TaskExecutionSource,
)
from cayu.sessions.messaging import (
    SESSION_MESSAGE_CONTENT_MAX_BYTES,
    EnqueueSessionMessageRequest,
    SessionMessageAccessContext,
    SessionMessageAccessDenied,
    SessionMessageActionRequest,
    SessionMessageActionResult,
    SessionMessageConditions,
    SessionMessageConflict,
    SessionMessageCursor,
    SessionMessageDeliveryMode,
    SessionMessageInspection,
    SessionMessageQuery,
    SessionMessageSource,
)
from cayu.sessions.overview import SessionOverviewStatus, SessionOverviewUnavailable
from cayu.sessions.pending_action_contracts import (
    PendingActionListResult,
    PendingActionQuery,
    PendingActionRecord,
    PendingActionResultTooLarge,
    _PendingActionSourceLinkage,
)
from cayu.sessions.queries import (
    LabelSelectorRequirement,
    SessionDebugState,
    SessionListResult,
    SessionOrder,
    SessionQuery,
    decode_session_cursor,
)
from cayu.sessions.records import (
    RUNTIME_BUILD_PROVENANCE_METADATA_KEY,
    EventRecord,
    PendingActionKind,
    PendingActionSession,
    Session,
    SessionStatus,
)
from cayu.sessions.recovery import StartupRecoveryResult
from cayu.sessions.requests import (
    COMPACTION_INSTRUCTIONS_MAX_CHARS,
    CompactSessionRequest,
    InterruptSessionRequest,
    ResumeRequest,
    RunRequest,
    _with_runtime_resume_transport_metadata,
    run_request_with_runtime_generated_authority,
    run_request_with_runtime_invocation,
)
from cayu.sessions.rollover import SessionRollover
from cayu.sessions.store import SessionStore
from cayu.sessions.summaries import SessionOutcome
from cayu.sessions.supervision_events import (
    SupervisionEvent,
    SupervisionEventCursorInvalid,
    SupervisionEventKind,
    SupervisionEventQuery,
    SupervisionEventResultTooLarge,
)
from cayu.sessions.topology import (
    SessionTopologyCycle,
    SessionTopologyDepthExceeded,
    SessionTopologyNode,
    SessionTopologyQuery,
    SessionTopologyStoreResult,
    decode_session_topology_cursor,
)
from cayu.sessions.trace import SessionTraceReader
from cayu.sessions.transcript_queries import TranscriptQuery
from cayu.sessions.usage import UsageRollupQuery
from cayu.storage._knowledge_rejection import KnowledgeReviewRejection
from cayu.storage.knowledge_review import KnowledgeCorrectionKept, KnowledgeReviewWorkflow
from cayu.tasks.creation import TaskCreate, task_create_with_runtime_invocation
from cayu.tasks.queries import TaskOrder, TaskQuery
from cayu.tasks.records import (
    TASK_ERROR_CODE_MAX_CHARS,
    Task,
    TaskStatus,
    task_error_code,
    task_error_summary,
)
from cayu.tasks.restart import restarts_after_stop
from cayu.tasks.scheduling import (
    TaskRescheduleRequest,
    TaskScheduleCancelRequest,
    TaskScheduleConflict,
    TaskScheduleReceipt,
    TaskScheduleState,
)
from cayu.tasks.store import TaskStore
from cayu.tasks.topology import (
    TASK_TOPOLOGY_MAX_DISPLAY_TEXT_BYTES,
    TaskTopologyCycle,
    TaskTopologyInconsistent,
    TaskTopologyNode,
    TaskTopologyQuery,
    TaskTopologyStoreResult,
    TaskTopologyTraversalLimitExceeded,
    decode_task_topology_cursor,
)
from cayu.tools.discovery import (
    TOOL_DISCOVERY_INSPECTION_MAX_GRANTS,
    ToolDiscoveryViewInconsistentError,
    ToolDiscoveryViewInspection,
    ToolDiscoveryViewNotEnabledError,
)
from cayu.tools.rounds import ToolRoundRecoveryRequest
from cayu.vaults.redaction import REDACTED_SECRET

logger = logging.getLogger(__name__)


def _private_no_store_error_response(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"detail": detail},
        headers={"Cache-Control": "private, no-store"},
    )


def _private_no_store_validation_error_response(detail: str) -> JSONResponse:
    """Return a bounded validation envelope without reflecting rejected input."""

    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {
                    "type": "value_error",
                    "loc": ["body"],
                    "msg": detail,
                }
            ]
        },
        headers={"Cache-Control": "private, no-store"},
    )


class _BoundedPrivateJsonBodyRoute(_ControlPlaneRoute):
    """Bound and sanitize a private JSON body before validation can expose input."""

    max_request_bytes: int
    invalid_request_detail: str
    oversized_request_detail: str
    reject_duplicate_json_keys = False
    preparse_auth: AuthDependency | None = None

    def _invalid_request_response(self) -> JSONResponse:
        return _private_no_store_error_response(422, self.invalid_request_detail)

    def _invalid_parameters_response(self, error: RequestValidationError) -> JSONResponse | None:
        """A response naming invalid declared parameters, or None to stay generic."""

        return None

    def get_route_handler(self):
        route_handler = super().get_route_handler()
        max_request_bytes = self.max_request_bytes
        invalid_request_response = self._invalid_request_response
        invalid_parameters_response = self._invalid_parameters_response
        oversized_request_detail = self.oversized_request_detail
        reject_duplicate_json_keys = self.reject_duplicate_json_keys
        preparse_auth_dependency = (
            None if self.preparse_auth is None else server_auth_dependency(self.preparse_auth)
        )

        async def bounded_route_handler(request: Request) -> Response:
            original_receive = request.receive
            auth_received = bytearray()
            auth_body_complete = False

            if preparse_auth_dependency is not None:

                async def bounded_auth_receive():
                    nonlocal auth_body_complete
                    message = await original_receive()
                    if message["type"] == "http.request":
                        chunk = message.get("body", b"")
                        if len(auth_received) + len(chunk) > max_request_bytes:
                            raise HTTPException(
                                status_code=413,
                                detail=oversized_request_detail,
                            )
                        auth_received.extend(chunk)
                        if not message.get("more_body", False):
                            auth_body_complete = True
                    return message

                auth_request = Request(request.scope, receive=bounded_auth_receive)
                try:
                    await preparse_auth_dependency(auth_request)
                except HTTPException as exc:
                    headers = dict(exc.headers or {})
                    headers["Cache-Control"] = "private, no-store"
                    raise HTTPException(
                        status_code=exc.status_code,
                        detail=exc.detail,
                        headers=headers,
                    ) from exc

            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    declared_bytes = int(content_length)
                except ValueError:
                    return invalid_request_response()
                if declared_bytes < 0:
                    return invalid_request_response()
                if declared_bytes > max_request_bytes:
                    return _private_no_store_error_response(
                        413,
                        oversized_request_detail,
                    )

            if preparse_auth_dependency is not None:
                received = auth_received
                try:
                    while not auth_body_complete:
                        message = await bounded_auth_receive()
                        if message["type"] != "http.request":
                            return invalid_request_response()
                    raw_body = bytes(received)
                    if reject_duplicate_json_keys and raw_body:
                        parsed = await asyncio.to_thread(
                            _parse_json_without_duplicate_keys,
                            raw_body,
                        )
                        request.scope[_PREPARSED_PRIVATE_JSON_SCOPE_KEY] = (
                            _PreparsedPrivateJsonBody(parsed)
                        )
                except HTTPException as exc:
                    if exc.status_code != 413:
                        raise
                    return _private_no_store_error_response(
                        413,
                        oversized_request_detail,
                    )
                except (UnicodeDecodeError, ValueError, RecursionError):
                    return invalid_request_response()

                replayed = False

                async def replay_receive():
                    nonlocal replayed
                    if replayed:
                        return {"type": "http.disconnect"}
                    replayed = True
                    return {
                        "type": "http.request",
                        "body": raw_body,
                        "more_body": False,
                    }

                bounded_request = Request(request.scope, receive=replay_receive)
            elif reject_duplicate_json_keys:
                received = bytearray()
                try:
                    while True:
                        message = await original_receive()
                        if message["type"] != "http.request":
                            return invalid_request_response()
                        chunk = message.get("body", b"")
                        if len(received) + len(chunk) > max_request_bytes:
                            return _private_no_store_error_response(
                                413,
                                oversized_request_detail,
                            )
                        received.extend(chunk)
                        if not message.get("more_body", False):
                            break
                    raw_body = bytes(received)
                    if raw_body:
                        parsed = await asyncio.to_thread(
                            _parse_json_without_duplicate_keys,
                            raw_body,
                        )
                        request.scope[_PREPARSED_PRIVATE_JSON_SCOPE_KEY] = (
                            _PreparsedPrivateJsonBody(parsed)
                        )
                except (UnicodeDecodeError, ValueError, RecursionError):
                    return invalid_request_response()

                replayed = False

                async def replay_receive():
                    nonlocal replayed
                    if replayed:
                        return {"type": "http.disconnect"}
                    replayed = True
                    return {
                        "type": "http.request",
                        "body": raw_body,
                        "more_body": False,
                    }

                bounded_request = Request(request.scope, receive=replay_receive)
            else:
                received_bytes = 0

                async def bounded_receive():
                    nonlocal received_bytes
                    message = await original_receive()
                    if message["type"] == "http.request":
                        received_bytes += len(message.get("body", b""))
                        if received_bytes > max_request_bytes:
                            raise HTTPException(
                                status_code=413,
                                detail=oversized_request_detail,
                            )
                    return message

                bounded_request = Request(request.scope, receive=bounded_receive)
            try:
                response = await route_handler(bounded_request)
            except RequestValidationError as exc:
                authored = _authored_error(exc)
                if authored is not None:
                    return _private_no_store_error_response(422, authored)
                named = invalid_parameters_response(exc)
                if named is not None:
                    return named
                return invalid_request_response()
            except HTTPException as exc:
                headers = dict(exc.headers or {})
                headers["Cache-Control"] = "private, no-store"
                raise HTTPException(
                    status_code=exc.status_code,
                    detail=exc.detail,
                    headers=headers,
                ) from exc
            response.headers["Cache-Control"] = "private, no-store"
            return response

        return bounded_route_handler


SESSION_MESSAGE_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {
        "model": ApiErrorResponse | RoleForbiddenResponse if status == 403 else ApiErrorResponse,
        "description": description,
        "headers": {"Cache-Control": {"schema": {"type": "string", "const": "private, no-store"}}},
    }
    for status, description in (
        (400, "The request attempts to override authenticated actor identity."),
        (401, "Authentication is required."),
        (403, "Session-message access is not authorized."),
        (409, "The request conflicts with exact durable authority or terminal state."),
        (413, "The request exceeds the private request byte limit."),
        (422, "Invalid session-message request; rejected input is not reflected."),
        (500, "The session-message operation failed."),
        (503, "The store does not support this session-message operation."),
    )
}


class _PrivateSessionMessageRoute(_BoundedPrivateJsonBodyRoute):
    """Bound queue requests and keep every response/diagnostic content-private."""

    max_request_bytes = 1024 * 1024
    invalid_request_detail = "Invalid session-message request."
    oversized_request_detail = "Session-message request exceeds the server byte limit."
    reject_duplicate_json_keys = True

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def private_handler(request: Request) -> Response:
            try:
                return await handler(request)
            except SessionMessageAccessDenied:
                return _private_no_store_error_response(
                    403, "Session-message access is not authorized."
                )
            except (SessionMessageConflict, ValueError, TypeError):
                return _private_no_store_error_response(409, "Session-message request conflicts.")
            except KeyError:
                return _private_no_store_error_response(
                    403, "Session-message access is not authorized."
                )
            except NotImplementedError:
                return _private_no_store_error_response(
                    503, "Session-message operation is unavailable."
                )
            except HTTPException as exc:
                if (
                    exc.status_code == 403
                    and type(exc.detail) is dict
                    and exc.detail.get("code") == "role_forbidden"
                ):
                    # Only this constant public classification survives the
                    # private wrapper; never reflect auth/policy diagnostics.
                    return JSONResponse(
                        status_code=403,
                        content=RoleForbiddenResponse(detail=RoleForbiddenDetail()).model_dump(),
                        headers={"Cache-Control": "private, no-store"},
                    )
                return _private_no_store_error_response(
                    exc.status_code, "Session-message request was denied."
                )
            except Exception:
                return _private_no_store_error_response(500, "Session-message operation failed.")

        return private_handler


def _private_session_message_route_class(auth: AuthDependency | None) -> type[APIRoute]:
    class PrivateSessionMessageRoute(_PrivateSessionMessageRoute):
        preparse_auth = None if auth is None else staticmethod(auth)

    return PrivateSessionMessageRoute


class _BoundedSessionTopologyRoute(_BoundedPrivateJsonBodyRoute):
    """Bound and sanitize topology bodies before FastAPI exposes validation input."""

    max_request_bytes = MAX_SESSION_TOPOLOGY_REQUEST_BYTES
    invalid_request_detail = "Invalid session topology request."
    oversized_request_detail = "Session topology request exceeds the server byte limit."


def _task_schedule_route_class(auth: AuthDependency | None) -> type[APIRoute]:
    class PrivateTaskScheduleRoute(_BoundedPrivateJsonBodyRoute):
        max_request_bytes = 8192
        invalid_request_detail = "Invalid task schedule request."
        oversized_request_detail = "Task schedule request exceeds the server byte limit."
        reject_duplicate_json_keys = True
        preparse_auth = None if auth is None else staticmethod(auth)

    return PrivateTaskScheduleRoute


def _private_tool_discovery_view_route_class(cayu_app: Any) -> type[APIRoute]:
    """Bind redacted diagnostics to an always-private tool-view route."""

    class _PrivateToolDiscoveryViewRoute(_ControlPlaneRoute):
        """Keep every tool-view response private and content-minimized."""

        def get_route_handler(self):
            route_handler = super().get_route_handler()

            async def private_route_handler(request: Request) -> Response:
                try:
                    response = await route_handler(request)
                except RequestValidationError:
                    return _private_no_store_error_response(
                        422,
                        "Invalid tool-view inspection request.",
                    )
                except HTTPException as exc:
                    headers = dict(exc.headers or {})
                    headers["Cache-Control"] = "private, no-store"
                    raise HTTPException(
                        status_code=exc.status_code,
                        detail=exc.detail,
                        headers=headers,
                    ) from exc
                except Exception as exc:
                    with contextlib.suppress(Exception):
                        diagnostic = cayu_app.redact_exception_diagnostic(
                            exc,
                            empty_message="Tool-view inspection failed without a message.",
                            nonportable_message="Tool-view inspection failed with a nonportable error.",
                        )
                        logger.error(
                            "Tool-view inspection failed: error_type=%s error=%r",
                            diagnostic.error_type,
                            diagnostic.message,
                        )
                    return _private_no_store_error_response(
                        500,
                        "Tool-view inspection failed.",
                    )
                response.headers["Cache-Control"] = "private, no-store"
                return response

            return private_route_handler

    return _PrivateToolDiscoveryViewRoute


_AUTHORED_SIZE_ERROR_PREFIXES = (
    "prompt exceeds the maximum encoded size of ",
    "content exceeds the maximum encoded size of ",
)


def _authored_error(error: RequestValidationError) -> str | None:
    """Return a server-authored size or date message; never echoes the rejected value."""

    for item in error.errors():
        message = item.get("msg")
        if type(message) is not str:
            continue
        message = message.removeprefix("Value error, ")
        if message.startswith(_AUTHORED_SIZE_ERROR_PREFIXES) and message.endswith(" bytes."):
            return message
        if message in KNOWLEDGE_DATE_ERRORS.values():
            return message
    return None


class _BoundedControlPlaneRequestRoute(_BoundedPrivateJsonBodyRoute):
    """Bound mutation bodies before validation, provider calls, or durable writes."""

    max_request_bytes = MAX_CONTROL_PLANE_REQUEST_BYTES
    invalid_request_detail = "Invalid control-plane request."
    oversized_request_detail = "Control-plane request exceeds the server byte limit."
    reject_duplicate_json_keys = True

    def _invalid_parameters_response(self, error: RequestValidationError) -> JSONResponse | None:
        detail = invalid_parameters_detail(error)
        if detail is None:
            return None
        return _private_no_store_error_response(
            422, f"{self.invalid_request_detail.removesuffix('.')}: {detail}."
        )


class _BoundedEvaluationPromotionRoute(_BoundedPrivateJsonBodyRoute):
    """Bound runnable-promotion candidates before JSON parsing or validation."""

    max_request_bytes = MAX_EVALUATION_PROMOTION_REQUEST_BYTES
    invalid_request_detail = "Invalid evaluation promotion request."
    oversized_request_detail = "Evaluation promotion request exceeds the server byte limit."
    reject_duplicate_json_keys = True


class _BoundedCapturedEvaluationRoute(_BoundedPrivateJsonBodyRoute):
    """Bound captured-evaluation candidates before JSON parsing or validation."""

    max_request_bytes = MAX_CAPTURED_EVALUATION_REQUEST_BYTES
    invalid_request_detail = "Invalid captured evaluation request."
    oversized_request_detail = "Captured evaluation request exceeds the server byte limit."
    reject_duplicate_json_keys = True


class _BoundedEvalsRoute(_BoundedPrivateJsonBodyRoute):
    """Bound eval corpus and lifecycle bodies before parsing or durable writes."""

    max_request_bytes = MAX_EVALS_REQUEST_BYTES
    invalid_request_detail = "Invalid Evals request."
    oversized_request_detail = "Evals request exceeds the server byte limit."
    reject_duplicate_json_keys = True


class _BoundedMemoryReportRoute(_BoundedPrivateJsonBodyRoute):
    """Bound complete memory-report evidence before parsing or store reads."""

    max_request_bytes = MEMORY_EXPERIMENT_REPORT_MAX_BYTES
    invalid_request_detail = "Invalid memory experiment report request."
    oversized_request_detail = "Memory experiment report request exceeds the server byte limit."
    reject_duplicate_json_keys = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.body_field is not None:
            raise RuntimeError("Memory report routes must retain private body parsing ownership.")
        # APIRoute already captured the runtime handler with no FastAPI body field.
        # Publish a validation-only field afterward so OpenAPI emits one reusable
        # request component without moving parsing ahead of the bounded, redacted
        # private-body boundary.
        self.body_field = create_model_field(
            name=f"Body_{self.unique_id}",
            type_=MemoryExperimentReportRequest,
            field_info=Body(annotation=MemoryExperimentReportRequest),
            mode="validation",
        )


def _bounded_evals_route_class(auth: AuthDependency) -> type[_BoundedEvalsRoute]:
    class _AuthenticatedBoundedEvalsRoute(_BoundedEvalsRoute):
        preparse_auth = staticmethod(auth)

    return _AuthenticatedBoundedEvalsRoute


def _bounded_memory_report_route_class(
    auth: AuthDependency,
) -> type[_BoundedMemoryReportRoute]:
    class _AuthenticatedBoundedMemoryReportRoute(_BoundedMemoryReportRoute):
        preparse_auth = staticmethod(auth)

    return _AuthenticatedBoundedMemoryReportRoute


class _BoundedSupervisionEventsRoute(_BoundedPrivateJsonBodyRoute):
    """Bound supervision queries before FastAPI parses caller filters."""

    max_request_bytes = MAX_SUPERVISION_EVENTS_REQUEST_BYTES
    invalid_request_detail = "Invalid supervision events request."
    oversized_request_detail = "Supervision events request exceeds the server byte limit."

    def _invalid_request_response(self) -> JSONResponse:
        return _private_no_store_validation_error_response(self.invalid_request_detail)


class _BoundedSessionPricingRoute(_BoundedPrivateJsonBodyRoute):
    """Bound the posted price book of session usage and rollup reads before validation."""

    max_request_bytes = MAX_USAGE_ROLLUP_REQUEST_BYTES
    invalid_request_detail = "Invalid session pricing request."
    oversized_request_detail = "Session pricing request exceeds the server byte limit."


class _BoundedUsageRollupRoute(_BoundedPrivateJsonBodyRoute):
    """Bound and sanitize usage bodies before FastAPI exposes pricing input."""

    max_request_bytes = MAX_USAGE_ROLLUP_REQUEST_BYTES
    invalid_request_detail = "Invalid usage rollup request."
    oversized_request_detail = "Usage rollup request exceeds the server byte limit."

    def _invalid_request_response(self) -> JSONResponse:
        return _private_no_store_validation_error_response(self.invalid_request_detail)


class _ObserverLifecycleEventSourceResponse(EventSourceResponse):
    """Release a waiting detached pump even if response startup fails."""

    def __init__(
        self,
        *args: Any,
        observer_started: asyncio.Event,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._observer_started = observer_started

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._observer_started.set()


_SessionFollowPrincipal = tuple[str | None, str] | None


class _SessionFollowStreamLimiter:
    """Process-local caps on concurrent read-only session follow streams.

    Unauthenticated callers share one principal bucket. Counters are released
    by the response wrapper, not the event generator, so a stream that never
    starts iterating still returns its slot.
    """

    def __init__(self, *, max_per_principal: int, max_per_session: int) -> None:
        self._max_per_principal = max_per_principal
        self._max_per_session = max_per_session
        self._by_principal: dict[_SessionFollowPrincipal, int] = {}
        self._by_session: dict[str, int] = {}
        self._lock = threading.Lock()

    def try_acquire(self, principal: _SessionFollowPrincipal, session_id: str) -> bool:
        with self._lock:
            if self._by_principal.get(principal, 0) >= self._max_per_principal:
                return False
            if self._by_session.get(session_id, 0) >= self._max_per_session:
                return False
            self._by_principal[principal] = self._by_principal.get(principal, 0) + 1
            self._by_session[session_id] = self._by_session.get(session_id, 0) + 1
            return True

    def release(self, principal: _SessionFollowPrincipal, session_id: str) -> None:
        with self._lock:
            _decrement_stream_count(self._by_principal, principal)
            _decrement_stream_count(self._by_session, session_id)


_StreamCountKey = TypeVar("_StreamCountKey")


def _decrement_stream_count(counts: dict[_StreamCountKey, int], key: _StreamCountKey) -> None:
    remaining = counts.get(key, 0) - 1
    if remaining > 0:
        counts[key] = remaining
    else:
        counts.pop(key, None)


class _SessionFollowEventSourceResponse(EventSourceResponse):
    """Return a follow-stream slot when the response finishes for any reason."""

    def __init__(
        self,
        *args: Any,
        heartbeat_s: float,
        release: Callable[[], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, ping_message_factory=_session_follow_heartbeat, **kwargs)
        self.ping_interval = heartbeat_s
        self._release = release
        self._released = False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            if not self._released:
                self._released = True
                self._release()


def _session_follow_heartbeat() -> ServerSentEvent:
    return ServerSentEvent(comment=SSE_SESSION_FOLLOW_HEARTBEAT_COMMENT)


def _public_model_stage(stage: ActiveModelStageInspection | None) -> dict[str, Any] | None:
    """The state API's active model stage: model step and attempt ids stay private."""

    if stage is None:
        return None
    return {**stage.model_dump(mode="json"), "model_step_id": None, "model_attempt_id": None}


_MutationAcceptanceStage = Literal[
    "empty",
    "before_first_event",
    "after_first_event",
    "terminal_uncertainty_acceptance_failed",
    "accepted",
]


@dataclass(frozen=True, slots=True)
class _MutationAcceptanceCallbacks:
    after_first_event: Callable[[Event], Awaitable[None]] | None
    after_terminal_publication_uncertain: (
        Callable[[TerminalEventPublicationUncertain], Awaitable[None]] | None
    )


NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PersistableNonBlankString = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        pattern=r"^[^\x00]+$",
    ),
]
ReplaySafeSessionId = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._~-]*$",
    ),
]
MutationIdHeader = Annotated[
    str | None,
    Header(
        alias="Cayu-Mutation-ID",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._~-]*$",
        description=(
            "Client-generated mutation identity used to correlate an ambiguous "
            "SSE reconnect with its durable server acceptance event. Send the same "
            "value on the initial mutation and every Last-Event-ID replay request; "
            "it is a replay correlation key, not permission to repeat the POST."
        ),
    ),
]
ArtifactIdPath = Annotated[str, StringConstraints(min_length=1)]
HumanAttentionIdPath = Annotated[str, StringConstraints(pattern=r"^attention_[0-9a-f]{64}$")]
_ATTENTION_INBOX_KINDS: dict[str, InboxItemKind] = {
    "tool_approval": "approval",
    "user_input": "question",
    "manual_recovery": "recovery",
}
_SUPERVISION_INBOX_KINDS: dict[SupervisionEventKind, InboxItemKind] = {
    SupervisionEventKind.APPROVE: "approval",
    SupervisionEventKind.EDIT: "approval",
    SupervisionEventKind.DENY: "approval",
    SupervisionEventKind.EXPIRE: "approval",
    SupervisionEventKind.ANSWER: "question",
    SupervisionEventKind.RECOVER: "recovery",
}
# Marks a pending-actions cursor sealed to a caller an inbox access rule limits.
# Plain session cursors are base64 JSON, so they never start with it.
_SEALED_CURSOR_PREFIX = "sealed_"
_TRANSCRIPT_PAGE_LIMIT_MAX = 1000
_ARTIFACT_PAGE_LIMIT_MAX = 500
_ARTIFACT_PAGE_OFFSET_MAX = 10_000
# Direct content responses are buffered; sized for typical generated files
# (reports, archives, media). Larger artifacts use store-native range reads.
_ARTIFACT_CONTENT_BYTES_MAX = 256 * 1024 * 1024
_ARTIFACT_FILENAME_HEADER_UTF8_MAX_BYTES = 512
_ARTIFACT_FILENAME_HEADER_ASCII_MAX_CHARS = 255
_ARTIFACT_ID_HEADER_MAX_CHARS = 512
_ARTIFACT_UNSAFE_FILENAME_UNICODE_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})
_KNOWLEDGE_REVIEW_PREVIEW_CHARS = 1200
_KNOWLEDGE_REVIEW_AUTH_SUBJECT_DIGEST_DOMAIN = b"cayu-knowledge-review-auth-subject-v1\0"
_KNOWLEDGE_REVIEW_AUTH_SUBJECT_DIGEST_PREFIX = "cayu:http-auth-subject-sha256:"
_CAUSAL_BUDGET_SUMMARY_MAX_SESSIONS = 500
_CAUSAL_BUDGET_SUMMARY_MAX_RESULT_BYTES = 4 * 1024 * 1024
_SERVER_INTERRUPTIBLE_SESSION_STATUSES = {
    SessionStatus.PENDING,
    SessionStatus.RUNNING,
    SessionStatus.INTERRUPTING,
    SessionStatus.INTERRUPTED,
}
_REPLAY_TERMINAL_EVENT_BY_STATUS = {
    SessionStatus.COMPLETED: EventType.SESSION_COMPLETED,
    SessionStatus.FAILED: EventType.SESSION_FAILED,
    SessionStatus.INTERRUPTED: EventType.SESSION_INTERRUPTED,
}
_REPLAY_TERMINAL_EVENT_TYPES = frozenset(_REPLAY_TERMINAL_EVENT_BY_STATUS.values())
_REPLAY_TERMINAL_LINEAGE_EVENT_TYPES = {
    EventType.HOOK_STARTED,
    EventType.HOOK_COMPLETED,
    EventType.HOOK_FAILED,
}
_REPLAY_POST_TERMINAL_EVENT_TYPES = {
    EventType.SERVER_MUTATION_ACCEPTED,
    EventType.SESSION_INTERRUPTION_CASCADE_RETRY_REQUESTED,
    EventType.SESSION_INTERRUPTION_CASCADE_COMPLETED,
    EventType.SESSION_INTERRUPTION_CASCADE_FAILED,
}
_REPLAY_OPERATION_START_EVENT_TYPES = {
    EventType.SESSION_STARTED,
    EventType.SESSION_RESUMED,
    EventType.ENVIRONMENT_FACTORY_STARTED,
    EventType.ENVIRONMENT_BINDING_STARTED,
}


def _replay_terminal_boundary_id(event: Event) -> str | None:
    """Return the terminal session event represented by an observed record."""
    if event.type in _REPLAY_TERMINAL_EVENT_TYPES:
        return event.id
    if event.type not in _REPLAY_TERMINAL_LINEAGE_EVENT_TYPES:
        return None
    terminal_event_type = event.payload.get("terminal_event_type")
    if terminal_event_type not in _REPLAY_TERMINAL_EVENT_TYPES:
        return None
    terminal_event_id = event.payload.get("terminal_event_id")
    if type(terminal_event_id) is str and terminal_event_id.strip():
        return terminal_event_id
    return None


# Detached event pumps must outlive their SSE consumer (a client disconnect must not
# cancel agent work), so hold strong references until each pump finishes — the event
# loop only keeps weak references to tasks.
_detached_event_pumps: set[asyncio.Task[None]] = set()
_ARTIFACT_SAFE_INLINE_CONTENT_TYPES = frozenset(
    {
        "application/json",
        "application/pdf",
        "image/gif",
        "image/jpeg",
        "image/png",
        "image/webp",
        "text/csv",
        "text/markdown",
        "text/plain",
    }
)


def _redacted_stream_error_text(cayu_app: Any, error: BaseException) -> str:
    """Return a secret-redacted error string, or a non-sensitive fallback."""
    fallback = f"{type(error).__name__}: stream failed."
    try:
        redacted = cayu_app.redact_json(str(error))
    except Exception:
        return fallback
    if type(redacted) is not str:
        return fallback
    return redacted


def _bounded_run_task_title(redacted_prompt: str) -> str:
    """Apply the 80-character task-title limit without splitting a marker."""

    max_chars = 80
    if len(redacted_prompt) <= max_chars:
        return redacted_prompt
    marker_start = redacted_prompt.rfind(
        REDACTED_SECRET,
        0,
        max_chars + len(REDACTED_SECRET),
    )
    if marker_start >= 0 and marker_start < max_chars < marker_start + len(REDACTED_SECRET):
        return redacted_prompt[:marker_start]
    return redacted_prompt[:max_chars]


def _stream_error_sse_message(
    cayu_app: Any,
    error: BaseException,
    *,
    kind: SseErrorKind,
    code: SseErrorCode,
    retryable: bool,
    session_id: str,
) -> dict[str, str]:
    return error_to_sse_message(
        error,
        kind=kind,
        code=code,
        retryable=retryable,
        session_id=cayu_app.project_session_id_for_exposure(session_id),
        error_text=_redacted_stream_error_text(cayu_app, error),
    )


async def _close_event_stream(event_stream: AsyncIterator[Event]) -> None:
    close = getattr(event_stream, "aclose", None)
    if close is not None:
        # Cleanup is best-effort and must not replace the primary stream outcome.
        # CancelledError is a BaseException, so suppress it explicitly rather than
        # letting a secondary close failure bypass the observer's terminal signal.
        try:
            await close()
        except BaseExceptionGroup as error:
            if not is_containable_cleanup_error(error):
                raise
        except (asyncio.CancelledError, Exception):
            pass


def _preaccept_error_detail(cayu_app: Any, error: BaseException) -> str:
    text = _redacted_stream_error_text(cayu_app, error)
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= SSE_ERROR_TEXT_MAX_BYTES:
        return encoded.decode("utf-8")
    suffix = b"..."
    prefix = encoded[: SSE_ERROR_TEXT_MAX_BYTES - len(suffix)].decode("utf-8", errors="ignore")
    return prefix + suffix.decode()


async def _exposed_session_execution_profiles(
    cayu_app: Any,
    session_id: str,
    load: Callable[[], Awaitable[SessionExecutionProfiles]],
) -> dict[str, Any]:
    """Project one listed session's profiles; an unreadable one reports an issue.

    One damaged or unreadable session must not hide the others in a listing, so
    failures become an item issue. Unexpected failures are also logged.
    """

    try:
        profiles = await load()
    except KeyError as exc:
        # Only the lookup of this exact session means it is gone.
        profiles = (
            SessionExecutionProfiles(issues=("session_not_found",))
            if exc.args == (session_id,)
            else _failed_session_execution_profiles(cayu_app, session_id, exc)
        )
    except CheckpointCompatibilityError:
        profiles = SessionExecutionProfiles(issues=("checkpoint_incompatible",))
    except Exception as exc:
        profiles = _failed_session_execution_profiles(cayu_app, session_id, exc)
    return profiles.model_dump(mode="json")


def _failed_session_execution_profiles(
    cayu_app: Any,
    session_id: str,
    error: Exception,
) -> SessionExecutionProfiles:
    with contextlib.suppress(Exception):
        diagnostic = cayu_app.redact_exception_diagnostic(
            error,
            empty_message="Execution-profile inspection failed without a message.",
            nonportable_message="Execution-profile inspection failed with a nonportable error.",
        )
        logger.error(
            "Execution-profile inspection failed: session_id=%r error_type=%s error=%r",
            cayu_app.project_session_id_for_exposure(session_id),
            diagnostic.error_type,
            diagnostic.message,
        )
    return SessionExecutionProfiles(issues=("load_failed",))


def _log_mutation_acceptance_failure(
    cayu_app: Any,
    error: BaseException,
    *,
    session_id: str,
    stage: str,
) -> None:
    """Record a bounded, redacted diagnostic for a sanitized HTTP 500."""
    with contextlib.suppress(Exception):
        logger.error(
            "SSE mutation acceptance failed: stage=%s session_id=%r error_type=%s error=%r",
            stage,
            cayu_app.project_session_id_for_exposure(session_id),
            type(error).__name__,
            _preaccept_error_detail(cayu_app, error),
        )


async def _accepted_event_stream_response(
    event_stream: AsyncIterator[Event],
    *,
    cayu_app: Any,
    session_id: str,
    after_accept: Callable[[Event], Awaitable[None]] | None = None,
    acceptance_callbacks: _MutationAcceptanceCallbacks | None = None,
    conflict_error_types: tuple[type[Exception], ...] = (ValueError,),
    continues_session: bool = True,
) -> EventSourceResponse:
    """Establish one durable event before accepting an SSE mutation response.

    Reconnects are allowed only after the mutation has a durable replay boundary.
    Advancing the runtime here also makes a new session's store insert the atomic
    identity claim before route-owned task creation or an HTTP 200 response.
    """
    accepted = await _start_accepted_mutation(
        event_stream,
        cayu_app=cayu_app,
        session_id=session_id,
        after_accept=after_accept,
        acceptance_callbacks=acceptance_callbacks,
        conflict_error_types=conflict_error_types,
        continues_session=continues_session,
    )
    return accepted.response


async def _accepted_detached_mutation(
    event_stream: AsyncIterator[Event],
    *,
    cayu_app: Any,
    session_id: str,
    until: Callable[[Event], bool],
    conflict_error_types: tuple[type[Exception], ...] = (ValueError,),
) -> None:
    """Run a mutation without an SSE observer until the event ``until`` selects.

    The detached driver finishes the runtime work in the background, exactly as
    it does after an SSE client disconnects. Rejections before the first event
    map to the same HTTP errors as the streaming routes. The call returns once
    the selected event was produced or the runtime work ended without it.
    """
    reached: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def observe(event: Event) -> None:
        if not reached.done() and until(event):
            reached.set_result(None)

    accepted = await _start_accepted_mutation(
        event_stream,
        cayu_app=cayu_app,
        session_id=session_id,
        conflict_error_types=conflict_error_types,
        on_event=observe,
    )
    accepted.abandon_observer()
    try:
        await asyncio.wait({reached, accepted.pump_task}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        reached.cancel()


@dataclass(frozen=True, slots=True)
class _AcceptedMutation:
    response: EventSourceResponse
    pump_task: asyncio.Task[None]
    abandon_observer: Callable[[], None]


async def _start_accepted_mutation(
    event_stream: AsyncIterator[Event],
    *,
    cayu_app: Any,
    session_id: str,
    after_accept: Callable[[Event], Awaitable[None]] | None = None,
    acceptance_callbacks: _MutationAcceptanceCallbacks | None = None,
    conflict_error_types: tuple[type[Exception], ...] = (ValueError,),
    on_event: Callable[[Event], None] | None = None,
    continues_session: bool = True,
) -> _AcceptedMutation:
    if after_accept is not None and acceptance_callbacks is not None:
        raise TypeError("after_accept and acceptance_callbacks are mutually exclusive.")
    first_event_callback = (
        acceptance_callbacks.after_first_event if acceptance_callbacks is not None else after_accept
    )
    loop = asyncio.get_running_loop()
    acceptance: asyncio.Future[tuple[BaseException | None, _MutationAcceptanceStage]] = (
        loop.create_future()
    )
    observer_started = asyncio.Event()

    response, pump_task, abandon_observer = _start_detached_event_stream_response(
        event_stream,
        cayu_app=cayu_app,
        session_id=session_id,
        acceptance=acceptance,
        after_first_event=first_event_callback,
        after_terminal_publication_uncertain=(
            acceptance_callbacks.after_terminal_publication_uncertain
            if acceptance_callbacks is not None
            else None
        ),
        observer_started=observer_started,
        on_event=on_event,
    )
    try:
        acceptance_error, stage = await asyncio.shield(acceptance)
    except asyncio.CancelledError:
        # Starting the detached driver transfers runtime ownership away from the
        # request task. A client timeout/disconnect must abandon only its observer;
        # cancelling the driver is reserved for Cayu's interruption protocol.
        abandon_observer()
        raise
    except BaseException:
        pump_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await pump_task
        raise

    if acceptance_error is None:
        return _AcceptedMutation(response, pump_task, abandon_observer)

    with contextlib.suppress(asyncio.CancelledError, Exception):
        await pump_task
    if not isinstance(acceptance_error, Exception):
        raise acceptance_error
    if stage == "terminal_uncertainty_acceptance_failed":
        _log_mutation_acceptance_failure(
            cayu_app,
            acceptance_error,
            session_id=session_id,
            stage=stage,
        )
        raise HTTPException(
            status_code=500,
            detail="Mutation setup failed while recording terminal publication uncertainty.",
        ) from acceptance_error
    if stage == "empty":
        _log_mutation_acceptance_failure(
            cayu_app,
            acceptance_error,
            session_id=session_id,
            stage="before_first_event",
        )
        raise HTTPException(
            status_code=500,
            detail="Mutation completed without producing a durable event.",
        ) from acceptance_error
    if stage == "after_first_event":
        _log_mutation_acceptance_failure(
            cayu_app,
            acceptance_error,
            session_id=session_id,
            stage=stage,
        )
        raise HTTPException(
            status_code=500,
            detail="Mutation setup failed after its durable acceptance event.",
        ) from acceptance_error
    if isinstance(acceptance_error, TerminalEventPublicationUncertain):
        _log_mutation_acceptance_failure(
            cayu_app,
            acceptance_error,
            session_id=session_id,
            stage=stage,
        )
        raise HTTPException(
            status_code=500,
            detail=(
                "Terminal event publication outcome is uncertain; inspect durable "
                "session state before retrying the mutation."
            ),
        ) from acceptance_error
    if isinstance(acceptance_error, SessionMessageAccessDenied):
        raise HTTPException(
            status_code=403,
            detail="Session-message access is not authorized.",
        ) from acceptance_error
    setup_error = await provider_setup_http_error(
        cayu_app, acceptance_error, session_id=session_id if continues_session else None
    )
    if setup_error is not None:
        raise setup_error from acceptance_error
    if isinstance(acceptance_error, KeyError):
        raise HTTPException(
            status_code=404,
            detail=_preaccept_error_detail(cayu_app, acceptance_error),
        ) from acceptance_error
    from cayu.tasks.continuation_claims import TaskContinuationUnsupported

    if isinstance(acceptance_error, TaskContinuationUnsupported):
        raise HTTPException(
            status_code=501,
            detail="Controlled continuation requires bound atomic claims.",
        ) from acceptance_error
    if isinstance(acceptance_error, conflict_error_types):
        raise HTTPException(
            status_code=409,
            detail=conflict_detail(
                acceptance_error, _preaccept_error_detail(cayu_app, acceptance_error)
            ),
        ) from acceptance_error
    _log_mutation_acceptance_failure(
        cayu_app,
        acceptance_error,
        session_id=session_id,
        stage=stage,
    )
    raise HTTPException(
        status_code=500,
        detail="Mutation failed before streaming began.",
    ) from acceptance_error


def _detached_event_stream_response(
    event_stream: AsyncIterator[Event],
    *,
    cayu_app: Any,
    session_id: str,
) -> EventSourceResponse:
    response, _pump_task, _abandon_observer = _start_detached_event_stream_response(
        event_stream,
        cayu_app=cayu_app,
        session_id=session_id,
    )
    return response


def _start_detached_event_stream_response(
    event_stream: AsyncIterator[Event],
    *,
    cayu_app: Any,
    session_id: str,
    acceptance: asyncio.Future[tuple[BaseException | None, _MutationAcceptanceStage]] | None = None,
    after_first_event: Callable[[Event], Awaitable[None]] | None = None,
    after_terminal_publication_uncertain: (
        Callable[[TerminalEventPublicationUncertain], Awaitable[None]] | None
    ) = None,
    observer_started: asyncio.Event | None = None,
    on_event: Callable[[Event], None] | None = None,
) -> tuple[EventSourceResponse, asyncio.Task[None], Callable[[], None]]:
    """Run ``event_stream`` to completion in a detached task; stream it as an observer.

    The run is driven by the pump task, not by the SSE consumer: a client disconnect
    stops the observer while the session still runs to a terminal state (finalized,
    not stranded RUNNING). Each frame carries a resumable ``id:`` field, and a runtime
    failure surfaces as a terminal structured ``error`` frame instead of an aborted
    connection.
    """
    # Reserve one slot for the terminal done/error signal in addition to the
    # advertised data-frame window. A producer that emits exactly the maximum
    # number of data frames must still be able to close cleanly.
    queue: asyncio.Queue[tuple[str, Any, int]] = asyncio.Queue(maxsize=SSE_OBSERVER_MAX_FRAMES + 1)
    queued_bytes = 0
    queued_event_frames = 0
    observer_accepting = True
    observer_terminal = False

    def discard_queued_items() -> None:
        nonlocal queued_bytes, queued_event_frames
        while True:
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        queued_bytes = 0
        queued_event_frames = 0

    def force_observer_error(item: BaseException) -> None:
        nonlocal observer_terminal
        if not observer_accepting or observer_terminal:
            return
        observer_terminal = True
        discard_queued_items()
        queue.put_nowait(("observer_error", item, 0))

    def abandon_observer() -> None:
        nonlocal observer_accepting
        observer_accepting = False
        discard_queued_items()
        if observer_started is not None:
            observer_started.set()

    def observer_capacity_exceeded(kind: str, data_bytes: int) -> bool:
        return (
            (kind == "event" and queued_event_frames >= SSE_OBSERVER_MAX_FRAMES)
            or queue.full()
            or queued_bytes + data_bytes > SSE_OBSERVER_MAX_BYTES
        )

    async def enqueue(
        kind: str,
        item: Any,
        *,
        data_bytes: int = 0,
        terminal: bool = False,
    ) -> None:
        nonlocal observer_terminal, queued_bytes, queued_event_frames
        if not observer_accepting or observer_terminal:
            return
        if observer_capacity_exceeded(kind, data_bytes):
            # A synchronous event source can produce a full window without an
            # await. Give an already-running observer one scheduling turn to
            # consume queued work before deciding that it has actually lagged.
            # This does not wait for a slow network client or backpressure the
            # detached runtime beyond that single cooperative handoff.
            await asyncio.sleep(0)
            if not observer_accepting or observer_terminal:
                return
        if observer_capacity_exceeded(kind, data_bytes):
            force_observer_error(
                SseObserverLaggedError(
                    "The live observer fell behind its bounded buffer; "
                    "reconnect from the last received event or use durable history."
                )
            )
            return
        queue.put_nowait((kind, item, data_bytes))
        queued_bytes += data_bytes
        if kind == "event":
            queued_event_frames += 1
        if terminal:
            observer_terminal = True

    def resolve_acceptance(
        error: BaseException | None,
        stage: _MutationAcceptanceStage,
    ) -> None:
        if acceptance is not None and not acceptance.done():
            acceptance.set_result((error, stage))

    async def publish_event(event: Event) -> None:
        if not observer_accepting or observer_terminal:
            return
        try:
            sequence = event_durable_sequence(event)
            if sequence is not None and event.id == public_event_id(sequence):
                public_event = event
            elif sequence is None:
                records = await cayu_app.session_store.query_events(
                    EventQuery(
                        session_id=event.session_id,
                        event_id=event.id,
                        limit=2,
                    )
                )
                if len(records) != 1:
                    raise RuntimeError(
                        "Live event has no unique durable record for public projection."
                    )
                record = records[0]
                public_event = cayu_app._project_persisted_event_record_for_exposure(record).event
            else:
                record = EventRecord(sequence=sequence, event=event)
                public_event = cayu_app._project_persisted_event_record_for_exposure(record).event
            message = event_to_sse_message(public_event)
        except SseEventFrameTooLargeError as exc:
            await enqueue("observer_error", exc, terminal=True)
            return
        await enqueue(
            "event",
            message,
            data_bytes=sse_message_data_bytes(message),
        )

    async def pump() -> None:
        saw_first_event = False
        deferred_cancellation: asyncio.CancelledError | None = None

        async def publish_without_losing_cancellation(event: Event) -> None:
            nonlocal deferred_cancellation
            while True:
                try:
                    await publish_event(event)
                    return
                except asyncio.CancelledError as exc:
                    # The runtime iterator is paused at its yield boundary here.
                    # Preserve the cancellation and retry the bounded observer write;
                    # the main loop reissues it only after resuming the iterator.
                    deferred_cancellation = exc

        async def finish_acceptance_bookkeeping(bookkeeping: Awaitable[None]) -> None:
            """Finish acceptance bookkeeping without swallowing an interrupt.

            It can run after the stream's own operation ended, so it holds a
            lease of its own: application shutdown waits for its store writes,
            and a closed application refuses them.
            """
            nonlocal deferred_cancellation
            admission = cayu_app._admission
            try:
                lease = admission.track()
            except BaseException:
                if inspect.iscoroutine(bookkeeping):
                    bookkeeping.close()
                raise
            try:
                callback_task = asyncio.ensure_future(bookkeeping)
            except BaseException:
                admission.release(lease)
                if inspect.iscoroutine(bookkeeping):
                    bookkeeping.close()
                raise
            callback_task.add_done_callback(lambda _task: admission.release(lease))
            while True:
                try:
                    await asyncio.shield(callback_task)
                except asyncio.CancelledError as exc:
                    if callback_task.cancelled():
                        raise RuntimeError(
                            "Mutation acceptance bookkeeping was cancelled."
                        ) from exc
                    # The detached pump owns this task, so cancellation can arrive
                    # while route-owned bookkeeping is in progress. Let the
                    # one-shot write finish; the caller redelivers cancellation
                    # only after its acceptance boundary is durable.
                    deferred_cancellation = exc
                    continue
                return

        try:
            while True:
                if deferred_cancellation is not None:
                    current_task = asyncio.current_task()
                    if current_task is None:
                        raise deferred_cancellation
                    # Scheduling (rather than immediately throwing) lets anext()
                    # resume through wrapper yield boundaries first. Cancellation is
                    # then delivered at the runtime's next real await (factory,
                    # binding, provider stream, or interruption status check).
                    observe_drive_cancellation()
                    if current_task.cancelling():
                        current_task.uncancel()

                    def redeliver_cancellation(task: asyncio.Task[Any]) -> None:
                        # The runtime can consume the original signal while
                        # resuming (after proving durable interruption ownership).
                        # Do not turn that acknowledged signal into a new cancel
                        # during terminal publication, or count it twice.
                        if cayu_app._session_control.is_emitting_interrupted(session_id, task=task):
                            return
                        task.cancel()

                    asyncio.get_running_loop().call_soon(redeliver_cancellation, current_task)
                    deferred_cancellation = None
                try:
                    event = await anext(event_stream)
                except StopAsyncIteration:
                    if not saw_first_event:
                        resolve_acceptance(
                            RuntimeError("Mutation completed without producing a durable event."),
                            "empty",
                        )
                    break
                except TerminalEventPublicationUncertain as exc:
                    if saw_first_event or after_terminal_publication_uncertain is None:
                        raise
                    try:
                        await finish_acceptance_bookkeeping(
                            after_terminal_publication_uncertain(exc)
                        )
                    except BaseException as callback_error:
                        resolve_acceptance(
                            callback_error,
                            "terminal_uncertainty_acceptance_failed",
                        )
                        raise
                    resolve_acceptance(None, "accepted")
                    await _close_event_stream(event_stream)
                    await enqueue("runtime_error", exc, terminal=True)
                    if deferred_cancellation is not None:
                        raise deferred_cancellation from None
                    return

                is_first_event = not saw_first_event
                saw_first_event = True
                if is_first_event and acceptance is not None:
                    try:
                        if after_first_event is not None:
                            await finish_acceptance_bookkeeping(after_first_event(event))
                    except BaseException as exc:
                        resolve_acceptance(exc, "after_first_event")
                        await _close_event_stream(event_stream)
                        raise
                    else:
                        resolve_acceptance(None, "accepted")

                if on_event is not None:
                    on_event(event)
                await publish_without_losing_cancellation(event)

                if (
                    is_first_event
                    and observer_started is not None
                    and deferred_cancellation is None
                ):
                    try:
                        await observer_started.wait()
                    except asyncio.CancelledError as exc:
                        deferred_cancellation = exc
        except asyncio.CancelledError as exc:
            if not saw_first_event:
                resolve_acceptance(exc, "before_first_event")
            await enqueue("done", None, terminal=True)
            raise
        except BaseExceptionGroup as exc:
            if not saw_first_event:
                resolve_acceptance(exc, "before_first_event")
            await _close_event_stream(event_stream)
            if exception_tree_contains(exc, Exception) and is_containable_cleanup_error(exc):
                await enqueue("runtime_error", exc, terminal=True)
            else:
                await enqueue("done", None, terminal=True)
                raise
        except Exception as exc:
            if not saw_first_event:
                resolve_acceptance(exc, "before_first_event")
            await _close_event_stream(event_stream)
            await enqueue("runtime_error", exc, terminal=True)
        except BaseException as exc:
            if not saw_first_event:
                resolve_acceptance(exc, "before_first_event")
            await _close_event_stream(event_stream)
            await enqueue("done", None, terminal=True)
            raise
        else:
            await enqueue("done", None, terminal=True)

    from cayu.sessions.execution import execution_owner_kind

    with execution_owner_kind("server_stream"):
        pump_task = drive_session(cayu_app, pump())
    _detached_event_pumps.add(pump_task)
    pump_task.add_done_callback(_detached_event_pumps.discard)

    async def observe() -> AsyncIterator[dict[str, str]]:
        nonlocal observer_accepting, queued_bytes, queued_event_frames
        if observer_started is not None:
            observer_started.set()
        try:
            while True:
                kind, item, data_bytes = await queue.get()
                queued_bytes -= data_bytes
                if kind == "event":
                    queued_event_frames -= 1
                    yield item
                    continue
                if kind == "runtime_error":
                    publication_uncertain = isinstance(item, TerminalEventPublicationUncertain)
                    yield _stream_error_sse_message(
                        cayu_app,
                        item,
                        kind="runtime",
                        code=(
                            "terminal_event_publication_uncertain"
                            if publication_uncertain
                            else "runtime_failed"
                        ),
                        retryable=publication_uncertain,
                        session_id=session_id,
                    )
                    return
                if kind == "observer_error":
                    frame_too_large = isinstance(item, SseEventFrameTooLargeError)
                    yield _stream_error_sse_message(
                        cayu_app,
                        item,
                        kind="observer",
                        code=("event_frame_too_large" if frame_too_large else "observer_lagged"),
                        retryable=not frame_too_large,
                        session_id=session_id,
                    )
                    return
                return
        finally:
            abandon_observer()

    if observer_started is None:
        response = EventSourceResponse(observe(), send_timeout=SSE_SEND_TIMEOUT_SECONDS)
    else:
        response = _ObserverLifecycleEventSourceResponse(
            observe(),
            send_timeout=SSE_SEND_TIMEOUT_SECONDS,
            observer_started=observer_started,
        )
    return response, pump_task, abandon_observer


class _BoundedControlPlanePromptBody(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    @field_validator("prompt", check_fields=False)
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        require_durable_json_text(value, "prompt")
        if len(value.encode("utf-8")) > MAX_CONTROL_PLANE_PROMPT_BYTES:
            raise ValueError(
                "prompt exceeds the maximum encoded size of "
                f"{MAX_CONTROL_PLANE_PROMPT_BYTES} bytes."
            )
        return value


class RunBody(_BoundedControlPlanePromptBody):
    title: str | None = Field(default=None, max_length=MAX_SESSION_TITLE_LENGTH)

    @field_validator("title", mode="before")
    @classmethod
    def validate_display_title(cls, value: object) -> str | None:
        return validate_title(value)

    prompt: NonBlankString
    session_id: ReplaySafeSessionId | None = Field(
        default=None,
        description=(
            "Optional caller-selected identity for replay-safe run observation. "
            f"Before the first event, reconnect with `{SSE_REPLAY_START_MARKER_FORMAT}` "
            "using this session ID."
        ),
    )
    agent: NonBlankString = "assistant"
    target: ModelTarget | None = None
    failover: ModelFailoverPolicy | None = None
    causal_budget_id: NonBlankString | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    max_steps: StrictInt | None = Field(default=DEFAULT_MAX_STEPS, ge=1, le=MAX_STEPS)
    limits: RunLimits = Field(default_factory=RunLimits)
    budget_limits: tuple[BudgetLimit, ...] = Field(default_factory=tuple)
    retry_policy: RetryPolicy | None = None
    tool_completion: ToolCompletionPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_disallowed_fields(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and "invocation_origin" in value:
            raise ValueError("invocation_origin is server-owned at the HTTP run boundary.")
        if isinstance(value, Mapping) and "model" in value:
            raise ValueError("model was removed; use target with provider_name and model.")
        return value

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...]:
        return copy_request_budget_limits(value)

    @field_validator("labels", mode="before")
    @classmethod
    def copy_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "labels", allow_reserved=False)


class ExecutionProfileAdoptionBody(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    idempotency_key: PersistableNonBlankString = Field(max_length=256)
    reason: PersistableNonBlankString = Field(max_length=4096)
    requested_by: ResolutionActor | None = None


class ResumeBody(_BoundedControlPlanePromptBody):
    session_id: NonBlankString
    task_worker_id: NonBlankString | None = None
    task_handoff_id: NonBlankString | None = None
    prompt: NonBlankString
    profile_adoption: ExecutionProfileAdoptionBody | None = None
    failover: ModelFailoverPolicy | None = None
    max_steps: StrictInt | None = Field(default=DEFAULT_MAX_STEPS, ge=1, le=MAX_STEPS)
    limits: RunLimits = Field(default_factory=RunLimits)
    budget_limits: tuple[BudgetLimit, ...] = Field(default_factory=tuple)
    retry_policy: RetryPolicy | None = None
    tool_completion: ToolCompletionPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...]:
        return copy_request_budget_limits(value)

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> ResumeBody:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self


def _copy_control_plane_metadata(value: Any, field_name: str = "metadata") -> dict[str, Any]:
    copied = copy_durable_json_object(value, field_name)
    if not json_utf8_size_within_limit(copied, MAX_CONTROL_PLANE_METADATA_BYTES):
        raise ValueError(
            f"{field_name} exceeds the maximum encoded size of "
            f"{MAX_CONTROL_PLANE_METADATA_BYTES} bytes."
        )

    member_count = 0
    pending: list[tuple[dict[str, Any] | list[Any], int]] = [(copied, 1)]
    while pending:
        container, depth = pending.pop()
        if depth > MAX_CONTROL_PLANE_METADATA_NESTING:
            raise ValueError(
                f"{field_name} exceeds the maximum nesting depth of "
                f"{MAX_CONTROL_PLANE_METADATA_NESTING}."
            )
        member_count += len(container)
        if member_count > MAX_CONTROL_PLANE_METADATA_MEMBERS:
            raise ValueError(
                f"{field_name} exceeds the maximum aggregate member count of "
                f"{MAX_CONTROL_PLANE_METADATA_MEMBERS}."
            )
        values = container.values() if type(container) is dict else container
        for item in values:
            if type(item) is dict or type(item) is list:
                pending.append((item, depth + 1))
    return copied


class _BoundedControlPlaneMetadataBody(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    @field_validator("metadata", mode="before", check_fields=False)
    @classmethod
    def copy_metadata(cls, value: Any) -> dict[str, Any]:
        return _copy_control_plane_metadata(value)


class InterruptSessionBody(_BoundedControlPlaneMetadataBody):
    reason: NonBlankString | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    requested_by: ResolutionActor | None = None


class CompactSessionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idempotency_key: PersistableNonBlankString = Field(max_length=256)
    expected_run_epoch: StrictInt = Field(ge=0)
    expected_transcript_cursor: StrictInt = Field(ge=0)
    instructions: NonBlankString | None = Field(
        default=None, max_length=COMPACTION_INSTRUCTIONS_MAX_CHARS
    )
    limits: RunLimits = Field(default_factory=RunLimits)
    budget_limits: tuple[BudgetLimit, ...] = Field(default_factory=tuple)
    requested_by: ResolutionActor | None = None

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...]:
        return copy_request_budget_limits(value)

    @model_validator(mode="after")
    def validate_durable_text(self) -> CompactSessionBody:
        require_durable_json_text(
            self.model_dump(mode="json", exclude={"requested_by"}),
            "CompactSessionBody",
        )
        if self.requested_by is not None:
            require_durable_json_text(
                self.requested_by.model_dump(mode="json", exclude={"claims"}),
                "CompactSessionBody.requested_by",
            )
        return self


class EnqueueSessionMessageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idempotency_key: NonBlankString = Field(max_length=256)
    content: NonBlankString = Field(max_length=SESSION_MESSAGE_CONTENT_MAX_BYTES)
    message: Message | None = None
    delivery_mode: SessionMessageDeliveryMode
    requested_by: ResolutionActor | None = None
    conditions: SessionMessageConditions = Field(default_factory=SessionMessageConditions)

    @field_validator("content")
    @classmethod
    def validate_content_size(cls, value: str) -> str:
        require_durable_json_text(value, "content")
        if len(value.encode("utf-8")) > SESSION_MESSAGE_CONTENT_MAX_BYTES:
            raise ValueError(
                "content exceeds the maximum encoded size of "
                f"{SESSION_MESSAGE_CONTENT_MAX_BYTES} bytes."
            )
        return value

    @field_validator("message")
    @classmethod
    def validate_typed_message(cls, value: Message | None) -> Message | None:
        if value is None:
            return None
        if value.role is not MessageRole.USER:
            raise ValueError("Queued session messages must have the user role.")
        if compact_json_utf8_size(value.model_dump(mode="json")) > (
            SESSION_MESSAGE_CONTENT_MAX_BYTES
        ):
            raise ValueError(
                "message exceeds the maximum encoded size of "
                f"{SESSION_MESSAGE_CONTENT_MAX_BYTES} bytes."
            )
        return value

    @model_validator(mode="after")
    def validate_durable_text(self) -> EnqueueSessionMessageBody:
        require_durable_json_text(
            self.model_dump(mode="json", exclude={"requested_by"}),
            "EnqueueSessionMessageBody",
        )
        if self.requested_by is not None:
            require_durable_json_text(
                self.requested_by.model_dump(mode="json", exclude={"claims"}),
                "EnqueueSessionMessageBody.requested_by",
            )
        return self


class SessionMessageActionBody(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    session_instance_id: str = Field(min_length=1, max_length=512)
    idempotency_key: str = Field(min_length=1, max_length=256)
    expected_revision: str = Field(pattern=r"^[0-9a-f]{64}$")


class SessionMessageSourceBody(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    include_transcript_digest: StrictBool = False
    include_checkpoint_digest: StrictBool = False


class CloseSessionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: NonBlankString = Field(
        max_length=4096, description="Why the session is closed, recorded with it."
    )
    closed_by: ResolutionActor | None = Field(
        default=None,
        description="Who closed it; only without authentication, which otherwise names the caller.",
    )
    waiting_on: NonBlankString | None = Field(
        default=None,
        description="An approval or input ID the session must still wait on to be closed.",
    )


class DeleteSessionsBody(BaseModel):
    """Which sessions to delete (as `GET /sessions` filters them), and how."""

    model_config = ConfigDict(extra="forbid")

    labels: dict[str, str] = Field(default_factory=dict)
    agent_name: NonBlankString | None = None
    task_id: NonBlankString | None = None
    status: SessionStatus | None = None
    close_reason: NonBlankString | None = Field(
        default=None,
        max_length=4096,
        description="Close each unfinished session with this reason first; without it they stay.",
    )
    max_sessions: int = Field(
        default=MAX_BULK_SESSION_DELETIONS, ge=1, le=MAX_BULK_SESSION_DELETIONS
    )
    after: NonBlankString | None = Field(
        default=None,
        max_length=8192,
        description="A previous answer's `next_after`: examine the matches after it.",
    )


class UpdateSessionLabelsBody(BaseModel):
    # Required + extra="forbid": a missing/typo'd key must 422, never silently replace
    # all labels with {} (these are full-replacement mutations).
    model_config = ConfigDict(extra="forbid")

    labels: dict[str, str]


class UpdateSessionMetadataBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: dict[str, Any] = Field(
        description=(
            "Complete replacement for user-authored session metadata. Cayu-owned "
            "entries are preserved by the store and must not be supplied."
        )
    )


class SessionCostBody(BaseModel):
    pricing: PriceBook
    currency: NonBlankString = "USD"


class SessionsSummaryBody(BaseModel):
    pricing: PriceBook | None = None
    currency: NonBlankString = "USD"


class TaskHoldBody(BaseModel):
    reason: NonBlankString | None = None
    payload: dict[str, Any] | None = None


class HumanReviewLongFieldBody(BaseModel):
    """The reference of the view that lists the long field, and the field's key."""

    model_config = ConfigDict(extra="forbid")

    review_reference: HumanReviewReference
    key: str = Field(min_length=1, max_length=64)


class ToolApprovalBody(_BoundedControlPlaneMetadataBody):
    """Body for resolving a pending tool approval.

    ``max_steps``, ``limits``, ``budget_limits``, and ``retry_policy`` default
    to ``None``: the resumed run inherits the original run's configuration
    persisted on the pending approval. Explicit values are accepted only when
    they preserve the invocation's frozen execution profile.
    """

    review_reference: HumanReviewReference | None = None
    session_id: NonBlankString
    task_worker_id: NonBlankString | None = None
    task_handoff_id: NonBlankString | None = None
    approval_id: NonBlankString
    tool_round_id: NonBlankString
    tool_call_id: NonBlankString
    decision: ToolApprovalDecision
    arguments: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Replacement arguments for the gating call, approved with changes; "
            "requires decision=approve."
        ),
    )
    reason: NonBlankString | None = None
    knowledge_seen: KnowledgeSeen = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    resolved_by: ResolutionActor | None = None
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    budget_limits: tuple[BudgetLimit, ...] | None = None
    retry_policy: RetryPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None
    profile_adoption: ExecutionProfileAdoptionBody | None = Field(
        default=None,
        description=(
            "Adopt the current execution profile if it changed while the approval was "
            "pending, for example after an upgrade. The application's "
            "ExecutionProfilePolicy decides."
        ),
    )

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...] | None:
        if value is None:
            return None
        return copy_request_budget_limits(value)

    @field_validator("arguments", mode="before")
    @classmethod
    def copy_arguments(cls, value: Any) -> dict[str, Any] | None:
        return None if value is None else _copy_control_plane_metadata(value, "arguments")

    @model_validator(mode="after")
    def validate_approved_arguments(self) -> ToolApprovalBody:
        if self.arguments is not None and self.decision is not ToolApprovalDecision.APPROVE:
            raise ValueError("Approved arguments require decision=approve.")
        if self.knowledge_seen is not None and self.decision is not ToolApprovalDecision.APPROVE:
            raise ValueError("knowledge_seen requires decision=approve.")
        if self.arguments is not None and self.review_reference is not None:
            raise ValueError("Approval cannot change the arguments of a human-reviewed proposal.")
        return self

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> ToolApprovalBody:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self


class ProviderOperationResolutionBody(_BoundedControlPlaneMetadataBody):
    """Explicit retry-or-fail disposition for unavailable provider work."""

    session_id: NonBlankString
    task_worker_id: NonBlankString | None = None
    task_handoff_id: NonBlankString | None = None
    stage_id: NonBlankString = Field(max_length=256)
    expected_run_epoch: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    action: ProviderOperationResolutionAction
    reason: NonBlankString | None = Field(default=None, max_length=4096)
    metadata: dict[str, Any] = Field(default_factory=dict)
    resolved_by: ResolutionActor | None = None

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: Any) -> dict[str, Any]:
        bounded = _copy_control_plane_metadata(value)
        return copy_provider_operation_resolution_metadata(bounded)

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> ProviderOperationResolutionBody:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self


class ToolApprovalRecoveryBody(_BoundedControlPlaneMetadataBody):
    """Body for recovering an approved tool call with an unknown result.

    ``max_steps``, ``limits``, ``budget_limits``, and ``retry_policy`` default
    to ``None``: the resumed run inherits the original run's configuration
    persisted on the pending approval. Explicit values are accepted only when
    they preserve the invocation's frozen execution profile.
    """

    review_reference: HumanReviewReference | None = None
    session_id: NonBlankString
    task_worker_id: NonBlankString | None = None
    task_handoff_id: NonBlankString | None = None
    approval_id: NonBlankString
    tool_round_id: NonBlankString
    tool_call_id: NonBlankString
    outcome: ToolApprovalRecoveryOutcome
    message: NonBlankString
    structured: dict[str, Any] | None = None
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    reason: NonBlankString | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    resolved_by: ResolutionActor | None = None
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    budget_limits: tuple[BudgetLimit, ...] | None = None
    retry_policy: RetryPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...] | None:
        if value is None:
            return None
        return copy_request_budget_limits(value)

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> ToolApprovalRecoveryBody:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self


class ToolRoundRecoveryBody(_BoundedControlPlaneMetadataBody):
    """Body for recovering a crashed ordinary tool call with an operator outcome.

    ``max_steps``, ``limits``, ``budget_limits``, and ``retry_policy`` default
    to ``None``, which restores the configuration persisted with the pending
    tool round. An explicit value is accepted only when it preserves the
    invocation's frozen execution profile.
    """

    session_id: NonBlankString
    task_worker_id: NonBlankString | None = None
    task_handoff_id: NonBlankString | None = None
    round_id: NonBlankString
    tool_call_id: NonBlankString
    outcome: ToolApprovalRecoveryOutcome
    message: NonBlankString
    structured: dict[str, Any] | None = None
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    reason: NonBlankString | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    resolved_by: ResolutionActor | None = None
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    budget_limits: tuple[BudgetLimit, ...] | None = None
    retry_policy: RetryPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...] | None:
        if value is None:
            return None
        return copy_request_budget_limits(value)

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> ToolRoundRecoveryBody:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self


class UserInputResolveBody(_BoundedControlPlaneMetadataBody):
    """Body for answering a session paused by ``ask_user``.

    ``max_steps``, ``limits``, ``budget_limits``, and ``retry_policy`` default to ``None``: the
    resumed run inherits the original run's configuration persisted on the pending user input.
    Explicit values are accepted only when they preserve the invocation's frozen execution
    profile.
    """

    review_reference: HumanReviewReference | None = None
    session_id: NonBlankString
    task_worker_id: NonBlankString | None = None
    task_handoff_id: NonBlankString | None = None
    input_id: NonBlankString
    answer: NonBlankString
    structured: dict[str, Any] | None = None
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    resolved_by: ResolutionActor | None = None
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    budget_limits: tuple[BudgetLimit, ...] | None = None
    retry_policy: RetryPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...] | None:
        if value is None:
            return None
        return copy_request_budget_limits(value)

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> UserInputResolveBody:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self


class UserInputRecoveryBody(_BoundedControlPlaneMetadataBody):
    """Body for recovering a user-input round stuck on ``manual_recovery_required``.

    ``max_steps``, ``limits``, ``budget_limits``, and ``retry_policy`` default to ``None``: the
    resumed run inherits the original run's configuration persisted on the pending user input.
    Explicit values are accepted only when they preserve the invocation's frozen execution
    profile.
    """

    review_reference: HumanReviewReference | None = None
    answer_review_reference: HumanReviewReference | None = None
    session_id: NonBlankString
    task_worker_id: NonBlankString | None = None
    task_handoff_id: NonBlankString | None = None
    input_id: NonBlankString
    answer: NonBlankString
    tool_call_id: NonBlankString
    outcome: ToolApprovalRecoveryOutcome
    message: NonBlankString
    structured: dict[str, Any] | None = None
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    reason: NonBlankString | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    resolved_by: ResolutionActor | None = None
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    budget_limits: tuple[BudgetLimit, ...] | None = None
    retry_policy: RetryPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...] | None:
        if value is None:
            return None
        return copy_request_budget_limits(value)

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> UserInputRecoveryBody:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self


def _request_actor(
    auth_context: AuthContext | None,
    body_actor: ResolutionActor | None,
    *,
    field_name: Literal["requested_by", "resolved_by"],
) -> ResolutionActor | None:
    """Derive a typed operator actor for an authenticated control-plane route.

    With auth configured, provenance comes from the verified caller and a
    body-supplied actor is rejected loudly (mirroring the reserved ``cayu:``
    label rejection) — a silent override would let clients believe they
    recorded an actor the audit trail replaced. Open-access bodies are accepted
    but re-stamped ``source="request"``, so a request can never claim
    server-verified (``http_auth``) or system provenance.
    """
    if auth_context is not None:
        if body_actor is not None:
            raise HTTPException(
                status_code=400,
                detail=f"{field_name} is derived from the authenticated caller and "
                "cannot be supplied in the request body.",
            )
        try:
            return ResolutionActor(
                subject=auth_context.subject,
                tenant=auth_context.tenant,
                source=ResolutionActorSource.HTTP_AUTH,
                claims=_resolution_actor_claims(auth_context),
            )
        except ValueError as exc:
            # AuthContext.subject is unconstrained, so an auth backend can hand
            # back a reserved ``cayu:``-prefixed subject; surface that as a
            # clean 400 instead of an unhandled 500.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if body_actor is None:
        return None
    try:
        return ResolutionActor(
            subject=body_actor.subject,
            tenant=body_actor.tenant,
            source=ResolutionActorSource.REQUEST,
            claims=body_actor.claims,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _request_resolution_actor(
    auth_context: AuthContext | None,
    body_resolved_by: ResolutionActor | None,
) -> ResolutionActor | None:
    return _request_actor(auth_context, body_resolved_by, field_name="resolved_by")


def _request_profile_adoption(
    auth_context: AuthContext | None,
    body: ExecutionProfileAdoptionBody | None,
) -> ExecutionProfileAdoptionIntent | None:
    """Build an adoption intent whose actor is the verified caller when auth is on."""
    if body is None:
        return None
    requested_by = _request_actor(auth_context, body.requested_by, field_name="requested_by")
    if requested_by is None:
        raise HTTPException(
            status_code=400,
            detail="profile_adoption.requested_by is required when authentication is not configured.",
        )
    return ExecutionProfileAdoptionIntent(
        idempotency_key=body.idempotency_key,
        reason=body.reason,
        requested_by=requested_by,
    )


def _request_interruption_actor(
    auth_context: AuthContext | None,
    body_requested_by: ResolutionActor | None,
) -> ResolutionActor | None:
    return _request_actor(auth_context, body_requested_by, field_name="requested_by")


def _serialize_event_record(cayu_app: Any, record: EventRecord) -> dict[str, Any]:
    public_record = cayu_app._project_persisted_event_record_for_exposure(record)
    event = public_record.event
    # Keep projected controls and aliases intact. Only mask credential shapes
    # in the payload here, since short registered secrets can overlap controls.
    return copy_json_value(
        {
            "sequence": public_record.sequence,
            "id": event.id,
            "type": str(event.type),
            "session_id": event.session_id,
            "interaction_id": event.interaction_id,
            "agent_name": event.agent_name,
            "environment_name": event.environment_name,
            "workflow_name": event.workflow_name,
            "tool_name": event.tool_name,
            "payload": redact_inspection_value(event.payload),
            "timestamp": event.timestamp.isoformat(),
        },
        "event",
    )


def _serialize_pending_action(
    cayu_app: Any,
    action: PendingActionRecord,
) -> dict[str, Any]:
    """Project an event-derived action without publishing its private discriminator."""

    payload = _redact_control_plane_values(
        cayu_app,
        action.model_dump(
            mode="json",
            exclude={"session", "event"},
        ),
        "pending_action",
        preserve_string_fields={"kind", "policy_evidence", "attention_id"},
        untrusted_container_fields={"arguments"},
    )
    payload["id"] = f"{public_event_id(action.event.sequence)}:{action.kind.value}"
    if action.approval_context is not None:
        # The effect and policy kind are closed vocabularies the model validated, not text
        # that can hold a secret; a secret that happens to equal one must not turn them
        # into a value their schema refuses. Labels and tool names stay redacted.
        payload["approval_context"]["tool_effect"] = action.approval_context.tool_effect
        payload["approval_context"]["policy"] = action.approval_context.policy
    if action.decision is not None:
        payload["decision"]["decision"] = action.decision.decision.value  # Closed too.
    if action.delegated_action is not None:
        # This is navigation to the child-owned action, not a copied resolution
        # authority. Use the same session alias as the child inspection routes;
        # generic text redaction can turn a generated ID into an unusable link.
        payload["delegated_action"]["child_session_id"] = cayu_app.project_session_id_for_exposure(
            action.delegated_action.child_session_id
        )
    for response_field, event_field in (
        ("approval_id", "approval_id"),
        ("input_id", "input_id"),
        ("round_id", "tool_round_id"),
        ("tool_call_id", "tool_call_id"),
    ):
        private_value = getattr(action, response_field)
        if private_value is None:
            payload[response_field] = None
            continue
        reference = action.source_linkage.get(event_field)
        if reference is None:
            # Checkpoint-derived recovery state can lack schema-owned linkage in
            # its bounded source event. It remains visible for diagnosis, but is
            # intentionally non-actionable rather than exposing private linkage.
            payload[response_field] = None
            continue
        if type(reference) is not _PendingActionSourceLinkage or not reference.matches(
            action.session, private_value
        ):
            raise RuntimeError(
                f"Pending action {response_field} disagrees with its durable event authority."
            )
        payload[response_field] = public_event_linkage_id(reference.sequence, event_field)
    payload["session"] = _serialize_session_base(cayu_app, action.session)
    payload["event"] = _serialize_event_record(cayu_app, action.event)
    deadline = action.session.execution_deadline
    payload["execution_deadline"] = None if deadline is None else deadline.model_dump(mode="json")
    return payload


_SUPERVISION_LINKAGE_FIELDS = (
    "model_step_id",
    "model_attempt_id",
    "tool_round_id",
    "approval_id",
    "input_id",
    "queue_id",
    "interruption_request_id",
)


def _supervision_event_query_from_request(body: SupervisionEventsRequest) -> SupervisionEventQuery:
    """Carry every request field into the store query; only ``session_filter`` is renamed.

    The query forbids unknown fields, so a request field without a query
    counterpart fails loudly instead of being dropped from the filter.
    """

    fields = {name: getattr(body, name) for name in type(body).model_fields}
    fields["sessions"] = fields.pop("session_filter")
    return SupervisionEventQuery(**fields)


def _serialize_supervision_event(
    cayu_app: Any,
    event: SupervisionEvent,
    anchor: EventRecord,
) -> dict[str, Any]:
    """Expose one touch without publishing private linkage or session identity.

    Linkage becomes an event-scoped alias only when the server's alias resolver
    returns that exact value from the anchor event, so every alias resolves;
    other linkage is withheld.
    """

    text = _redact_control_plane_values(
        cayu_app,
        {
            "agent_name": event.agent_name,
            "environment_name": event.environment_name,
            "release_id": event.release_id,
            "tool_name": event.tool_name,
            "reason": event.reason,
            "actor": (
                None
                if event.actor is None
                else event.actor.model_dump(mode="json", exclude={"claims"})
            ),
        },
        "supervision_event",
        preserve_string_fields={"source"},
    )
    linkage = {
        field: (
            public_event_linkage_id(anchor.sequence, field)
            if (value := getattr(event, field)) is not None
            and private_event_linkage_value(anchor.event, field_name=field) == value
            else None
        )
        for field in _SUPERVISION_LINKAGE_FIELDS
    }
    return {
        "supervision_id": event.supervision_id,
        "kind": event.kind.value,
        "outcome": event.outcome.value,
        "event_id": public_event_id(event.sequence),
        "session_id": cayu_app.project_session_id_for_exposure(event.session_id),
        "parent_session_id": (
            None
            if event.parent_session_id is None
            else cayu_app.project_session_id_for_exposure(event.parent_session_id)
        ),
        "forked": event.forked,
        "execution_profile_fingerprint": event.execution_profile_fingerprint,
        "release_snapshot_root": event.release_snapshot_root,
        "tool_call_count": len(event.tool_call_ids),
        "message_origin": None if event.message_origin is None else event.message_origin.value,
        # Notification identity and content-free digests, never resolution authority.
        "attention_id": event.attention_id,
        "attention_state": event.attention_state,
        "approval_revision": (
            None if event.approval_revision is None else event.approval_revision.model_dump()
        ),
        "arguments_revision": (
            None
            if event.arguments_revision is None
            else event.arguments_revision.model_dump(mode="json")
        ),
        "authorization_grant_id": event.authorization_grant_id,
        "authorization_grant_role": (
            None if event.authorization_grant_role is None else event.authorization_grant_role.value
        ),
        "requested_at": event.requested_at,
        "resolved_at": event.resolved_at,
        "usage": None if event.usage is None else event.usage.model_dump(mode="json"),
        **text,
        **linkage,
    }


def _serialize_interaction_record(cayu_app: Any, record: EventRecord) -> dict[str, Any]:
    public_record = cayu_app._project_persisted_event_record_for_exposure(record)
    event = public_record.event
    interaction_id = event.interaction_id
    if interaction_id is None:
        raise RuntimeError("Interaction lifecycle event has no interaction identity.")
    evidence = InteractionSummaryEvidence.model_validate(event.payload)
    terminal = event.type in INTERACTION_TERMINAL_EVENT_TYPES
    return copy_json_value(
        {
            "interaction_id": interaction_id,
            "session_id": event.session_id,
            **evidence.model_dump(mode="json"),
            "start_event_sequence": evidence.start_event_sequence or public_record.sequence,
            "terminal_event_id": event.id if terminal else None,
            "terminal_event_sequence": public_record.sequence if terminal else None,
            "updated_at": event.timestamp.isoformat(),
        },
        "interaction",
    )


def _serialize_session_outcome(cayu_app: Any, outcome: SessionOutcome) -> dict[str, Any]:
    return {
        "session_id": cayu_app.project_session_id_for_exposure(outcome.session_id),
        "status": outcome.status.value,
        "reason": _redact_control_plane_json(
            cayu_app,
            outcome.reason,
            "session_outcome.reason",
        ),
        "details": _redact_control_plane_json(
            cayu_app,
            outcome.details,
            "session_outcome.details",
        ),
        "retry": _redact_control_plane_json(
            cayu_app,
            outcome.retry,
            "session_outcome.retry",
        ),
        "terminal_event": (
            None
            if outcome.terminal_event is None
            else _serialize_event_record(cayu_app, outcome.terminal_event)
        ),
        "latest_retry_event": (
            None
            if outcome.latest_retry_event is None
            else _serialize_event_record(cayu_app, outcome.latest_retry_event)
        ),
    }


def _serialize_session_base(
    cayu_app: Any,
    session: Session | PendingActionSession,
) -> dict[str, Any]:
    # Shared list-view fields. The list endpoint omits the (potentially large,
    # unbounded) per-session metadata; callers fetch a single session to get it.
    payload = _redact_control_plane_values(
        cayu_app,
        {
            "id": session.id,
            "status": session.status.value,
            "agent_name": session.agent_name,
            "provider_name": session.provider_name,
            "model": session.model,
            "parent_session_id": session.parent_session_id,
            "causal_budget_id": session.causal_budget_id,
            "runtime_name": session.runtime_name,
            "runtime_version": session.runtime_version,
            "environment_name": session.environment_name,
            "created_at": session.created_at.isoformat(),
            "updated_at": session.updated_at.isoformat(),
            "labels": session.labels,
        },
        "session",
        preserve_string_fields={"created_at", "status", "updated_at"},
        untrusted_container_fields={"labels"},
    )
    payload["id"] = cayu_app.project_session_id_for_exposure(session.id)
    payload["runtime_build_provenance"] = session.runtime_build_provenance.model_dump(mode="json")
    payload["parent_session_id"] = (
        None
        if session.parent_session_id is None
        else cayu_app.project_session_id_for_exposure(session.parent_session_id)
    )
    payload["causal_budget_id"] = cayu_app.project_causal_budget_id_for_exposure(
        session.causal_budget_id,
        session_ids=(
            session.id,
            *(() if session.parent_session_id is None else (session.parent_session_id,)),
        ),
    )
    return payload


def _serialize_causal_budget_usage_summary(
    cayu_app: Any,
    summary: CausalBudgetUsageSummary,
) -> dict[str, Any]:
    payload = summary.model_dump()
    payload["causal_budget_id"] = cayu_app.project_causal_budget_id_for_exposure(
        summary.causal_budget_id,
        session_ids=summary.session_ids,
    )
    payload["session_ids"] = [
        cayu_app.project_session_id_for_exposure(session_id) for session_id in summary.session_ids
    ]
    payload["session_summaries"] = [
        _serialize_session_usage_summary(cayu_app, session_summary)
        for session_summary in summary.session_summaries
    ]
    return payload


def _serialize_session_usage_summary(
    cayu_app: Any,
    summary: SessionUsageSummary,
) -> dict[str, Any]:
    return {
        **summary.model_dump(),
        "session_id": cayu_app.project_session_id_for_exposure(summary.session_id),
    }


def _serialize_causal_budget_cost_summary(
    cayu_app: Any,
    summary: CausalBudgetCostSummary,
) -> dict[str, Any]:
    payload = summary.model_dump(mode="json")
    payload["causal_budget_id"] = cayu_app.project_causal_budget_id_for_exposure(
        summary.causal_budget_id,
        session_ids=summary.session_ids,
    )
    payload["session_ids"] = [
        cayu_app.project_session_id_for_exposure(session_id) for session_id in summary.session_ids
    ]
    payload["session_costs"] = [
        _serialize_session_cost_summary(cayu_app, session_cost)
        for session_cost in summary.session_costs
    ]
    return payload


def _serialize_session_cost_summary(
    cayu_app: Any,
    summary: SessionCostSummary,
) -> dict[str, Any]:
    return {
        **summary.model_dump(mode="json"),
        "session_id": cayu_app.project_session_id_for_exposure(summary.session_id),
    }


def _serialize_session(cayu_app: Any, session: Session) -> dict[str, Any]:
    public_metadata = {
        key: value
        for key, value in session.metadata.items()
        if key not in {RUNTIME_BUILD_PROVENANCE_METADATA_KEY, RUN_LINEAGE_METADATA_KEY}
    }
    return {
        **_serialize_session_base(cayu_app, session),
        "metadata": _redact_control_plane_json(
            cayu_app,
            public_metadata,
            "session.metadata",
        ),
    }


def _serialize_session_detail(cayu_app: Any, session: Session) -> dict[str, Any]:
    return {
        **_serialize_session(cayu_app, session),
        "invocation": {
            "schema_version": session.invocation.schema_version,
            "origin": {
                "trust": session.invocation.origin.trust.value,
                "subject": _redact_control_plane_json(
                    cayu_app,
                    session.invocation.origin.subject,
                    "session.invocation.origin.subject",
                ),
                "tenant": _redact_control_plane_json(
                    cayu_app,
                    session.invocation.origin.tenant,
                    "session.invocation.origin.tenant",
                ),
            },
            "root_invocation_id": session.invocation.root_invocation_id,
            "root_session_id": cayu_app.project_session_id_for_exposure(
                session.invocation.root_session_id
            ),
            "source": session.invocation.source.value,
        },
    }


def _serialize_session_topology_node(
    cayu_app: Any,
    node: SessionTopologyNode,
) -> dict[str, Any]:
    payload = _redact_control_plane_values(
        cayu_app,
        {
            "id": node.id,
            "agent_name": node.agent_name,
            "provider_name": node.provider_name,
            "model": node.model,
            "parent_session_id": node.parent_session_id,
            "causal_budget_id": node.causal_budget_id,
            "runtime_name": node.runtime_name,
            "runtime_version": node.runtime_version,
            "environment_name": node.environment_name,
            "status": node.status.value,
            "created_at": node.created_at.isoformat(),
            "updated_at": node.updated_at.isoformat(),
            "last_activity_at": node.last_activity_at.isoformat(),
        },
        "session_topology.node",
        preserve_string_fields={
            "created_at",
            "last_activity_at",
            "status",
            "updated_at",
        },
    )
    payload["runtime_build_provenance"] = node.runtime_build_provenance.model_dump(mode="json")
    return payload


def _require_safe_session_topology_authority(
    cayu_app: Any,
    result: SessionTopologyStoreResult,
) -> None:
    """Fail closed when redaction would corrupt graph identity or linkage."""

    nodes = (
        result.focus,
        *result.ancestors,
        *result.expanded_parents,
        *(child for branch in result.branches for child in branch.children),
    )
    structural_values: set[str] = set()
    for node in nodes:
        structural_values.add(node.id)
        structural_values.add(node.causal_budget_id)
        if node.parent_session_id is not None:
            structural_values.add(node.parent_session_id)
    structural_values.update(branch.parent_session_id for branch in result.branches)
    for value in structural_values:
        redacted = _redact_control_plane_json(
            cayu_app,
            value,
            "session_topology.authority",
        )
        if type(redacted) is not str or redacted != value:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Session topology identity cannot cross the configured redaction boundary."
                ),
            )


def _require_safe_usage_session_authority(
    cayu_app: Any,
    result: UsageRollupStoreResult,
) -> None:
    """Fail closed when redaction would corrupt per-session usage identity."""

    session_ids = (
        []
        if result.session_breakdown is None
        else [group.session_id for group in result.session_breakdown.groups]
    )
    if result.reported_costs is not None:
        session_ids.extend(row.session_id for row in result.reported_costs.records)
    for session_id in session_ids:
        redacted = _redact_control_plane_json(
            cayu_app,
            session_id,
            "usage_rollup.session_id",
        )
        if type(redacted) is not str or redacted != session_id:
            raise HTTPException(
                status_code=409,
                detail=("Usage session identity cannot cross the configured redaction boundary."),
                headers={"Cache-Control": "private, no-store"},
            )


def _session_usage_etag(snapshot: UsageAccountingSnapshot) -> str:
    # Usage changes only when a usage-bearing event is appended (advancing the
    # accounted sequence) or accounting evidence is deleted (advancing the
    # generation), so the pair identifies one exact summary.
    return f'"usage-{snapshot.generation}-{snapshot.through_sequence}"'


def _serialize_session_cursor(cayu_app: Any, cursor: str | None) -> str | None:
    """Return a pagination cursor only when its keyset authority is secret-free."""

    if cursor is None:
        return None
    redacted_cursor = _redact_control_plane_json(
        cayu_app,
        cursor,
        "session_cursor",
    )
    if type(redacted_cursor) is not str or redacted_cursor != cursor:
        raise HTTPException(
            status_code=409,
            detail=(
                "Session pagination cannot continue because its cursor authority "
                "contains a configured workload secret."
            ),
        )
    try:
        _, session_id = decode_session_cursor(cursor)
    except ValueError:
        # SessionStore cursors are intentionally opaque. Built-in stores use
        # encode_session_cursor(), which lets us inspect embedded authority,
        # while custom stores may return any secret-free portable token.
        return cursor
    redacted_session_id = _redact_control_plane_json(
        cayu_app,
        session_id,
        "session_cursor.session_id",
    )
    if type(redacted_session_id) is not str or redacted_session_id != session_id:
        # Redacting the ID inside the cursor would change its keyset position and
        # silently skip or duplicate sessions. Reject the legacy authority until
        # the server has a configured opaque cursor codec.
        raise HTTPException(
            status_code=409,
            detail=(
                "Session pagination cannot continue because its cursor authority "
                "contains a configured workload secret."
            ),
        )
    return cursor


def _serialize_session_topology_cursor(
    cayu_app: Any,
    cursor: str | None,
    *,
    parent_session_id: str,
) -> str | None:
    """Project a parent-bound topology cursor only when its authority is safe."""

    if cursor is None:
        return None
    redacted_cursor = _redact_control_plane_json(
        cayu_app,
        cursor,
        "session_topology.cursor",
    )
    if type(redacted_cursor) is not str or redacted_cursor != cursor:
        raise HTTPException(
            status_code=409,
            detail=(
                "Session topology cannot continue because its cursor authority "
                "contains a configured workload secret."
            ),
        )
    try:
        _, child_session_id = decode_session_topology_cursor(
            cursor,
            parent_session_id=parent_session_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail="The session store returned an invalid topology cursor.",
        ) from exc
    for field_name, value in (
        ("parent_session_id", parent_session_id),
        ("child_session_id", child_session_id),
    ):
        redacted_value = _redact_control_plane_json(
            cayu_app,
            value,
            f"session_topology.cursor.{field_name}",
        )
        if type(redacted_value) is not str or redacted_value != value:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Session topology cannot continue because its cursor authority "
                    "contains a configured workload secret."
                ),
            )
    return cursor


def _task_topology_nodes(
    result: TaskTopologyStoreResult,
) -> tuple[TaskTopologyNode, ...]:
    nodes_by_id: dict[str, TaskTopologyNode] = {}
    for node in (
        *result.expanded_parents,
        *(task for branch in result.session_branches for task in branch.tasks),
        *(task for branch in result.child_branches for task in branch.children),
    ):
        nodes_by_id.setdefault(node.id, node)
    return tuple(nodes_by_id.values())


def _require_safe_task_topology_authority(
    cayu_app: Any,
    result: TaskTopologyStoreResult,
) -> None:
    """Fail closed when redaction would corrupt task identity or linkage."""

    structural_values: set[str] = set()
    for node in _task_topology_nodes(result):
        structural_values.add(node.id)
        if node.session_id is not None:
            structural_values.add(node.session_id)
        if node.parent_task_id is not None:
            structural_values.add(node.parent_task_id)
    structural_values.update(branch.session_id for branch in result.session_branches)
    structural_values.update(branch.parent_task_id for branch in result.child_branches)
    for value in structural_values:
        redacted = _redact_control_plane_json(
            cayu_app,
            value,
            "task_topology.authority",
        )
        if type(redacted) is not str or redacted != value:
            raise HTTPException(
                status_code=409,
                detail=("Task topology identity cannot cross the configured redaction boundary."),
            )


def _serialize_task_topology_node(
    cayu_app: Any,
    node: TaskTopologyNode,
) -> dict[str, Any]:
    serialized = _redact_control_plane_values(
        cayu_app,
        {
            "id": node.id,
            "type": node.type,
            "title": node.title,
            "status": node.status.value,
            "status_reason": node.status_reason,
            "session_id": node.session_id,
            "parent_task_id": node.parent_task_id,
            "assigned_agent_name": node.assigned_agent_name,
            "created_at": node.created_at.isoformat(),
            "updated_at": node.updated_at.isoformat(),
        },
        "task_topology.node",
        preserve_string_fields={"created_at", "status", "updated_at"},
    )
    truncated_fields = set(node.truncated_fields)
    for field_name in (
        "type",
        "title",
        "assigned_agent_name",
        "status_reason",
    ):
        value = serialized[field_name]
        if value is not None and len(value.encode("utf-8")) > (
            TASK_TOPOLOGY_MAX_DISPLAY_TEXT_BYTES
        ):
            # Replacing a short secret with the redaction marker can enlarge a
            # field beyond the store projection's bound. Omit it truthfully
            # rather than letting post-redaction output escape that ceiling.
            serialized[field_name] = None
            truncated_fields.add(field_name)
    canonical_fields = ("type", "title", "assigned_agent_name", "status_reason")
    serialized["truncated_fields"] = [
        field_name for field_name in canonical_fields if field_name in truncated_fields
    ]
    return serialized


def _serialize_task_topology_cursor(
    cayu_app: Any,
    cursor: str | None,
    *,
    scope_kind: Literal["session", "parent_task"],
    scope_id: str,
) -> str | None:
    if cursor is None:
        return None
    redacted_cursor = _redact_control_plane_json(
        cayu_app,
        cursor,
        "task_topology.cursor",
    )
    if type(redacted_cursor) is not str or redacted_cursor != cursor:
        raise HTTPException(
            status_code=409,
            detail=(
                "Task topology cannot continue because its cursor authority "
                "contains a configured workload secret."
            ),
        )
    try:
        _, task_id = decode_task_topology_cursor(
            cursor,
            scope_kind=scope_kind,
            scope_id=scope_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail="The task store returned an invalid topology cursor.",
        ) from exc
    for field_name, value in (("scope_id", scope_id), ("task_id", task_id)):
        redacted = _redact_control_plane_json(
            cayu_app,
            value,
            f"task_topology.cursor.{field_name}",
        )
        if type(redacted) is not str or redacted != value:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Task topology cannot continue because its cursor authority "
                    "contains a configured workload secret."
                ),
            )
    return cursor


def _serialize_task_topology_projection(
    cayu_app: Any,
    result: TaskTopologyStoreResult | None,
    *,
    status: Literal["available", "not_configured", "unsupported"],
) -> dict[str, Any]:
    if result is None:
        return {
            "status": status,
            "observed_at": None,
            "session_branches": [],
            "expanded_parents": [],
            "child_branches": [],
            "unique_node_count": 0,
        }
    return {
        "status": "available",
        "observed_at": result.observed_at,
        "session_branches": [
            {
                "session_id": branch.session_id,
                "tasks": [_serialize_task_topology_node(cayu_app, task) for task in branch.tasks],
                "next_cursor": _serialize_task_topology_cursor(
                    cayu_app,
                    branch.next_cursor,
                    scope_kind="session",
                    scope_id=branch.session_id,
                ),
                "has_more": branch.has_more,
            }
            for branch in result.session_branches
        ],
        "expanded_parents": [
            _serialize_task_topology_node(cayu_app, node) for node in result.expanded_parents
        ],
        "child_branches": [
            {
                "parent_task_id": branch.parent_task_id,
                "children": [
                    _serialize_task_topology_node(cayu_app, child) for child in branch.children
                ],
                "next_cursor": _serialize_task_topology_cursor(
                    cayu_app,
                    branch.next_cursor,
                    scope_kind="parent_task",
                    scope_id=branch.parent_task_id,
                ),
                "has_more": branch.has_more,
            }
            for branch in result.child_branches
        ],
        "unique_node_count": len(_task_topology_nodes(result)),
    }


def _execution_topology_edges(
    session_result: SessionTopologyStoreResult,
    task_result: TaskTopologyStoreResult | None,
) -> list[dict[str, Any]]:
    session_nodes_by_id: dict[str, SessionTopologyNode] = {}
    for node in (
        session_result.focus,
        *session_result.ancestors,
        *session_result.expanded_parents,
        *(child for branch in session_result.branches for child in branch.children),
    ):
        session_nodes_by_id.setdefault(node.id, node)

    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def append_edge(
        kind: Literal["session_parent", "task_parent", "task_session"],
        source_id: str,
        target_id: str,
        *,
        target_loaded: bool,
    ) -> None:
        key = (kind, source_id, target_id)
        if key in seen:
            return
        seen.add(key)
        edges.append(
            {
                "kind": kind,
                "source_id": source_id,
                "target_id": target_id,
                "target_loaded": target_loaded,
            }
        )

    loaded_session_ids = set(session_nodes_by_id)
    for node in session_nodes_by_id.values():
        if node.parent_session_id is not None:
            append_edge(
                "session_parent",
                node.id,
                node.parent_session_id,
                target_loaded=node.parent_session_id in loaded_session_ids,
            )

    if task_result is not None:
        task_nodes = _task_topology_nodes(task_result)
        loaded_task_ids = {node.id for node in task_nodes}
        for node in task_nodes:
            if node.parent_task_id is not None:
                append_edge(
                    "task_parent",
                    node.id,
                    node.parent_task_id,
                    target_loaded=node.parent_task_id in loaded_task_ids,
                )
            if node.session_id is not None:
                append_edge(
                    "task_session",
                    node.id,
                    node.session_id,
                    target_loaded=node.session_id in loaded_session_ids,
                )
    return edges


def _redact_control_plane_json(cayu_app: Any, value: Any, field_name: str) -> Any:
    copied = copy_json_value(value, field_name)
    redactor = getattr(cayu_app, "redact_json", None)
    if callable(redactor):
        return redactor(copied)
    return copied


def _redact_control_plane_values(
    cayu_app: Any,
    value: Any,
    field_name: str,
    *,
    preserve_string_fields: set[str] | frozenset[str] = frozenset(),
    untrusted_container_fields: set[str] | frozenset[str] = frozenset(),
) -> Any:
    """Redact values recursively without rewriting typed response keys."""

    copied = copy_json_value(value, field_name)
    redactor = getattr(cayu_app, "redact_json", None)
    if not callable(redactor):
        return copied
    redact_json = cast("Callable[[Any], Any]", redactor)

    def redact(item: Any, *, item_field: str | None = None) -> Any:
        if type(item) is str:
            if item_field in preserve_string_fields:
                return item
            return redact_json(item)
        if type(item) is list:
            return [redact(child, item_field=item_field) for child in item]
        if type(item) is dict:
            return {
                key: (
                    redact_json(child)
                    if key in untrusted_container_fields
                    else redact(child, item_field=key)
                )
                for key, child in item.items()
            }
        return item

    return redact(copied)


def _serialize_agent(cayu_app: Any, agent: Any, tools: list[dict[str, Any]]) -> dict[str, Any]:
    spec = agent.spec
    thinking = (
        None
        if spec.thinking is None
        else _redact_control_plane_json(cayu_app, spec.thinking.model_dump(mode="json"), "thinking")
    )
    return {
        "name": spec.name,
        "provider_name": spec.provider_name,
        "model": spec.model,
        "tool_count": len(tools),
        "tools": sorted(tools, key=lambda item: item["name"]),
        "metadata": _redact_control_plane_json(cayu_app, spec.metadata, "metadata"),
        "provider_options": _redact_control_plane_json(
            cayu_app,
            spec.provider_options,
            "provider_options",
        ),
        "thinking": thinking,
        "has_system_prompt": spec.system_prompt is not None and bool(spec.system_prompt.strip()),
    }


def _object_type_name(value: Any) -> str | None:
    if value is None:
        return None
    return type(value).__name__


def _object_id(value: Any) -> str | None:
    if value is None:
        return None
    object_id = getattr(value, "id", None)
    return object_id if isinstance(object_id, str) and object_id.strip() else None


def _workspace_instruction_summary(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return "inline"
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return "inline"
    mode = getattr(value, "mode", None)
    if isinstance(mode, str):
        return mode
    return type(value).__name__


def _workspace_branch_capabilities(cayu_app: Any, value: Any) -> dict[str, Any]:
    from cayu.workspaces.branches import (
        WorkspaceBranchCapabilities,
        _copy_workspace_branch_capabilities,
    )

    inspect_capabilities = getattr(value, "branch_capabilities", None)
    if not callable(inspect_capabilities):
        capabilities = WorkspaceBranchCapabilities()
    else:
        try:
            candidate = inspect_capabilities()
        except Exception:
            capabilities = WorkspaceBranchCapabilities(
                detail_code="workspace_branch_capability_inspection_failed"
            )
        else:
            try:
                capabilities = _copy_workspace_branch_capabilities(candidate)
            except (TypeError, ValueError):
                capabilities = WorkspaceBranchCapabilities(
                    detail_code="workspace_branch_capability_evidence_invalid"
                )
    projected = capabilities.model_dump(mode="json", warnings=False)
    detail_code = _redact_control_plane_json(
        cayu_app,
        projected["detail_code"],
        "workspace_branch_capabilities.detail_code",
    )
    projected["detail_code"] = (
        detail_code
        if type(detail_code) is str
        else "workspace_branch_capability_detail_unavailable"
    )
    return projected


def _workspace_branch_lifecycle(value: Any) -> dict[str, Any]:
    from cayu.workspaces.branches import (
        WorkspaceBranchLifecycleSummary,
        _copy_workspace_branch_lifecycle_summary,
    )

    unavailable = WorkspaceBranchLifecycleSummary(
        attached_count=0,
        statuses=(),
        truncated=True,
    )
    inspect_lifecycle = getattr(value, "branch_lifecycle_summary", None)
    if value is None:
        summary = WorkspaceBranchLifecycleSummary(
            attached_count=0,
            statuses=(),
            truncated=False,
        )
    elif not callable(inspect_lifecycle):
        summary = unavailable
    else:
        try:
            candidate = inspect_lifecycle()
        except Exception:
            summary = unavailable
        else:
            try:
                summary = _copy_workspace_branch_lifecycle_summary(candidate)
            except (TypeError, ValueError):
                summary = unavailable
    return summary.model_dump(mode="json", warnings=False)


def _serialize_environment(cayu_app: Any, record: Any) -> dict[str, Any]:
    environment = record.environment
    workspace = environment.workspace
    artifact_store = environment.artifact_store
    bound_workspace = record.bound_workspace
    bound_payload = None
    if bound_workspace is not None:
        bound_payload = {
            "source_workspace_id": _object_id(bound_workspace.source_workspace),
            "bound_workspace_id": _object_id(bound_workspace.workspace),
            "workspace_branch_capabilities": _workspace_branch_capabilities(
                cayu_app,
                bound_workspace.workspace
                if bound_workspace.workspace is not None
                else bound_workspace.source_workspace,
            ),
            "workspace_branch_lifecycle": _workspace_branch_lifecycle(
                bound_workspace.workspace
                if bound_workspace.workspace is not None
                else bound_workspace.source_workspace,
            ),
            "runner_type": _object_type_name(bound_workspace.runner),
            "path": bound_workspace.path,
            "metadata": _redact_control_plane_json(
                cayu_app,
                bound_workspace.metadata,
                "metadata",
            ),
        }
    return {
        "name": record.spec.name,
        "metadata": _redact_control_plane_json(cayu_app, record.spec.metadata, "metadata"),
        "is_factory": record.factory is not None,
        "factory_type": _object_type_name(record.factory),
        "workspace_id": _object_id(workspace),
        "workspace_branch_capabilities": _workspace_branch_capabilities(cayu_app, workspace),
        "workspace_branch_lifecycle": _workspace_branch_lifecycle(workspace),
        "artifact_store_id": _object_id(artifact_store),
        "artifact_store_kind": artifact_storage_kind(artifact_store),
        "runner_type": _object_type_name(environment.runner),
        "binding_type": _object_type_name(environment.binding),
        "vault_type": _object_type_name(environment.vault),
        "proxy_type": _object_type_name(environment.proxy),
        "knowledge_store_type": _object_type_name(environment.knowledge_store),
        "mcp_server_count": len(environment.mcp_servers),
        "mcp_server_names": _redact_control_plane_json(
            cayu_app, [server.name for server in environment.mcp_servers], "mcp_server_names"
        ),
        "workspace_checkpoint_policy": (
            None
            if record.spec.workspace_checkpoint_policy is None
            else record.spec.workspace_checkpoint_policy.model_dump(mode="json")
        ),
        "execution_snapshot_capability": environment.execution_snapshot_capability.model_dump(
            mode="json"
        ),
        "lifecycle_policy": (
            None
            if record.spec.lifecycle_policy is None
            else record.spec.lifecycle_policy.model_dump(mode="json")
        ),
        "workspace_instructions": _workspace_instruction_summary(
            environment.workspace_instructions
        ),
        "bound_workspace": bound_payload,
    }


def _artifact_stores_by_id(cayu_app: Any) -> dict[str, ArtifactStore]:
    stores: dict[str, ArtifactStore] = {}
    for record in cayu_app.list_environment_registrations():
        store = record.environment.artifact_store
        if isinstance(store, ArtifactStore):
            try:
                store_id = require_clean_nonblank(store.id, "artifact_store.id")
                store_id = require_unicode_scalar_text(store_id, "artifact_store.id")
            except ValueError as exc:
                raise HTTPException(
                    status_code=500,
                    detail="An artifact store has an invalid id configuration.",
                ) from exc
            existing = stores.get(store_id)
            if existing is not None and existing is not store:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Multiple registered environments use the same artifact_store_id: "
                        f"{store_id}. Configure unique artifact store ids."
                    ),
                )
            stores[store_id] = store
    return stores


def _serialize_artifact(cayu_app: Any, metadata: Any, *, artifact_store_id: str) -> dict[str, Any]:
    return {
        "id": metadata.id,
        "artifact_store_id": artifact_store_id,
        "filename": _redact_control_plane_json(cayu_app, metadata.filename, "filename"),
        "content_type": _redact_control_plane_json(cayu_app, metadata.content_type, "content_type"),
        "size_bytes": metadata.size_bytes,
        "scope": metadata.scope.value,
        "session_id": metadata.session_id,
        "session_title": None,
        "agent_name": metadata.agent_name,
        "environment_name": metadata.environment_name,
        "created_at": metadata.created_at.isoformat(),
        "metadata": _redact_control_plane_json(cayu_app, metadata.metadata, "metadata"),
    }


def _decode_artifact_text(content: bytes, content_type: str) -> str | None:
    normalized_content_type = content_type.split(";", 1)[0].strip().lower()
    if normalized_content_type.startswith("text/") or normalized_content_type in {
        "application/json",
        "application/xml",
        "application/yaml",
        "application/x-yaml",
    }:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("utf-8", errors="replace")
    return None


def _artifact_read_preview(cayu_app: Any, read: Any) -> tuple[str, str | None]:
    text_preview = _decode_artifact_text(read.content, read.metadata.content_type)
    if text_preview is None:
        return base64.b64encode(read.content).decode("ascii"), None
    redacted_preview = _redact_control_plane_json(cayu_app, text_preview, "artifact.content")
    if not isinstance(redacted_preview, str):
        raise TypeError("Artifact text preview redaction must return a string.")
    return base64.b64encode(redacted_preview.encode("utf-8")).decode("ascii"), redacted_preview


def _artifact_content_disposition(filename: str, disposition: str) -> str:
    safe_filename = "".join(
        "_"
        if char in {"/", "\\"}
        or unicode_category(char) in _ARTIFACT_UNSAFE_FILENAME_UNICODE_CATEGORIES
        else char
        for char in filename
    ).strip()
    if not safe_filename:
        safe_filename = "artifact"
    safe_filename = _truncate_utf8_filename(
        safe_filename,
        max_bytes=_ARTIFACT_FILENAME_HEADER_UTF8_MAX_BYTES,
    )
    ascii_filename = "".join(
        char if 0x20 <= ord(char) < 0x7F and char not in {'"', "/", "\\"} else "_"
        for char in safe_filename
    ).strip()
    if not ascii_filename:
        ascii_filename = "artifact"
    ascii_filename = ascii_filename[:_ARTIFACT_FILENAME_HEADER_ASCII_MAX_CHARS]
    encoded_filename = quote(safe_filename, safe="", encoding="utf-8", errors="replace")
    return f"{disposition}; filename=\"{ascii_filename}\"; filename*=UTF-8''{encoded_filename}"


def _truncate_utf8_filename(value: str, *, max_bytes: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    stem, separator, extension = value.rpartition(".")
    if not separator:
        stem = value
    suffix = f".{extension}" if separator and 0 < len(extension) <= 32 else ""
    suffix_bytes = suffix.encode("utf-8")
    if len(suffix_bytes) >= max_bytes:
        suffix = ""
        suffix_bytes = b""
        stem = value
    prefix_bytes = stem.encode("utf-8")[: max_bytes - len(suffix_bytes)]
    prefix = prefix_bytes.decode("utf-8", errors="ignore")
    return f"{prefix}{suffix}" or "artifact"


def _artifact_content_disposition_kind(content_type: str, requested: str) -> str:
    if requested != "inline":
        return "attachment"
    normalized_content_type = content_type.split(";", 1)[0].strip().lower()
    if normalized_content_type in _ARTIFACT_SAFE_INLINE_CONTENT_TYPES:
        return "inline"
    return "attachment"


def _artifact_header_value(value: str, fallback: str) -> str:
    for candidate in (value, fallback, "unknown"):
        stripped = candidate.strip()
        if stripped and all(0x20 <= ord(char) < 0x7F for char in stripped):
            return stripped[:_ARTIFACT_ID_HEADER_MAX_CHARS]
    return "unknown"


def _usage_breakdown(rows) -> list[dict[str, Any]]:
    items = [
        UsageBreakdownItem(
            provider_name=row.provider_name,
            model=row.model,
            session_count=len(row.session_ids),
            model_steps=row.model_steps,
            usage=row.usage,
        ).model_dump()
        for row in rows
    ]
    return sorted(
        items,
        key=lambda item: (
            -item["usage"]["total_tokens"],
            item["provider_name"] or "",
            item["model"] or "",
        ),
    )


def _parse_session_label_filters(values: list[str] | None) -> dict[str, str]:
    try:
        return parse_label_filters(values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _parse_session_label_selectors(
    values: list[str] | None,
) -> tuple[LabelSelectorRequirement, ...]:
    try:
        return parse_label_selectors(values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _clean_optional_query_value(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    try:
        return require_clean_nonblank(value, field_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _trace_context_metadata(http_request: Request) -> dict[str, Any]:
    # Carry an inbound W3C trace context into the session metadata so an
    # OpenTelemetryEventSink can root the session span under the caller's trace.
    # Used as a shared dependency by every route that starts a traced session.
    metadata: dict[str, Any] = {}
    traceparent = http_request.headers.get("traceparent")
    if traceparent:
        metadata["traceparent"] = traceparent
        tracestate = http_request.headers.get("tracestate")
        if tracestate:
            metadata["tracestate"] = tracestate
    return metadata


TraceContextMetadata = Annotated[dict[str, Any], Depends(_trace_context_metadata)]


def _serialize_message_part(cayu_app: Any, part: Any) -> dict[str, Any]:
    payload = _inspect_message_part(part)
    if part.type == "peer_content":
        return payload
    projected = _redact_control_plane_values(
        cayu_app,
        payload,
        "transcript_message.part",
        # Preserve validated attachment kinds and MIME types even when they
        # overlap a short registered secret.
        preserve_string_fields={"content_type", "kind", "type"},
        untrusted_container_fields={
            "arguments",
            "artifacts",
            "metadata",
            "provider_state",
            "state",
            "structured",
            "output",
        },
    )
    return redact_inspection_value(projected)


def _serialize_transcript_message(
    cayu_app: Any,
    session_id: str,
    index: int,
    message: Message,
    interaction_id: str | None,
) -> dict[str, Any]:
    return {
        "index": index,
        "interaction_id": (
            None
            if interaction_id is None
            else cayu_app.project_interaction_id_for_exposure(interaction_id, session_id=session_id)
        ),
        "role": str(message.role),
        "content": [_serialize_message_part(cayu_app, part) for part in message.content],
    }


def _serialize_task_schedule(schedule: TaskScheduleState) -> dict[str, Any]:
    # Only validated finite controls and timestamps are public. Content hashes
    # remain private: they identify accepted intent, not display information.
    schedule = revalidate_model_input(schedule, TaskScheduleState)
    return {
        "schema_version": schedule.schema_version,
        "revision": schedule.revision,
        "admitted_at": schedule.admitted_at.isoformat() if schedule.admitted_at else None,
        "policy": {
            "expires_at": (
                schedule.policy.expires_at.isoformat() if schedule.policy.expires_at else None
            ),
            "misfire_policy": schedule.policy.misfire_policy.value,
            "misfire_grace_seconds": schedule.policy.misfire_grace_seconds,
        },
    }


def _serialize_task_schedule_receipt(cayu_app: Any, receipt: TaskScheduleReceipt) -> dict[str, Any]:
    return {
        "task_id": cayu_app.redact_json(receipt.task_id),
        "operation_id": cayu_app.redact_json(receipt.operation_id),
        "expected_revision": receipt.expected_revision,
        "schedule": _serialize_task_schedule(receipt.schedule),
        "available_at": receipt.available_at.isoformat(),
        "committed_at": receipt.committed_at.isoformat(),
        "type": receipt.type.value,
    }


def _serialize_task_list_item(cayu_app: Any, task: Task) -> dict[str, Any]:
    projected = _redact_control_plane_values(
        cayu_app,
        {
            "id": task.id,
            "graph_id": task.graph_id,
            "prerequisite_task_ids": list(task.prerequisite_task_ids),
            "concurrency_key": task.concurrency_key,
            "type": task.type,
            "title": task.title,
            "description": task.description,
            "status": task.status.value,
            "status_reason": task.status_reason,
            "status_payload": task.status_payload,
            # Only the error's code; its message and details stay in the task's detail.
            "error_code": task_error_code(task),
            "session_id": task.session_id,
            "parent_task_id": task.parent_task_id,
            "assigned_agent_name": task.assigned_agent_name,
            "available_at": task.available_at.isoformat() if task.available_at else None,
            "worker_id": task.worker_id,
            "lease_expires_at": (
                task.lease_expires_at.isoformat() if task.lease_expires_at else None
            ),
            "created_at": task.created_at.isoformat(),
            "updated_at": task.updated_at.isoformat(),
            "completed_at": task.completed_at.isoformat() if task.completed_at else None,
        },
        "task",
        preserve_string_fields={
            "available_at",
            "completed_at",
            "created_at",
            "lease_expires_at",
            "status",
            "updated_at",
        },
        untrusted_container_fields={"status_payload"},
    )
    error_code = projected.get("error_code")
    if type(error_code) is str and len(error_code) > TASK_ERROR_CODE_MAX_CHARS:
        # Redaction can lengthen a code that held a secret; leave it out instead.
        projected["error_code"] = None
    # Redacted the way the detail's ``error`` is, before its first line is picked and cut.
    redactor = getattr(cayu_app, "redact_json", None)
    projected["error_summary"] = task_error_summary(
        task, redact=redactor if callable(redactor) else None
    )
    projected_status_payload = projected.get("status_payload")
    if (
        task.retry_series is not None
        and type(task.status_payload) is dict
        and type(projected_status_payload) is dict
        and type(task.status_payload.get("cost_currency")) is str
    ):
        projected_status_payload["cost_currency"] = cayu_app.redact_uppercase_text(
            task.status_payload["cost_currency"]
        )
    return {
        **projected,
        "retry_series": (
            None if task.retry_series is None else _serialize_task_retry_series(cayu_app, task)
        ),
        "schedule": None if task.schedule is None else _serialize_task_schedule(task.schedule),
        "restarts_after_stop": restarts_after_stop(task),
    }


def _serialize_task_retry_series(cayu_app: Any, task: Task) -> dict[str, Any]:
    series = task.retry_series
    if series is None:
        raise AssertionError("Task retry-series serialization requires retry authority.")
    projected = series.model_dump(
        mode="json",
        warnings=False,
        exclude={"authority_sha256"},
    )
    projected["causal_budget_id"] = cayu_app.project_causal_budget_id_for_exposure(
        series.causal_budget_id,
        session_ids=(),
    )
    projected["cumulative_tokens"] = str(series.cumulative_tokens)
    projected["tokens_remaining"] = (
        None if series.tokens_remaining is None else str(series.tokens_remaining)
    )
    projected_policy = projected["policy"]
    if type(projected_policy) is not dict:
        raise AssertionError("Task retry policy serialization returned a non-object.")
    projected_policy["max_total_tokens"] = (
        None if series.policy.max_total_tokens is None else str(series.policy.max_total_tokens)
    )
    projected_policy["cost_currency"] = cayu_app.redact_uppercase_text(series.policy.cost_currency)
    return _redact_control_plane_values(
        cayu_app,
        projected,
        "task.retry_series",
        preserve_string_fields={
            "cumulative_estimated_cost",
            "cumulative_tokens",
            "disposition",
            "elapsed_deadline",
            "estimated_cost_remaining",
            "max_estimated_cost",
            "max_total_tokens",
            "next_eligible_at",
            "started_at",
            "tokens_remaining",
        },
    )


def _serialize_task_detail(cayu_app: Any, task: Task) -> dict[str, Any]:
    return {
        **_serialize_task_list_item(cayu_app, task),
        "invocation": {
            "schema_version": task.invocation.schema_version,
            "origin": {
                "trust": task.invocation.origin.trust.value,
                "subject": _redact_control_plane_json(
                    cayu_app,
                    task.invocation.origin.subject,
                    "task.invocation.origin.subject",
                ),
                "tenant": _redact_control_plane_json(
                    cayu_app,
                    task.invocation.origin.tenant,
                    "task.invocation.origin.tenant",
                ),
            },
            "root_invocation_id": task.invocation.root_invocation_id,
            "root_session_id": (
                None
                if task.invocation.root_session_id is None
                else cayu_app.project_session_id_for_exposure(task.invocation.root_session_id)
            ),
            "source": task.invocation.source.value,
        },
        "input": _redact_control_plane_json(cayu_app, task.input, "task.input"),
        "result": _redact_control_plane_json(cayu_app, task.result, "task.result"),
        "error": _redact_control_plane_json(cayu_app, task.error, "task.error"),
        "metadata": _redact_control_plane_json(cayu_app, task.metadata, "task.metadata"),
        "started_at": task.started_at.isoformat() if task.started_at else None,
        "first_started_at": (task.first_started_at.isoformat() if task.first_started_at else None),
    }


def _serialize_knowledge_entry_base(entry: KnowledgeEntry) -> dict[str, Any]:
    return {
        "entry_id": entry.id,
        "revision": entry.revision,
        "namespace": entry.namespace,
        "kind": entry.kind,
        "visibility": entry.visibility.value,
        "status": entry.status.value,
        "title": entry.title,
        "labels": dict(entry.labels),
        "aspects": list(entry.aspects),
        "impact_targets": list(entry.impact_targets),
        "source_type": entry.source_type,
        "source_uri": entry.source_uri,
        "source_id": entry.source_id,
        "created_by_type": entry.created_by_type.value,
        "created_by": entry.created_by,
        "created_at": entry.created_at.isoformat(),
        "updated_at": entry.updated_at.isoformat(),
        "importance": entry.importance,
        "importance_source": entry.importance_source,
        "confidence": entry.confidence,
        "confidence_asked_for": lowered_from(entry),
    }


def _knowledge_reviewer_attribution(
    auth_context: AuthContext | None,
) -> tuple[str, dict[str, object]]:
    """Return the reviewer a knowledge approval records for this caller."""

    if auth_context is None:
        return "cayu:trusted-local-development", {
            "channel": "trusted-local-http",
            "identity_source": "local_development",
        }
    return _authenticated_knowledge_reviewer_attribution(auth_context)


def _authenticated_knowledge_reviewer_attribution(
    auth_context: AuthContext,
) -> tuple[str, dict[str, object]]:
    """Return durable reviewer identity and lossless authenticated provenance."""

    subject_bytes = auth_context.subject.encode("utf-8")
    annotations: dict[str, object] = {
        "channel": "protected-http",
        "identity_source": "http_auth",
    }
    if (
        len(subject_bytes) <= MAX_KNOWLEDGE_ACTIVATION_IDENTITY_BYTES
        and "\x00" not in auth_context.subject
    ):
        reviewer_identity = auth_context.subject
    else:
        digest = hashlib.sha256(
            _KNOWLEDGE_REVIEW_AUTH_SUBJECT_DIGEST_DOMAIN + subject_bytes
        ).hexdigest()
        reviewer_identity = f"{_KNOWLEDGE_REVIEW_AUTH_SUBJECT_DIGEST_PREFIX}{digest}"
        annotations.update(
            {
                "subject_encoding": "base64-utf8",
                "subject_b64": base64.b64encode(subject_bytes).decode("ascii"),
            }
        )
    if auth_context.tenant is not None:
        if "\x00" in auth_context.tenant:
            annotations.update(
                {
                    "tenant_encoding": "base64-utf8",
                    "tenant_b64": base64.b64encode(auth_context.tenant.encode("utf-8")).decode(
                        "ascii"
                    ),
                }
            )
        else:
            annotations["tenant"] = auth_context.tenant
    return reviewer_identity, annotations


def _serialize_knowledge_list_item(item: KnowledgeListItem) -> dict[str, Any]:
    return {
        **_serialize_knowledge_entry_base(item.entry),
        "chunk_count": item.chunk_count,
        "text_preview": item.text_preview,
    }


def _serialize_reviewed_knowledge_entry(entry: KnowledgeEntry) -> dict[str, Any]:
    return {
        **_serialize_knowledge_entry_base(entry),
        "text_preview": _knowledge_text_preview(entry.text),
    }


def _serialize_knowledge_detail(entry: KnowledgeEntry) -> dict[str, Any]:
    return {
        **_serialize_knowledge_entry_base(entry),
        "text": entry.text,
        "metadata": entry.metadata,
        "expires_at": entry.expires_at.isoformat() if entry.expires_at else None,
    }


def _serialize_knowledge_chunk(chunk: KnowledgeChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.id,
        "entry_id": chunk.entry_id,
        "entry_revision": chunk.entry_revision,
        "chunk_index": chunk.chunk_index,
        "text": chunk.text,
        "content_hash": chunk.content_hash,
        "source_uri": chunk.source_uri,
        "metadata": dict(chunk.metadata),
    }


def _knowledge_text_preview(text: str) -> str:
    if len(text) <= _KNOWLEDGE_REVIEW_PREVIEW_CHARS:
        return text
    return f"{text[:_KNOWLEDGE_REVIEW_PREVIEW_CHARS]}..."


def _parse_knowledge_label_filters(values: list[str] | None) -> dict[str, str]:
    if values is None:
        return {}
    labels: dict[str, str] = {}
    for raw in values:
        if type(raw) is not str or "=" not in raw:
            raise HTTPException(
                status_code=422,
                detail="Knowledge label filters must use `key=value`.",
            )
        key, value = raw.split("=", 1)
        try:
            parsed = copy_label_map({key: value}, "label")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        parsed_key, parsed_value = next(iter(parsed.items()))
        if parsed_key in labels:
            raise HTTPException(
                status_code=422,
                detail=f"Duplicate knowledge label filter: {parsed_key}",
            )
        labels[parsed_key] = parsed_value
    return labels


def _parse_knowledge_string_filters(values: list[str] | None, field_name: str) -> list[str]:
    if values is None:
        return []
    result: list[str] = []
    for value in values:
        try:
            result.append(require_clean_nonblank(value, field_name))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return list(dict.fromkeys(result))


async def _delegation_ends_in_wake(store: SessionStore, action: PendingActionRecord) -> bool:
    """Whether a delegated action's chain of subagents ends in a sleep, as Cloud follows it.

    Each child's own pending action decides, since a parent's reference can lag its
    child; a child with none, for example while it runs after waking, keeps the kind
    the reference recorded.
    """

    for _ in range(MAX_FOREGROUND_CHAIN_DEPTH):
        reference = action.delegated_action
        if reference is None:
            return action.kind is PendingActionKind.WAKE
        children = await store.query_pending_actions(
            PendingActionQuery(session_id=reference.child_session_id, limit=1)
        )
        if not children.actions:
            return reference.action_kind == "wake"
        action = children.actions[0]
    return False


def _session_list_reads_aggregates(request: Request) -> bool:
    include = set(request.query_params.getlist("include"))
    return bool(include & {"overview", "usage"})


def create_router(
    *,
    cayu_app,
    session_store,
    task_store,
    knowledge_store=None,
    knowledge_access_scope=None,
    knowledge_review_namespace: str | None = None,
    knowledge_review_labels: dict[str, str] | None = None,
    auth: AuthDependency | None = None,
    api_path: str = SERVER_API_PREFIX,
    openapi_url: str | None = "/openapi.json",
    replay_idle_timeout_s: float = 300.0,
    session_follow_heartbeat_s: float = 15.0,
    session_follow_max_streams_per_principal: int = 16,
    session_follow_max_streams_per_session: int = 32,
    dashboard_configured: bool = False,
    browser_recordings_configured: bool = False,
    tool_authorization_grants_configured: bool = False,
    dashboard_pricing_configured: bool = False,
    deployment_name: str | None = None,
    deployment_kind: DeploymentKind | None = None,
    dashboard_access_authenticated: bool | None = None,
    docs_enabled: bool | None = None,
    dashboard_pricing_metadata: tuple[str, str] | None = None,
    evaluation_promotion: EvaluationPromotionConfig | None = None,
    evaluation_promotion_pricing: PriceBook | None = None,
    generated_evals_pricing: PriceBook | None = None,
    evals: EvalsConfig | None = None,
    eval_reporting: EvalReportingAccess | None = None,
    continuation_loop_policy_provider: (
        Callable[[str], Awaitable[tuple[LoopPolicy, ...]]] | None
    ) = None,
    inbox_access: InboxAccess | None = None,
    inbox_cursor_key: bytes | None = None,
    _project_context: ResolvedProjectControlPlaneContext | None = None,
    _system_diagnostics_snapshot_sink: (Callable[[SystemDiagnosticsSnapshot], None] | None) = None,
    _browser_client_base_path: str | None = None,
    _request_timing: RequestTimingRecorder | None = None,
) -> APIRouter:
    """Create an APIRouter with standard cayu endpoints.

    Args:
        auth: FastAPI-compatible dependency guarding the CAYU control plane.
            ``create_server`` callers normally supply this through
            ``AuthenticatedAccess``; only deliberate ``OpenAccess`` should leave
            it unset. It protects every control-plane route that can start, change,
            inspect, or reveal runtime state; only the health route stays open for
            load balancers. It must return ``AuthContext`` or a compatible mapping
            and raise ``HTTPException`` (401/403) to deny a request. Authentication
            does not add tenant-level authorization or storage isolation:
            ``AuthContext.tenant`` is operator provenance only.
        api_path: URL path prefix for the CAYU control plane. Defaults to
            ``/api``.
        openapi_url: Public OpenAPI schema URL advertised by ``/contract`` for
            client generation. Pass ``None`` when generated OpenAPI is disabled.
        replay_idle_timeout_s: Maximum time an active replay stream may wait
            without seeing a new persisted event before emitting an error and closing.
            It also bounds idle read-only session follow streams.
        session_follow_heartbeat_s: Seconds between SSE comment heartbeats on
            the read-only session follow stream.
        session_follow_max_streams_per_principal: Maximum concurrent follow
            streams one authenticated subject may hold in this process.
            Unauthenticated callers share one bucket.
        session_follow_max_streams_per_session: Maximum concurrent follow
            streams for one session in this process.
        dashboard_pricing_configured: Whether resolved dashboard configuration
            supplies a default price book for cost estimation. This is discovery
            metadata only; the usage endpoint still validates every submitted
            price book.
        dashboard_configured: Whether the bundled dashboard is mounted. Its own
            configured access dependency remains authoritative.
        deployment_name: Optional resolved server deployment identity. Embedded
            mounts that do not own a ``ServerConfig`` leave it unset.
        dashboard_access_authenticated: Whether the mounted dashboard has an
            authentication dependency. Defaults to the API access posture when
            the dashboard is configured.
        docs_enabled: Whether Cayu owns enabled generated documentation routes.
            Embedded mounts leave this unknown.
        dashboard_pricing_metadata: Validated default catalog version and opaque
            generation provenance. Values that exceed diagnostic bounds are
            omitted from the response.
        evaluation_promotion: Complete authenticated captured-session promotion
            policy. When absent, no promotion route or enabled capability exists.
        evaluation_promotion_pricing: Optional already-validated dashboard price
            book reused for captured cost evidence.
        generated_evals_pricing: Optional server-owned dashboard price book used
            by generated execution targets for cost assertions and run ceilings,
            and to price the model check.
        evals: Complete authenticated durable execution wiring for one explicit
            V1 corpus target. It takes indivisible precedence over generated
            project targets. When both it and project authority are absent, no
            durable Evals route, worker, or enabled capability exists.
        continuation_loop_policy_provider: Optional internal-session policy
            resolver used by an embedding application for resume, approval,
            user-input, and tool-recovery continuations. The returned policies
            remain process-local and are never accepted from HTTP payloads.
        inbox_access: Optional ``cayu.server.inbox.InboxAccess`` rule deciding
            which authenticated callers may see and settle each approval, question,
            recovery item and knowledge proposal. It applies on every route that lists
            or settles them, not only the inbox routes. Without it, every caller the
            auth dependency admits may. It requires an auth dependency.
        inbox_cursor_key: Optional deployment-owned 32-byte key, shared by all
            workers, that seals task index cursors and the inbox and pending-action
            cursors of callers ``inbox_access`` limits. Without it the router generates its own key.
    """

    if continuation_loop_policy_provider is not None and not callable(
        continuation_loop_policy_provider
    ):
        raise TypeError("continuation_loop_policy_provider must be callable or None.")
    if inbox_access is not None and (not callable(inbox_access) or auth is None):
        raise ValueError("An inbox access rule must be callable and requires authenticated access.")
    if _system_diagnostics_snapshot_sink is not None and not callable(
        _system_diagnostics_snapshot_sink
    ):
        raise TypeError("_system_diagnostics_snapshot_sink must be callable or None.")
    if (
        _project_context is not None
        and type(_project_context) is not ResolvedProjectControlPlaneContext
    ):
        raise TypeError("_project_context must be framework-owned project context or None.")
    deployment_kind = resolve_deployment_kind(
        deployment_kind,
        None if _project_context is None else _project_context.deployment_kind,
        default="embedded",
    )
    trusted_local_evals_access = (
        _project_context is not None and _project_context.trusted_local_development
    )

    if (
        isinstance(replay_idle_timeout_s, bool)
        or not isinstance(replay_idle_timeout_s, (int, float))
        or not isfinite(replay_idle_timeout_s)
        or replay_idle_timeout_s <= 0
    ):
        raise ValueError("replay_idle_timeout_s must be a finite positive number.")
    replay_idle_timeout_s = float(replay_idle_timeout_s)
    if (
        isinstance(session_follow_heartbeat_s, bool)
        or not isinstance(session_follow_heartbeat_s, (int, float))
        or not isfinite(session_follow_heartbeat_s)
        or session_follow_heartbeat_s <= 0
    ):
        raise ValueError("session_follow_heartbeat_s must be a finite positive number.")
    session_follow_heartbeat_s = float(session_follow_heartbeat_s)
    for field_name, value in (
        ("session_follow_max_streams_per_principal", session_follow_max_streams_per_principal),
        ("session_follow_max_streams_per_session", session_follow_max_streams_per_session),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{field_name} must be a positive integer.")
    session_follow_limiter = _SessionFollowStreamLimiter(
        max_per_principal=session_follow_max_streams_per_principal,
        max_per_session=session_follow_max_streams_per_session,
    )

    if evaluation_promotion is not None:
        if type(evaluation_promotion) is not EvaluationPromotionConfig:
            raise TypeError("evaluation_promotion must be an EvaluationPromotionConfig or None.")
        if auth is None and not trusted_local_evals_access:
            raise ValueError("evaluation_promotion requires authenticated API access.")
        if evaluation_promotion.source_agent_name not in cayu_app.list_agents():
            raise ValueError("evaluation_promotion.source_agent_name is not registered.")
        promotion_identity = {
            "target_key": evaluation_promotion.target_key,
            "source_agent_name": evaluation_promotion.source_agent_name,
            "application_release_id": evaluation_promotion.application_release_id,
        }
        try:
            redacted_promotion_identity = cayu_app.redact_json(promotion_identity)
        except Exception as exc:
            raise ValueError(
                "evaluation_promotion identity could not cross the application redaction boundary."
            ) from exc
        if redacted_promotion_identity != promotion_identity:
            raise ValueError("evaluation_promotion identity contains a workload secret.")
    if (
        evaluation_promotion_pricing is not None
        and type(evaluation_promotion_pricing) is not PriceBook
    ):
        raise TypeError("evaluation_promotion_pricing must be a PriceBook or None.")
    if evaluation_promotion is None and evaluation_promotion_pricing is not None:
        raise ValueError("evaluation_promotion_pricing requires evaluation_promotion.")
    if generated_evals_pricing is not None and type(generated_evals_pricing) is not PriceBook:
        raise TypeError("generated_evals_pricing must be a PriceBook or None.")

    if evals is not None:
        if type(evals) is not EvalsConfig:
            raise TypeError("evals must be an exact EvalsConfig or None.")
        try:
            evals = EvalsConfig(
                target=evals.target,
                store=evals.store,
                execution_capacity=evals.execution_capacity,
                execution_profile_policy=evals.execution_profile_policy,
                lease_seconds=evals.lease_seconds,
                poll_interval_seconds=evals.poll_interval_seconds,
                shutdown_grace_seconds=evals.shutdown_grace_seconds,
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("evals configuration is invalid.") from exc
        if auth is None and not trusted_local_evals_access:
            raise ValueError("evals requires authenticated API access.")
        if evals.target.app is not cayu_app:
            raise ValueError("evals.target must reference the attached CayuApp instance.")
        try:
            evaluation_target_identity(evals.target)
        except Exception as exc:
            raise ValueError("evals target identity is unavailable.") from exc

    automatic_evals_access = auth is not None or trusted_local_evals_access
    generated_registry = None
    if (
        evals is None
        and automatic_evals_access
        and _project_context is not None
        and _project_context.project_id is not None
    ):
        project_evals_pricing = _project_context.eval_price_book
        if (
            project_evals_pricing is not None
            and generated_evals_pricing is not None
            and pricing_profile_identity(project_evals_pricing).fingerprint
            != pricing_profile_identity(generated_evals_pricing).fingerprint
        ):
            raise ValueError(
                "Project Evals pricing conflicts with the server-owned dashboard price book."
            )
        generated_registry = generated_eval_target_registry(
            cayu_app,
            project_id=_project_context.project_id,
            application_release_id=_project_context.application_release_id,
            app_manifest_fingerprint=_project_context.app_manifest_fingerprint,
            app_manifest_project_root=_project_context.app_manifest_project_root,
            price_book=(
                project_evals_pricing
                if project_evals_pricing is not None
                else generated_evals_pricing
            ),
            judge_configuration=_project_context.eval_judge_configuration,
        )
    project_registry = generated_registry
    declared_eval_targets_served = (
        evals is None
        and automatic_evals_access
        and _project_context is not None
        and bool(_project_context.eval_targets)
    )
    if declared_eval_targets_served:
        assert _project_context is not None
        # The project's declared eval targets are served next to the generated ones.
        # They are optional: a set the registry refuses never stops the server.
        try:
            project_registry = EvalTargetRegistry(
                (
                    *(() if generated_registry is None else generated_registry.registrations),
                    *declared_eval_target_registrations(
                        _project_context.eval_targets,
                        project_root=_project_context.app_manifest_project_root,
                    ),
                )
            )
        except (TypeError, ValueError) as exc:
            logger.error(
                "The project's declared eval targets are not served: %s", type(exc).__name__
            )
            declared_eval_targets_served = False
    eval_runtime = resolved_evals_runtime(
        explicit=evals,
        registry=project_registry,
        automatic_store=(
            None
            if not automatic_evals_access or _project_context is None
            else _project_context.eval_store
        ),
    )
    if (
        eval_runtime is not None
        and declared_eval_targets_served
        and _project_context is not None
        and _project_context.eval_worker is not None
    ):
        # The project's eval worker runs its declared targets' runs; this process
        # admits them and runs only the generated targets' runs.
        worker_keys = {item.target.key for item in _project_context.eval_targets}
        eval_runtime = replace(
            eval_runtime,
            claimed_target_keys=tuple(
                key for key in eval_runtime.registry.target_keys if key not in worker_keys
            ),
        )
    eval_registry = eval_runtime.registry if eval_runtime is not None else project_registry

    api_prefix = normalize_api_path(api_path, field_name="api_path")
    browser_client_contract = (
        BrowserClientContract()
        if _browser_client_base_path is None
        else BrowserClientContract(
            module_url=browser_client_url(_browser_client_base_path, BROWSER_CLIENT_MODULE),
            types_url=browser_client_url(_browser_client_base_path, BROWSER_CLIENT_TYPES),
        )
    )
    session_follow_contract = SessionFollowContract(
        path_template=f"{api_prefix}{SESSION_FOLLOW_PATH}",
        heartbeat_interval_seconds=session_follow_heartbeat_s,
        idle_timeout_seconds=replay_idle_timeout_s,
        max_streams_per_principal=session_follow_max_streams_per_principal,
        max_streams_per_session=session_follow_max_streams_per_session,
    )

    declared_eval_apps = (
        ()
        if _project_context is None
        else _project_context.owner.declared_eval_apps(exclude=cayu_app)
    )

    async def close_declared_app(declared_app):
        try:
            await declared_app.aclose()
        except Exception:
            logger.warning("A declared eval target's application did not close cleanly.")

    @contextlib.asynccontextmanager
    async def evals_lifespan(_app):
        async with contextlib.AsyncExitStack() as cleanup:
            for declared_app in declared_eval_apps:
                cleanup.push_async_callback(close_declared_app, declared_app)
            cleanup.push_async_callback(artifact_index.close)
            # A worker can run the trials, but the server still resolves profiles.
            if declared_eval_targets_served:
                for declared_app in declared_eval_apps:
                    await declared_app.start_model_slots()
            if eval_runtime is not None and eval_runtime.target_keys_to_claim:
                coordinator = EvalRunCoordinator(eval_runtime)
                cleanup.push_async_callback(coordinator.stop)
                coordinator.start()
            yield

    router = APIRouter(prefix=api_prefix, lifespan=evals_lifespan, route_class=_ControlPlaneRoute)
    # Artifact lists and overview counts read the session store's artifact index.
    artifact_index = ArtifactIndexReads(session_store)
    bounded_control_plane_router = APIRouter(route_class=_BoundedControlPlaneRequestRoute)
    session_message_router = APIRouter(
        route_class=_private_session_message_route_class(auth),
        responses=SESSION_MESSAGE_ENDPOINT_RESPONSES,
    )
    bounded_evaluation_promotion_router = APIRouter(route_class=_BoundedEvaluationPromotionRoute)
    bounded_captured_evaluation_router = APIRouter(route_class=_BoundedCapturedEvaluationRoute)
    bounded_evals_router = APIRouter(
        route_class=(_BoundedEvalsRoute if auth is None else _bounded_evals_route_class(auth))
    )
    bounded_memory_report_router = APIRouter(
        route_class=(
            _BoundedMemoryReportRoute if auth is None else _bounded_memory_report_route_class(auth)
        )
    )
    auth_context_openapi_schema = AuthContext.model_json_schema()
    capability_snapshot = inspect_control_plane_capabilities(
        tool_usage_supported=type(session_store).fold_event_snapshot
        is not SessionStore.fold_event_snapshot
        and type(session_store).query_events_bounded is not SessionStore.query_events_bounded
        and type(session_store).read_store_identity is not SessionStore.read_store_identity,
        task_index_supported=task_store is not None
        and inspect.unwrap(type(task_store).query_task_index) is not TaskStore.query_task_index,
        task_graph_creation_supported=task_store is not None and task_store.supports_task_graphs,
        task_operation_ids_recorded=getattr(task_store, "records_task_operation_ids", False),
        task_creation_supported=task_store is not None
        and task_store.supports_task_creation_operations,
        browser_recordings_configured=browser_recordings_configured,
        tool_authorization_grants_configured=tool_authorization_grants_configured,
        session_overview_supported=type(session_store).read_usage_accounting
        is not SessionStore.read_usage_accounting,
        dashboard_configured=dashboard_configured,
        tasks_configured=task_store is not None,
        knowledge_configured=knowledge_store is not None,
        dashboard_pricing_configured=dashboard_pricing_configured,
        session_usage_aggregates_supported=session_store.supports_usage_aggregates,
        session_usage_cost_details_supported=session_store.supports_usage_cost_details,
        session_usage_series_supported=session_store.supports_usage_series,
        environment_activity_supported=session_store.supports_environment_activity,
        session_topology_supported=session_store.supports_session_topology,
        evaluation_promotion_configured=evaluation_promotion is not None,
        terminal_session_evidence_supported=session_store.supports_terminal_session_evidence,
        session_lineage_supported=session_store.supports_session_lineage,
        session_supervision_events_supported=session_store.supports_supervision_events,
        eval_suite_views_supported=eval_runtime is not None and eval_runtime.store.suite_views,
        eval_reports_supported=eval_runtime is not None and eval_runtime.store.reports,
        eval_session_additions_supported=eval_runtime is not None
        and eval_runtime.store.session_additions,
        evals_configured=eval_runtime is not None,
        eval_store_configured=(
            eval_runtime is not None
            or (_project_context is not None and _project_context.eval_store is not None)
        ),
        eval_target_configured=eval_registry is not None,
        # Explicit and declared targets carry their own identity; generated ones
        # take the project's.
        eval_project_identity_configured=(
            (eval_runtime is not None and (evals is not None or declared_eval_targets_served))
            or (_project_context is not None and _project_context.project_id is not None)
        ),
        eval_captured_results_supported=(
            eval_runtime is not None and eval_runtime.store.captured_results
        ),
    )
    accounting_contract = AccountingContract(
        usage=SessionUsageEndpointContract(
            supported=type(session_store).read_usage_accounting
            is not SessionStore.read_usage_accounting,
            path=f"{api_prefix}/sessions/{{session_id}}/usage",
        ),
        cost=SessionCostEndpointContract(
            supported=type(session_store).read_cost_accounting
            is not SessionStore.read_cost_accounting,
            path=f"{api_prefix}/sessions/{{session_id}}/cost",
        ),
    )
    if dashboard_access_authenticated is None and dashboard_configured:
        dashboard_access_authenticated = auth is not None
    diagnostics_snapshot = inspect_system_diagnostics(
        capabilities=capability_snapshot,
        deployment_name=deployment_name,
        deployment_kind=deployment_kind,
        api_authenticated=auth is not None,
        dashboard_authenticated=dashboard_access_authenticated,
        dashboard_enabled=dashboard_configured,
        docs_enabled=docs_enabled,
        pricing_configured=dashboard_pricing_configured,
        pricing_metadata=dashboard_pricing_metadata,
    )
    if _system_diagnostics_snapshot_sink is not None:
        _system_diagnostics_snapshot_sink(diagnostics_snapshot)

    # Shared dependency list for control-plane routes. FastAPI treats an empty
    # sequence like no dependencies, so `auth=None` keeps explicit open access.
    auth_dependency = server_auth_dependency(auth) if auth is not None else None
    protected: list[Any] = [Depends(auth_dependency)] if auth_dependency is not None else []

    # Aggregate dashboard reads run on the stores' bulk read lane, admitted after
    # authentication, so single-session reads stay fast. Each kind has its own
    # limit, so a slow kind (overview counts) never queues a quick one (tool usage);
    # the bulk lane still bounds how many touch the store at once.
    def heavy_read(applies: Callable[[Request], bool] | None = None) -> list[Any]:
        return [*protected, HeavyReadLimiter().dependency(applies)]

    async def _optional_auth_context(request: Request) -> AuthContext | None:
        # The interruption and approval/user-input resolution routes take this as a
        # handler parameter INSTEAD of `dependencies=protected`: one callable
        # both guards the route (its 401/403 raises before the handler body)
        # and yields the verified caller identity for typed operator
        # provenance. Splitting guard and extraction into two differently
        # wrapped callables would invoke the user's auth dependency twice per
        # request (FastAPI caches per-callable, not per-underlying-auth).
        # Handlers must take this via the `= Depends(...)` default form: with
        # `from __future__ import annotations`, a function-local Annotated
        # alias is an unresolvable string annotation that FastAPI silently
        # degrades to a required query parameter.
        if auth_dependency is None:
            return None
        return await auth_dependency(request)

    optional_auth_context = Depends(_optional_auth_context)

    register_project_routes(router, optional_auth_context=optional_auth_context)
    role_policy = getattr(auth, "control_plane_roles", None)
    register_app_info_routes(
        router,
        project_name=None if _project_context is None else _project_context.project_id,
        deployment_name=diagnostics_snapshot.deployment_name,
        runtime_version=capability_snapshot.cayu_version,
        roles=role_policy if isinstance(role_policy, ControlPlaneRoles) else None,
        optional_auth_context=optional_auth_context,
        human_review_required=cayu_app.human_review_configured,
        human_review_purpose=cayu_app.human_review_purpose,
    )

    async def _session_message_context(request: Request) -> SessionMessageAccessContext:
        context = await _optional_auth_context(request)
        if context is None:
            raise SessionMessageAccessDenied()
        return SessionMessageAccessContext(subject=context.subject, tenant=context.tenant)

    session_message_context = Depends(_session_message_context)

    async def _tool_view_auth_context(request: Request) -> AuthContext:
        context = await _optional_auth_context(request)
        if context is None or context.tenant is None:
            raise HTTPException(
                status_code=403,
                detail="Tool-view inspection requires an authenticated tenant identity.",
            )
        return context

    tool_view_auth_context = Depends(_tool_view_auth_context)

    async def _resolve_tool_view_session_id(value: str) -> str:
        try:
            return await cayu_app._resolve_public_session_id(value)
        except ValueError:
            # Malformed and unmapped public identities must join the route's
            # foreign and absent not-found behavior instead of becoming an oracle.
            raise HTTPException(
                status_code=404,
                detail="Tool view not found.",
            ) from None

    async def _resolve_public_session_id(value: str) -> str:
        try:
            return await cayu_app._resolve_public_session_id(value)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    register_task_catalog_routes(
        router,
        mutation_router=bounded_control_plane_router,
        cayu_app=cayu_app,
        protected=protected,
        optional_auth_context=optional_auth_context,
        resolve_public_session_id=_resolve_public_session_id,
    )

    async def _continuation_loop_policies(session_id: str) -> tuple[LoopPolicy, ...]:
        if continuation_loop_policy_provider is None:
            return ()
        return validate_loop_policies(
            await continuation_loop_policy_provider(session_id),
            field_name="continuation_loop_policies",
        )

    # One decision point for who may see and settle approvals, questions, recovery
    # items and knowledge proposals, on every route that lists or settles them.
    inbox_gate = InboxAccessGate(cayu_app, cayu_app._runtime_session_store, inbox_access)
    # Seals the scan positions of callers that rule limits, and the app's member inbox's.
    inbox_cursor = share_inbox_cursor_seal(cayu_app, InboxCursorSeal(inbox_cursor_key))
    register_task_controls_routes(
        bounded_control_plane_router,
        cayu_app=cayu_app,
        protected=protected,
        serialize_task=_serialize_task_detail,
        serialize_list=_serialize_task_list_item,
        cursor_seal=inbox_cursor,
        optional_auth_context=optional_auth_context,
    )
    register_task_failure_scrub_routes(
        bounded_control_plane_router,
        cayu_app=cayu_app,
        protected=protected,
        optional_auth_context=optional_auth_context,
    )
    register_task_series_routes(
        bounded_control_plane_router, cayu_app=cayu_app, protected=protected
    )
    register_budget_routes(bounded_control_plane_router, cayu_app, protected, optional_auth_context)

    async def _require_settle_access(
        auth_context: AuthContext | None,
        *,
        session_id: str,
        kinds: tuple[InboxItemKind, ...],
        approval_id: str | None = None,
        input_id: str | None = None,
        round_id: str | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        """Authorize the exact durable item before any replay or mutation."""

        if not inbox_gate.applies(auth_context):
            return
        private_session_id = await _resolve_public_session_id(session_id)
        identity = {}
        for field, value in (
            ("approval_id", approval_id),
            ("input_id", input_id),
            ("round_id", round_id),
            ("tool_call_id", tool_call_id),
        ):
            if value is not None:
                identity[field] = await _resolve_public_linkage(
                    session_id=private_session_id,
                    value=value,
                    field_name="tool_round_id" if field == "round_id" else field,
                )
        await inbox_gate.require_item(auth_context, private_session_id, kinds, **identity)

    async def _resolve_session_query_authority_filters(
        *,
        parent_session_id: str | None,
        causal_budget_id: str | None,
    ) -> tuple[str | None, str | None]:
        """Resolve public list filters before they reach private store queries."""

        try:
            private_parent_session_id = _clean_optional_query_value(
                parent_session_id,
                "parent_session_id",
            )
            private_causal_budget_id = _clean_optional_query_value(
                causal_budget_id,
                "causal_budget_id",
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if private_parent_session_id is not None:
            try:
                private_parent_session_id = await cayu_app._resolve_public_parent_session_id(
                    private_parent_session_id
                )
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        if private_causal_budget_id is not None:
            try:
                private_causal_budget_id = await cayu_app._resolve_public_causal_budget_id(
                    private_causal_budget_id
                )
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return private_parent_session_id, private_causal_budget_id

    async def _resolve_rollup_scope(query: SessionRollupQuery) -> SessionRollupQuery:
        """Resolve a rollup's public causal-budget and root filters to private authority."""

        if query.causal_budget_id is None and query.root_session_id is None:
            return query
        _, causal_budget_id = await _resolve_session_query_authority_filters(
            parent_session_id=None,
            causal_budget_id=query.causal_budget_id,
        )
        root_session_id = query.root_session_id
        if root_session_id is not None:
            root_session_id = await _resolve_public_session_id(root_session_id)
        return query.model_copy(
            update={"causal_budget_id": causal_budget_id, "root_session_id": root_session_id}
        )

    async def _resolve_public_interaction_id(
        *,
        session_id: str,
        value: str,
    ) -> str:
        try:
            return await cayu_app._resolve_public_interaction_id(
                session_id=session_id,
                value=value,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    async def _resolve_public_linkage(
        *,
        session_id: str,
        value: str,
        field_name: str,
    ) -> str:
        """Resolve public and transitional raw linkage through the app boundary."""

        try:
            return await cayu_app._resolve_public_action_linkage(
                session_id=session_id,
                value=value,
                field_name=field_name,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

    async def _private_accepted_event(
        accepted_event: Event,
        *,
        session_id: str,
        publication_uncertain: bool,
    ) -> tuple[Event, int | None]:
        """Resolve one streamed or uncertain terminal event to durable authority."""

        public_session_id = cayu_app.project_session_id_for_exposure(session_id)
        if accepted_event.session_id not in {session_id, public_session_id}:
            raise RuntimeError(
                "Mutation acceptance event belongs to a different session: "
                f"{accepted_event.session_id}"
            )
        sequence = event_durable_sequence(accepted_event)
        try:
            if sequence is not None:
                records = await session_store.query_events(
                    EventQuery(
                        session_id=session_id,
                        after_sequence=sequence - 1,
                        limit=1,
                    )
                )
                if len(records) != 1 or records[0].sequence != sequence:
                    records = []
            else:
                records = await session_store.query_events(
                    EventQuery(
                        session_id=session_id,
                        event_id=accepted_event.id,
                        limit=1,
                    )
                )
        except Exception:
            if not publication_uncertain:
                raise
            records = []
        if records:
            private_event = records[0].event
            if private_event.session_id != session_id:
                raise RuntimeError(
                    "Mutation acceptance event belongs to a different session: "
                    f"{private_event.session_id}"
                )
            return private_event, records[0].sequence
        if not publication_uncertain or not event_id_is_runtime_generated(accepted_event):
            raise RuntimeError("Mutation acceptance boundary has no unique durable sequence.")
        # The terminal append may not have committed, so no public sequence alias
        # exists. Preserve its positively runtime-generated identity only inside
        # the private marker; public projection replaces it with a fixed sentinel.
        return accepted_event, None

    def _mutation_acceptance_callbacks(
        *,
        mutation_id: str | None,
        mutation_kind: str,
        session_id: str,
        after_accept: Callable[[Event], Awaitable[None]] | None = None,
    ) -> _MutationAcceptanceCallbacks:
        """Compose route bookkeeping with an exact durable mutation boundary."""
        if mutation_id is not None:
            projected_mutation_id = cayu_app.redact_json(mutation_id)
            if type(projected_mutation_id) is not str:
                raise RuntimeError("Mutation-id projection returned a non-string value.")
            if projected_mutation_id != mutation_id:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Cayu-Mutation-ID contains a configured workload secret and "
                        "cannot be used as durable mutation authority."
                    ),
                )

        async def record_acceptance(
            accepted_event: Event,
            *,
            publication_uncertain: bool,
        ) -> None:
            # Route-owned setup remains part of acceptance. The mutation marker
            # is deliberately written last so it never claims that a request was
            # accepted when prerequisite setup failed.
            private_accepted_event, accepted_event_sequence = await _private_accepted_event(
                accepted_event,
                session_id=session_id,
                publication_uncertain=publication_uncertain,
            )
            if after_accept is not None:
                await after_accept(private_accepted_event)
            if mutation_id is None:
                return
            payload: dict[str, Any] = {
                "mutation_id": mutation_id,
                "mutation_kind": mutation_kind,
                "accepted_event_type": str(private_accepted_event.type),
            }
            if accepted_event_sequence is None:
                payload["accepted_event_id"] = private_accepted_event.id
            else:
                payload["accepted_event_sequence"] = accepted_event_sequence
            if publication_uncertain:
                # The terminal status is durable, but its preassigned event may
                # have committed before this marker or may be repaired after it.
                # Clients use this explicit exception to accept either ordering
                # without weakening normal mutation-boundary validation.
                payload["accepted_event_publication_uncertain"] = True
            marker = Event(
                type=EventType.SERVER_MUTATION_ACCEPTED,
                session_id=session_id,
                interaction_id=private_accepted_event.interaction_id,
                agent_name=private_accepted_event.agent_name,
                environment_name=private_accepted_event.environment_name,
                workflow_name=private_accepted_event.workflow_name,
                tool_name=private_accepted_event.tool_name,
                payload=payload,
            )
            if accepted_event_sequence is None:
                marker = event_with_runtime_payload_authority(marker, "accepted_event_id")
            await cayu_app._emit_event_private(marker)

        async def after_first_event(first_event: Event) -> None:
            await record_acceptance(first_event, publication_uncertain=False)

        async def after_terminal_publication_uncertain(
            error: TerminalEventPublicationUncertain,
        ) -> None:
            await record_acceptance(error.event, publication_uncertain=True)

        if mutation_id is None:
            return _MutationAcceptanceCallbacks(
                after_first_event=after_first_event if after_accept is not None else None,
                after_terminal_publication_uncertain=None,
            )
        return _MutationAcceptanceCallbacks(
            after_first_event=after_first_event,
            after_terminal_publication_uncertain=after_terminal_publication_uncertain,
        )

    @router.get(
        "/contract",
        response_model=ServerContractResponse,
        description=(
            "Return the versioned Cayu server contract. Authentication controls access "
            "to protected routes, but AuthContext.tenant is actor provenance only and "
            "does not filter or isolate Cayu data. Capability metadata supports "
            "presentation and discovery only; route enforcement remains authoritative."
        ),
        openapi_extra={"x-cayu-auth-context": auth_context_openapi_schema},
    )
    async def get_contract(
        response: Response,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        response.headers["Cache-Control"] = "private, no-store"
        return ServerContractResponse(
            api_prefix=api_prefix,
            sse=SseContract(session_follow=session_follow_contract),
            accounting=accounting_contract,
            client_generation=ClientGenerationContract(openapi_url=openapi_url),
            client=browser_client_contract,
            capabilities=capability_snapshot.project(
                auth_context,
                artifacts_configured=cayu_app.has_registered_artifact_store(),
                artifact_search_supported=artifact_search_available(
                    _artifact_stores_by_id(cayu_app), session_store
                ),
            ),
        )

    if evaluation_promotion is not None:
        register_evaluation_promotion_routes(
            bounded_evaluation_promotion_router,
            cayu_app=cayu_app,
            evaluation_promotion=evaluation_promotion,
            evaluation_promotion_pricing=evaluation_promotion_pricing,
            resolve_public_session_id=_resolve_public_session_id,
            protected=protected,
        )

    router.include_router(
        reporting_router(
            _BoundedPrivateJsonBodyRoute,
            store=None if eval_runtime is None else eval_runtime.store,
            registry=eval_registry,
            access=eval_reporting,
            cayu_app=cayu_app,
        )
    )

    register_eval_view_routes(
        bounded_evals_router,
        store=None if eval_runtime is None else eval_runtime.store,
        registry=eval_registry,
        protected=protected,
    )

    if eval_registry is not None:
        captured_eval_store = None if eval_runtime is None else eval_runtime.store
        _captured_source = register_captured_evaluation_routes(
            bounded_evals_router,
            bounded_captured_evaluation_router,
            cayu_app=cayu_app,
            eval_registry=eval_registry,
            captured_eval_store=captured_eval_store,
            resolve_public_session_id=_resolve_public_session_id,
            protected=protected,
        )

        register_eval_addition_routes(
            bounded_captured_evaluation_router,
            store=captured_eval_store,
            source=_captured_source,
            optional_auth_context=optional_auth_context,
        )

        register_evaluation_result_routes(
            bounded_captured_evaluation_router,
            cayu_app=cayu_app,
            eval_registry=eval_registry,
            captured_eval_store=captured_eval_store,
            protected=protected,
            optional_auth_context=optional_auth_context,
        )

        register_memory_report_routes(
            bounded_memory_report_router,
            captured_eval_store=captured_eval_store,
            active_eval_registry=(eval_registry if eval_runtime is None else eval_runtime.registry),
            protected=protected,
        )

    if eval_runtime is not None:
        eval_store = eval_runtime.store
        active_eval_registry = eval_runtime.registry

        register_captured_evaluation_launch_routes(
            bounded_captured_evaluation_router,
            cayu_app=cayu_app,
            eval_store=eval_store,
            active_eval_registry=active_eval_registry,
            require_current_captured_candidate=_captured_source.require_current,
            protected=protected,
            optional_auth_context=optional_auth_context,
        )

        register_judge_calibration_routes(
            bounded_evals_router,
            eval_store=eval_store,
            active_eval_registry=active_eval_registry,
            protected=protected,
        )

        register_suite_authoring_routes(
            bounded_evals_router,
            eval_store=eval_store,
            active_eval_registry=active_eval_registry,
            protected=protected,
        )

        register_suite_launch_routes(
            bounded_evals_router,
            eval_store=eval_store,
            active_eval_registry=active_eval_registry,
            protected=protected,
            optional_auth_context=optional_auth_context,
        )

        register_scenario_authoring_routes(
            bounded_evals_router,
            eval_store=eval_store,
            active_eval_registry=active_eval_registry,
            protected=protected,
        )

        register_scenario_launch_routes(
            bounded_evals_router,
            eval_store=eval_store,
            active_eval_registry=active_eval_registry,
            protected=protected,
            optional_auth_context=optional_auth_context,
        )

        register_corpus_management_routes(
            bounded_evals_router,
            eval_store=eval_store,
            active_eval_registry=active_eval_registry,
            protected=protected,
        )

        register_corpus_launch_routes(
            bounded_evals_router,
            eval_store=eval_store,
            active_eval_registry=active_eval_registry,
            optional_auth_context=optional_auth_context,
        )

        register_evaluation_run_routes(
            bounded_evals_router,
            eval_store=eval_store,
            active_eval_registry=active_eval_registry,
            captured_eval_store=captured_eval_store,
            protected=protected,
            optional_auth_context=optional_auth_context,
        )

    @router.get(
        "/system/diagnostics",
        response_model=SystemDiagnosticsResponse,
        description=(
            "Return bounded protected Cayu configuration and registration diagnostics. "
            "This is an explicit operator snapshot, not readiness, infrastructure "
            "monitoring, or an authorization token. It performs no dependency probes."
        ),
        openapi_extra={"x-cayu-auth-context": auth_context_openapi_schema},
    )
    async def get_system_diagnostics(
        response: Response,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        response.headers["Cache-Control"] = "private, no-store"
        fingerprints, total_count = cayu_app.artifact_store_registration_fingerprints(
            limit=MAX_SYSTEM_ARTIFACT_STORE_REGISTRATIONS,
        )
        return diagnostics_snapshot.project(
            auth_context,
            artifact_store_fingerprints=fingerprints,
            artifact_store_total_count=total_count,
            artifact_search_supported=artifact_search_available(
                _artifact_stores_by_id(cayu_app), session_store
            ),
        )

    @router.get(
        "/diagnostics/requests",
        response_model=RequestCostSummary,
        dependencies=protected,
        description=(
            "Summarize this process's recent request cost from the bounded in-memory "
            "request-timing buffer: per-route rate, wall time, apportioned CPU seconds, "
            "and the estimated share of `vcpu` CPUs. Records use route templates and "
            "keyed client hashes only. Returns `enabled: false` when request timing is off."
        ),
    )
    async def get_request_cost_diagnostics(
        response: Response,
        since_seconds: Annotated[
            float, Query(gt=0, le=MAX_REQUEST_COST_WINDOW_SECONDS)
        ] = DEFAULT_REQUEST_COST_WINDOW_SECONDS,
        vcpu: Annotated[float, Query(gt=0, le=1024)] = 1.0,
    ) -> RequestCostSummary:
        response.headers["Cache-Control"] = "private, no-store"
        if _request_timing is None:
            return disabled_request_cost_summary(
                requested_window_seconds=since_seconds,
                vcpu=vcpu,
            )
        return _request_timing.summary(since_seconds=since_seconds, vcpu=vcpu)

    # A provider call, so its body is bounded like the other control-plane actions.
    register_model_check_route(
        bounded_control_plane_router,
        cayu_app=cayu_app,
        protected=protected,
        price_book=generated_evals_pricing,
    )
    # Bounded like the control-plane actions: private responses, and invalid parameters
    # named without echoing the request.
    register_data_volume_routes(
        bounded_control_plane_router, optional_auth_context=optional_auth_context
    )

    @router.post(
        "/operations/snapshot",
        response_model=OperationalSnapshotResponse,
        responses=AGGREGATE_ENDPOINT_RESPONSES,
        dependencies=protected,
        description=(
            "Return exact current status counts from each configured store. Session and "
            "task sections are separate store-local snapshots and are not presented as "
            "one cross-store atomic read. Scope is the configured stores; authentication "
            "does not add tenant filtering."
        ),
    )
    async def get_operational_snapshot(body: OperationalSnapshotRequest):
        try:
            session_snapshot = await session_store.aggregate_operational_snapshot(
                body.session_filter
            )
        except NotImplementedError as exc:
            raise HTTPException(
                status_code=501,
                detail="The configured session store does not support aggregate snapshots.",
            ) from exc

        task_snapshot = None
        if not body.include_tasks:
            task_snapshot_status = "not_requested"
        elif task_store is None:
            task_snapshot_status = "not_configured"
        else:
            try:
                task_snapshot = await task_store.aggregate_operational_snapshot(body.task_filter)
            except NotImplementedError:
                task_snapshot_status = "unsupported"
            else:
                task_snapshot_status = "available"
        return OperationalSnapshotResponse(
            scope="configured_stores",
            cross_store_atomic=False,
            sessions=session_snapshot,
            task_snapshot_status=task_snapshot_status,
            tasks=task_snapshot,
        )

    async def get_usage_rollup(body: UsageRollupRequest, response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        if body.series is not None and not session_store.supports_usage_series:
            raise HTTPException(501, detail="Usage series are unsupported by this deployment.")
        if body.session_order == "cost" and session_store.supports_usage_cost_details is not True:
            raise HTTPException(
                501, detail="Usage cost details are unsupported by this deployment."
            )
        query = UsageRollupQuery(
            include_cost_candidates=body.session_order == "cost" and body.pricing is not None,
            series=body.series,
            start_at=body.start_at,
            end_at=body.end_at,
            sessions=body.session_filter,
            group_limit=body.group_limit,
            session_group_limit=body.session_group_limit,
            include_pricing_inputs=body.pricing is not None,
            pricing_input_limit=body.pricing_input_limit,
            pricing_tier_boundaries=()
            if body.pricing is None
            else body.pricing.input_token_tier_boundaries(),
        )
        unavailable_reason = None
        try:
            try:
                result = await read_usage_rollup(session_store, query)
            except UsageRollupResultTooLarge:
                if not query.include_cost_candidates:
                    raise
                # Discard the entire oversized snapshot and retry one ordinary
                # bounded token projection. Never combine two snapshots.
                query = query.model_copy(update={"include_cost_candidates": False})
                unavailable_reason = "candidate_byte_limit"
                result = await read_usage_rollup(session_store, query)
        except NotImplementedError as exc:
            raise HTTPException(
                status_code=501,
                detail="The configured session store does not support usage aggregates.",
            ) from exc
        except UsageRollupResultTooLarge as exc:
            raise HTTPException(
                status_code=413,
                detail="Usage rollup result exceeds the server byte limit.",
                headers={"Cache-Control": "private, no-store"},
            ) from exc
        except (UsageRollupInconsistent, ValidationError) as exc:
            raise HTTPException(
                status_code=500,
                detail="The configured session store returned an inconsistent usage projection.",
                headers={"Cache-Control": "private, no-store"},
            ) from exc
        report = build_usage_cost_report(
            result,
            body.pricing,
            session_order=body.session_order,
            session_limit=body.session_group_limit,
            group_limit=body.group_limit,
            unavailable_reason=unavailable_reason,
        )
        result = report.result
        _require_safe_usage_session_authority(cayu_app, result)
        if result.session_breakdown is not None:
            for group in result.session_breakdown.groups:
                group.title = usage_session_display(
                    _redact_control_plane_json(cayu_app, group.title, "usage_rollup.title")
                )
                group.agent_name = usage_session_display(
                    _redact_control_plane_json(
                        cayu_app, group.agent_name, "usage_rollup.agent_name"
                    )
                )
        response_value = UsageRollupResponse(
            series=result.series,
            scope="configured_session_store",
            time_basis="event.timestamp",
            session_filter_basis="current_session_attributes",
            as_of=result.as_of,
            start_at=result.start_at,
            end_at=result.end_at,
            accuracy=result.totals_accuracy,
            matching_session_count=result.matching_session_count,
            active_session_count=result.active_session_count,
            includes_active_sessions=result.includes_active_sessions,
            totals=result.totals,
            provider_breakdown=result.provider_breakdown,
            model_breakdown=result.model_breakdown,
            cost=report.cost,
            session_ranking=report.session_ranking,
            provider_cost_breakdown=report.provider_cost_breakdown,
            model_cost_breakdown=report.model_cost_breakdown,
            reported_costs=(
                None
                if result.reported_costs is None
                else _redact_control_plane_json(
                    cayu_app, result.reported_costs.model_dump(mode="json"), "reported_costs"
                )
            ),
            session_breakdown=None
            if result.session_breakdown is None
            else UsageSessionAggregateBreakdown.model_validate(
                result.session_breakdown.model_dump(mode="python")
            ),
            session_cost_breakdown=report.session_cost_breakdown,
        )
        if not json_utf8_size_within_limit(
            response_value.model_dump(mode="json"),
            MAX_USAGE_ROLLUP_RESULT_BYTES,
        ):
            raise HTTPException(
                status_code=413,
                detail=(
                    "Usage rollup exceeds the 4 MiB serialized response limit. "
                    "Reduce session_group_limit, group_limit, or pricing identity size."
                ),
                headers={"Cache-Control": "private, no-store"},
            )
        return response_value

    router.add_api_route(
        "/usage/rollup",
        get_usage_rollup,
        methods=["POST"],
        response_model=UsageRollupResponse,
        responses=USAGE_ROLLUP_ENDPOINT_RESPONSES,
        dependencies=heavy_read(),
        description=(
            "Aggregate usage-bearing events in a UTC-normalized half-open event-time "
            "window. Session filters apply to current session attributes. Totals remain "
            "exact when provider/model detail is bounded into an explicit remainder; "
            "callers may opt into a bounded per-session breakdown with its own exact "
            "remainder; "
            "cost is omitted from evaluation rather than reported partially when its "
            "price-input bound is exceeded. Scope is the configured session store; "
            "authentication does not add tenant filtering."
        ),
        route_class_override=_BoundedUsageRollupRoute,
    )
    register_usage_recompute_route(
        router,
        session_store=session_store,
        dependencies=heavy_read(),
        route_class=_BoundedUsageRollupRoute,
        redact=lambda value: _redact_control_plane_json(cayu_app, value, "usage_recompute"),
    )

    async def query_supervision_events(
        body: SupervisionEventsRequest,
        response: Response,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        response.headers["Cache-Control"] = "private, no-store"
        no_store = {"Cache-Control": "private, no-store"}
        if not session_store.supports_supervision_events:
            raise HTTPException(
                status_code=501,
                detail="The configured session store does not support supervision events.",
            )
        try:
            query = _supervision_event_query_from_request(body)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail="Invalid supervision events request.",
                headers=no_store,
            ) from exc
        try:
            page, anchors = await supervision_page_with_anchors(
                session_store,
                query,
                include_content=False,
                origin_tenant=None if auth_context is None else auth_context.tenant,
            )
        except SupervisionEventCursorInvalid as exc:
            raise HTTPException(
                status_code=422,
                detail="Invalid supervision event cursor.",
                headers=no_store,
            ) from exc
        except SupervisionEventResultTooLarge as exc:
            raise HTTPException(
                status_code=413,
                detail="Supervision events exceed the byte limit; request a smaller page.",
                headers=no_store,
            ) from exc
        sessions: dict[str, Session | None] = {}
        return SupervisionEventsResponse.model_validate(
            {
                "events": [
                    _serialize_supervision_event(cayu_app, event, anchors[event.sequence])
                    for event in page.events
                    # A touch that settled an inbox item is shown only to callers the
                    # inbox access rule lets see that item. Interrupts and steering
                    # settle no item.
                    if event.kind not in _SUPERVISION_INBOX_KINDS
                    or await inbox_gate.permits_attention(
                        auth_context,
                        event.session_id,
                        _SUPERVISION_INBOX_KINDS[event.kind],
                        event.attention_id,
                        sessions,
                    )
                ],
                "next_cursor": page.next_cursor,
                "has_more": page.has_more,
            }
        )

    router.add_api_route(
        "/supervision-events/query",
        query_supervision_events,
        methods=["POST"],
        response_model=SupervisionEventsResponse,
        responses=SUPERVISION_EVENTS_ENDPOINT_RESPONSES,
        dependencies=protected,
        description=(
            "Page settled approvals, denials, expiries, answers, manual recoveries, operator "
            "interrupts and steering messages across sessions, in durable sequence order, for "
            "a UTC-normalized half-open resolution-time window. Content is never included. "
            "Each record names the Release of the work it belongs to, and `release_id` filters "
            "by it. Session identity and step linkage are public aliases. An identity with a "
            "verified tenant sees only sessions whose invocation origin carries that tenant; an "
            "identity without a tenant reads the configured session store."
        ),
        route_class_override=_BoundedSupervisionEventsRoute,
    )

    async def _public_or_legacy_event_record(
        session_id: str,
        event_id: str,
    ) -> tuple[EventRecord | None, bool]:
        """Resolve a public alias without shadowing a legacy raw event ID."""

        if not event_id.startswith(PUBLIC_EVENT_ID_PREFIX):
            return None, False
        raw_records = await session_store.query_events(
            EventQuery(session_id=session_id, event_id=event_id, limit=1)
        )
        raw_record = raw_records[0] if raw_records else None
        sequence = public_event_sequence(event_id)
        if sequence is None:
            if raw_record is not None:
                return raw_record, True
            raise HTTPException(
                status_code=422,
                detail="Event reference contains a malformed Cayu public event alias.",
            )
        alias_records = await session_store.query_events(
            EventQuery(
                session_id=session_id,
                after_sequence=sequence - 1,
                limit=1,
            )
        )
        alias_record = (
            alias_records[0] if alias_records and alias_records[0].sequence == sequence else None
        )
        if (
            raw_record is not None
            and alias_record is not None
            and raw_record.sequence != alias_record.sequence
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Event reference is ambiguous between a legacy raw ID and "
                    "a Cayu public event alias."
                ),
            )
        return raw_record or alias_record, True

    async def _marker_record(session_id: str, event_id: str) -> EventRecord:
        """Persisted event named by a ``Last-Event-ID`` marker.

        Unknown event markers are rejected rather than silently widening the replay
        to full history. The explicit ``session_id:`` marker owns replay-from-start.
        """
        resolved, handled = await _public_or_legacy_event_record(session_id, event_id)
        if not handled:
            records = await session_store.query_events(
                EventQuery(session_id=session_id, event_id=event_id, limit=1)
            )
            resolved = records[0] if records else None
        if resolved is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Last-Event-ID event was not found in the requested session. "
                    f"Use `{SSE_REPLAY_START_MARKER_FORMAT}` only for explicit "
                    "replay from the beginning."
                ),
            )
        return resolved

    async def _marker_terminal_boundary_id(marker_record: EventRecord) -> str | None:
        """Resolve terminal lineage represented by a durable replay marker.

        Terminal events carry their own lineage. Terminal-hook telemetry names its
        terminal event explicitly, but that reference still has to resolve to a
        matching durable record in the same operation epoch. Interruption-cascade
        telemetry is also runtime-owned and post-terminal, but does not carry an
        explicit reference, so resolve its latest prior terminal event. Reject both
        indirect associations if a later operation started before the marker.
        """
        marker_event = marker_record.event
        if marker_event.type in _REPLAY_TERMINAL_EVENT_TYPES:
            return marker_event.id

        terminal_record: EventRecord | None = None
        if marker_event.type in _REPLAY_TERMINAL_LINEAGE_EVENT_TYPES:
            referenced_terminal_id = _replay_terminal_boundary_id(marker_event)
            if referenced_terminal_id is None:
                return None
            terminal_records = await session_store.query_events(
                EventQuery(
                    session_id=marker_event.session_id,
                    event_id=referenced_terminal_id,
                    limit=1,
                )
            )
            if not terminal_records:
                return None
            candidate = terminal_records[0]
            if (
                candidate.sequence >= marker_record.sequence
                or candidate.event.type != marker_event.payload.get("terminal_event_type")
                or candidate.event.type not in _REPLAY_TERMINAL_EVENT_TYPES
            ):
                return None
            terminal_record = candidate
        elif marker_event.type in _REPLAY_POST_TERMINAL_EVENT_TYPES:
            terminal_records = await session_store.query_events(
                EventQuery(
                    session_id=marker_event.session_id,
                    event_types=tuple(sorted(_REPLAY_TERMINAL_EVENT_TYPES, key=str)),
                    before_sequence=marker_record.sequence,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
            )
            if terminal_records:
                terminal_record = terminal_records[0]
        else:
            return None

        if terminal_record is None:
            return None
        later_operation_starts = await session_store.query_events(
            EventQuery(
                session_id=marker_event.session_id,
                event_types=tuple(sorted(_REPLAY_OPERATION_START_EVENT_TYPES, key=str)),
                after_sequence=terminal_record.sequence,
                before_sequence=marker_record.sequence,
                limit=1,
            )
        )
        if later_operation_starts:
            return None
        return terminal_record.event.id

    async def _terminal_boundary_behind_cursor(
        terminal_record: EventRecord,
        cursor: int | None,
    ) -> bool:
        """Whether a follower already passed this terminal event in its epoch."""

        if cursor is None or terminal_record.sequence > cursor:
            return False
        later_operation_starts = await session_store.query_events(
            EventQuery(
                session_id=terminal_record.event.session_id,
                event_types=tuple(sorted(_REPLAY_OPERATION_START_EVENT_TYPES, key=str)),
                after_sequence=terminal_record.sequence,
                before_sequence=cursor + 1,
                limit=1,
            )
        )
        return not later_operation_starts

    async def _stream_durable_session_events(
        *,
        session_id: str,
        initial_status: SessionStatus,
        after_sequence: int | None,
        marker_record: EventRecord | None,
        include_event: Callable[[Event], bool] | None = None,
        end_on_terminal: bool = False,
        inspect_payload: bool = False,
    ) -> AsyncIterator[dict[str, str]]:
        """Replay durable events after a boundary and follow until terminal.

        Mutation reconnects and the read-only follow stream share this loop:
        bounded pages, store polling that backs off from 50 ms to 1 s while the
        session is quiet, terminal-boundary detection, and the idle timeout.
        ``include_event`` only selects which events are sent; every record still
        advances the cursor, resets the idle deadline, and feeds terminal
        tracking. ``end_on_terminal`` adds the follow stream's final ``end``
        frame, and also closes when the latest terminal event is already behind
        the cursor with no later operation start. A follower then never waits on
        a finished session because its start boundary was an unclassified event
        or because it read the terminal event before the terminal status.
        """
        public_session_id = cayu_app.project_session_id_for_exposure(session_id)
        replay_after_sequence = after_sequence
        operation_in_progress = initial_status in _REPLAY_ACTIVE_SESSION_STATUSES
        observed_terminal_event_id = (
            None
            if marker_record is None or operation_in_progress
            else await _marker_terminal_boundary_id(marker_record)
        )
        loop = asyncio.get_running_loop()
        idle_deadline = loop.time() + replay_idle_timeout_s
        poll_interval = _REPLAY_POLL_INTERVAL_MIN_S

        while True:
            page = await session_store.query_events(
                EventQuery(
                    session_id=session_id,
                    after_sequence=replay_after_sequence,
                    limit=SSE_REPLAY_PAGE_EVENTS,
                )
            )
            for record in page:
                message: dict[str, str] | None = None
                if include_event is None or include_event(record.event):
                    try:
                        event = cayu_app._project_persisted_event_record_for_exposure(record).event
                        if inspect_payload:
                            event = event.model_copy(
                                update={"payload": redact_inspection_value(event.payload)}
                            )
                        message = event_to_sse_message(event)
                    except SseEventFrameTooLargeError as exc:
                        yield _stream_error_sse_message(
                            cayu_app,
                            exc,
                            kind="observer",
                            code="event_frame_too_large",
                            retryable=False,
                            session_id=session_id,
                        )
                        return
                replay_after_sequence = record.sequence
                terminal_boundary_id = _replay_terminal_boundary_id(record.event)
                if record.event.type in _REPLAY_TERMINAL_EVENT_TYPES:
                    observed_terminal_event_id = terminal_boundary_id
                    operation_in_progress = False
                elif record.event.type in _REPLAY_OPERATION_START_EVENT_TYPES:
                    observed_terminal_event_id = None
                    operation_in_progress = True
                elif (
                    terminal_boundary_id is not None
                    and not operation_in_progress
                    and terminal_boundary_id != observed_terminal_event_id
                ):
                    # A hook may establish a boundary when replay began after
                    # the terminal event. Validate its durable reference and
                    # operation epoch before trusting payload-carried lineage.
                    validated_boundary_id = await _marker_terminal_boundary_id(record)
                    if validated_boundary_id is not None:
                        observed_terminal_event_id = validated_boundary_id
                elif operation_in_progress:
                    observed_terminal_event_id = None
                if message is not None:
                    yield message
            if page:
                idle_deadline = loop.time() + replay_idle_timeout_s
                poll_interval = _REPLAY_POLL_INTERVAL_MIN_S
            if len(page) == SSE_REPLAY_PAGE_EVENTS:
                continue
            current = await session_store.load_state(session_id)
            if current is None:
                return
            terminal_event_type = _REPLAY_TERMINAL_EVENT_BY_STATUS.get(current.status)
            if terminal_event_type is not None:
                terminal_records = await session_store.query_events(
                    EventQuery(
                        session_id=session_id,
                        event_type=terminal_event_type,
                        order_by=EventOrder.SEQUENCE_DESC,
                        limit=1,
                    )
                )
                if terminal_records and (
                    observed_terminal_event_id == terminal_records[0].event.id
                    or (
                        end_on_terminal
                        and await _terminal_boundary_behind_cursor(
                            terminal_records[0],
                            replay_after_sequence,
                        )
                    )
                ):
                    if end_on_terminal:
                        yield session_follow_end_message(
                            session_id=public_session_id,
                            status=str(current.status),
                        )
                    return
            elif current.status in _REPLAY_ACTIVE_SESSION_STATUSES:
                operation_in_progress = True
                observed_terminal_event_id = None
            else:
                if end_on_terminal:
                    yield session_follow_end_message(
                        session_id=public_session_id,
                        status=str(current.status),
                    )
                return
            remaining = idle_deadline - loop.time()
            if remaining <= 0:
                timeout_error = TimeoutError(
                    f"Replay for session {session_id} received no events for "
                    f"{replay_idle_timeout_s:g} seconds."
                )
                yield _stream_error_sse_message(
                    cayu_app,
                    timeout_error,
                    kind="observer",
                    code="replay_idle_timeout",
                    retryable=True,
                    session_id=session_id,
                )
                return
            await asyncio.sleep(min(poll_interval, remaining))
            poll_interval = _next_replay_poll_interval(
                poll_interval,
                received_events=bool(page),
            )

    async def _replay_events_response(
        http_request: Request,
        *,
        expected_session_id: str | None = None,
    ) -> EventSourceResponse | None:
        """SSE resume for reconnecting clients (``Last-Event-ID`` header).

        Instead of starting new work, replay the session's persisted events after the
        last one the client saw and keep following until the session reaches a
        terminal status (the detached pump finishes the run even after a disconnect).
        """
        last_event_id = http_request.headers.get("last-event-id")
        if last_event_id is None:
            return None
        marker_record: EventRecord | None = None
        public_expected_session_id: str | None = None
        if expected_session_id is not None:
            expected_session_id = await _resolve_public_session_id(expected_session_id)
            public_expected_session_id = cayu_app.project_session_id_for_exposure(
                expected_session_id
            )
        marker = parse_last_event_id(
            last_event_id,
            expected_session_id=expected_session_id,
            public_session_id=public_expected_session_id,
        )
        if marker is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Last-Event-ID must use a session-bound Cayu public event id "
                    f"or the explicit `{SSE_REPLAY_START_MARKER_FORMAT}` start marker."
                ),
            )
        session_id, last_seen_event_id = marker
        if expected_session_id is not None:
            if session_id == public_expected_session_id:
                # A legacy/imported secret-bearing session has a safe marker on
                # the wire. The request's private session identity scopes this
                # otherwise non-unique presentation value before any query.
                session_id = expected_session_id
            elif session_id != expected_session_id:
                raise HTTPException(
                    status_code=422,
                    detail="Last-Event-ID session does not match the request session_id.",
                )
        state = await session_store.load_state(session_id)
        if state is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Session not found: {cayu_app.project_session_id_for_exposure(session_id)}"
                ),
            )
        if last_seen_event_id is not None:
            # Public aliases and legacy raw IDs share one disambiguating lookup.
            marker_record = await _marker_record(session_id, last_seen_event_id)
        after_sequence = None if marker_record is None else marker_record.sequence

        return EventSourceResponse(
            _stream_durable_session_events(
                session_id=session_id,
                initial_status=state.status,
                after_sequence=after_sequence,
                marker_record=marker_record,
            ),
            send_timeout=SSE_SEND_TIMEOUT_SECONDS,
        )

    @bounded_control_plane_router.post(
        "/run",
        response_class=EventSourceResponse,
        responses=RUN_ENDPOINT_RESPONSES,
    )
    async def run_agent(
        body: RunBody,
        http_request: Request,
        trace_metadata: TraceContextMetadata,
        mutation_id: MutationIdHeader = None,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        replay = await _replay_events_response(
            http_request,
            expected_session_id=body.session_id,
        )
        if replay is not None:
            return replay
        runtime_generated_session_id = f"session-{uuid4().hex}" if body.session_id is None else None
        session_id = body.session_id or runtime_generated_session_id
        if session_id is None:
            raise AssertionError("Run route did not assign a session identity.")

        if task_store is not None:
            task_id = str(uuid4())

            async def create_run_task(first_event: Event) -> None:
                if first_event.session_id not in {
                    session_id,
                    cayu_app.project_session_id_for_exposure(session_id),
                }:
                    raise RuntimeError(
                        "Run acceptance event belongs to a different session: "
                        f"{first_event.session_id}"
                    )
                snapshot = await session_store.load_invocation_snapshot(session_id)
                if snapshot is None:
                    raise RuntimeError(f"Run session disappeared during acceptance: {session_id}")
                # The runtime is paused at ``first_event`` while this callback
                # executes. COMPLETED/FAILED therefore describe a terminal-prefix
                # stream that needs no task. INTERRUPTING/INTERRUPTED can instead
                # be a concurrent operator request; the task must still be linked
                # so the interrupted session can resume it later.
                if snapshot.status in {SessionStatus.COMPLETED, SessionStatus.FAILED}:
                    return
                redacted_prompt = cayu_app.redact_json(body.prompt)
                if type(redacted_prompt) is not str:
                    raise TypeError("CayuApp prompt redaction must return a string.")
                task_request = task_create_with_runtime_invocation(
                    TaskCreate(
                        task_id=task_id,
                        type="run",
                        title=_bounded_run_task_title(redacted_prompt),
                        session_id=session_id,
                        assigned_agent_name=body.agent,
                        input={"prompt": redacted_prompt},
                    ),
                    source=TaskExecutionSource.HTTP_RUN,
                    session_invocation=snapshot,
                )
                await task_store.create_running_task(
                    task_request,
                    session_invocation=snapshot,
                )

            after_accept = create_run_task
        else:
            task_id = None
            after_accept = None

        request = RunRequest(
            agent_name=body.agent,
            title=body.title,
            session_id=session_id,
            target=body.target,
            failover=body.failover,
            causal_budget_id=body.causal_budget_id,
            task_id=task_id,
            labels=body.labels,
            messages=[Message.text("user", body.prompt)],
            budget_limits=body.budget_limits,
            retry_policy=body.retry_policy,
            structured_output=body.structured_output,
            tool_completion=body.tool_completion,
            max_steps=(
                body.max_steps
                if "max_steps" in body.model_fields_set
                else cayu_app.config.run.max_steps
            ),
            metadata=trace_metadata,
        )
        run_default_overrides: dict[str, object] = {}
        if "limits" in body.model_fields_set:
            run_default_overrides["limits"] = body.limits
        if "thinking" in body.model_fields_set:
            run_default_overrides["thinking"] = body.thinking
        if run_default_overrides:
            request = request.model_copy(update=run_default_overrides)
        runtime_authority_fields = tuple(
            field_name
            for field_name, generated in (
                ("session_id", runtime_generated_session_id is not None),
                ("task_id", task_id is not None),
            )
            if generated
        )
        if runtime_authority_fields:
            request = run_request_with_runtime_generated_authority(
                request,
                *runtime_authority_fields,
            )
        try:
            verified_origin = (
                None
                if auth_context is None
                else InvocationOrigin(
                    trust=InvocationOriginTrust.SERVER_VERIFIED,
                    subject=auth_context.subject,
                    tenant=auth_context.tenant,
                )
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="Authenticated identity is not valid durable invocation provenance.",
            ) from exc
        request = run_request_with_runtime_invocation(
            request,
            source=SessionExecutionSource.HTTP_RUN,
            verified_origin=verified_origin,
        )
        return await _accepted_event_stream_response(
            cayu_app.run(request),
            cayu_app=cayu_app,
            session_id=session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="run",
                session_id=session_id,
                after_accept=after_accept,
            ),
            continues_session=False,
        )

    @bounded_control_plane_router.post(
        "/resume",
        dependencies=protected,
        response_class=EventSourceResponse,
        responses=BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    )
    async def resume_agent(
        body: ResumeBody,
        http_request: Request,
        trace_metadata: TraceContextMetadata,
        auth_context: AuthContext | None = optional_auth_context,
        mutation_id: MutationIdHeader = None,
    ):
        replay = await _replay_events_response(
            http_request,
            expected_session_id=body.session_id,
        )
        if replay is not None:
            return replay
        session_id = await _resolve_public_session_id(body.session_id)
        session = await session_store.load(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {body.session_id}",
            )

        profile_adoption = _request_profile_adoption(auth_context, body.profile_adoption)

        request = ResumeRequest(
            session_id=body.session_id,
            task_worker_id=body.task_worker_id,
            task_handoff_id=body.task_handoff_id,
            messages=[Message.text("user", body.prompt)],
            profile_adoption=profile_adoption,
            failover=body.failover,
            budget_limits=body.budget_limits,
            metadata=trace_metadata,
            loop_policies=await _continuation_loop_policies(session_id),
        )
        run_default_overrides: dict[str, object] = {}
        if "structured_output" in body.model_fields_set:
            run_default_overrides["structured_output"] = body.structured_output
        if "max_steps" in body.model_fields_set:
            run_default_overrides["max_steps"] = body.max_steps
        if "limits" in body.model_fields_set:
            run_default_overrides["limits"] = body.limits
        if "thinking" in body.model_fields_set:
            run_default_overrides["thinking"] = body.thinking
        if "retry_policy" in body.model_fields_set:
            run_default_overrides["retry_policy"] = body.retry_policy
        if "tool_completion" in body.model_fields_set:
            run_default_overrides["tool_completion"] = body.tool_completion
        if run_default_overrides:
            request = request.model_copy(update=run_default_overrides)
        request = _with_runtime_resume_transport_metadata(request, trace_metadata)

        return await _accepted_event_stream_response(
            cayu_app.resume(request),
            cayu_app=cayu_app,
            session_id=session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="resume",
                session_id=session_id,
            ),
            conflict_error_types=(RuntimeError, TimeoutError, ValueError),
        )

    @router.post(
        "/sessions/{session_id}/compact",
        response_class=EventSourceResponse,
        responses=STREAMING_ENDPOINT_RESPONSES,
    )
    async def compact_session(
        session_id: PersistableNonBlankString,
        body: CompactSessionBody,
        http_request: Request,
        auth_context: AuthContext | None = optional_auth_context,
        mutation_id: MutationIdHeader = None,
    ):
        replay = await _replay_events_response(
            http_request,
            expected_session_id=session_id,
        )
        if replay is not None:
            return replay
        private_session_id = await _resolve_public_session_id(session_id)
        session = await session_store.load(private_session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {session_id}",
            )

        request = CompactSessionRequest(
            session_id=session_id,
            idempotency_key=body.idempotency_key,
            expected_run_epoch=body.expected_run_epoch,
            expected_transcript_cursor=body.expected_transcript_cursor,
            instructions=body.instructions,
            limits=body.limits,
            budget_limits=body.budget_limits,
            requested_by=_request_interruption_actor(auth_context, body.requested_by),
        )
        return await _accepted_event_stream_response(
            cayu_app.compact_session(request),
            cayu_app=cayu_app,
            session_id=private_session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="session.compact",
                session_id=private_session_id,
            ),
            conflict_error_types=(RuntimeError, TimeoutError, ValueError),
        )

    @session_message_router.post(
        "/sessions/{session_id}/messages",
        response_class=EventSourceResponse,
        responses={**STREAMING_ENDPOINT_RESPONSES, **SESSION_MESSAGE_ENDPOINT_RESPONSES},
    )
    async def enqueue_session_message(
        session_id: NonBlankString,
        body: EnqueueSessionMessageBody,
        http_request: Request,
        context: SessionMessageAccessContext = session_message_context,
        mutation_id: MutationIdHeader = None,
    ):
        if body.requested_by is not None:
            raise HTTPException(
                status_code=400, detail="Session-message actors are derived from authentication."
            )
        request = EnqueueSessionMessageRequest(
            session_id=session_id,
            idempotency_key=body.idempotency_key,
            content=body.content,
            message=body.message,
            delivery_mode=body.delivery_mode,
            conditions=body.conditions,
        )
        await cayu_app._authorize_session_message_enqueue(request, context=context)
        if "last-event-id" in http_request.headers:
            raise HTTPException(
                status_code=400,
                detail="Retry session-message acceptance with the identical request body.",
            )
        private_session_id = await _resolve_public_session_id(session_id)

        async def operation() -> AsyncIterator[Event]:
            try:
                result = await cayu_app._enqueue_session_message_from_http(request, context=context)
            except SessionMessageAccessDenied:
                raise
            except (ValueError, TypeError, KeyError):
                raise SessionMessageConflict() from None
            except Exception:
                raise RuntimeError("Session-message operation failed.") from None
            yield result.event

        return await _accepted_event_stream_response(
            operation(),
            cayu_app=cayu_app,
            session_id=private_session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="session.message.enqueue",
                session_id=private_session_id,
            ),
            conflict_error_types=(SessionMessageConflict,),
        )

    @session_message_router.get(
        "/sessions/{session_id}/messages",
        response_model=SessionMessageInspection,
    )
    async def inspect_session_messages(
        session_id: str,
        http_request: Request,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        cursor_session_instance_id: Annotated[
            str | None, Query(min_length=1, max_length=512)
        ] = None,
        cursor_through_ordering_key: Annotated[
            int | None, Query(ge=0, le=MAX_DURABLE_JSON_INTEGER)
        ] = None,
        cursor_after_priority: Annotated[int | None, Query(ge=0, le=2)] = None,
        cursor_after_ordering_key: Annotated[
            int | None, Query(ge=0, le=MAX_DURABLE_JSON_INTEGER)
        ] = None,
        context: SessionMessageAccessContext = session_message_context,
    ) -> SessionMessageInspection:
        allowed = {
            "limit",
            "cursor_session_instance_id",
            "cursor_through_ordering_key",
            "cursor_after_priority",
            "cursor_after_ordering_key",
        }
        if any(
            key not in allowed or len(http_request.query_params.getlist(key)) != 1
            for key in http_request.query_params
        ):
            raise HTTPException(status_code=422, detail="Invalid session-message query.")
        values = (
            cursor_session_instance_id,
            cursor_through_ordering_key,
            cursor_after_priority,
            cursor_after_ordering_key,
        )
        cursor = None
        if any(value is not None for value in values):
            if (
                cursor_session_instance_id is None
                or cursor_through_ordering_key is None
                or cursor_after_priority is None
                or cursor_after_ordering_key is None
            ):
                raise HTTPException(status_code=422, detail="Incomplete session-message cursor.")
            try:
                cursor = SessionMessageCursor(
                    session_instance_id=cursor_session_instance_id,
                    through_ordering_key=cursor_through_ordering_key,
                    after_priority=cursor_after_priority,
                    after_ordering_key=cursor_after_ordering_key,
                )
            except (ValueError, TypeError):
                raise HTTPException(
                    status_code=422, detail="Invalid session-message cursor."
                ) from None
        return await cayu_app.inspect_session_messages(
            SessionMessageQuery(session_id=session_id, cursor=cursor, limit=limit),
            context=context,
        )

    @session_message_router.post(
        "/sessions/{session_id}/messages/source-snapshot",
        response_model=SessionMessageSource,
    )
    async def snapshot_session_message_source(
        session_id: str,
        body: SessionMessageSourceBody,
        context: SessionMessageAccessContext = session_message_context,
    ) -> SessionMessageSource:
        return await cayu_app.snapshot_session_message_source(
            session_id,
            context=context,
            include_transcript_digest=body.include_transcript_digest,
            include_checkpoint_digest=body.include_checkpoint_digest,
        )

    async def _apply_session_message_action(
        session_id: str,
        queue_id: str,
        body: SessionMessageActionBody,
        context: SessionMessageAccessContext,
        action: Literal["withdraw", "quarantine"],
    ) -> SessionMessageActionResult:
        return await cayu_app._apply_session_message_action_from_http(
            SessionMessageActionRequest(
                session_id=session_id,
                queue_id=queue_id,
                session_instance_id=body.session_instance_id,
                idempotency_key=body.idempotency_key,
                expected_revision=body.expected_revision,
                action=action,
            ),
            context=context,
        )

    @session_message_router.post(
        "/sessions/{session_id}/messages/{queue_id}/withdraw",
        response_model=SessionMessageActionResult,
    )
    async def withdraw_session_message(
        session_id: str,
        queue_id: str,
        body: SessionMessageActionBody,
        context: SessionMessageAccessContext = session_message_context,
    ) -> SessionMessageActionResult:
        return await _apply_session_message_action(session_id, queue_id, body, context, "withdraw")

    @session_message_router.post(
        "/sessions/{session_id}/messages/{queue_id}/quarantine",
        response_model=SessionMessageActionResult,
    )
    async def quarantine_session_message(
        session_id: str,
        queue_id: str,
        body: SessionMessageActionBody,
        context: SessionMessageAccessContext = session_message_context,
    ) -> SessionMessageActionResult:
        return await _apply_session_message_action(
            session_id, queue_id, body, context, "quarantine"
        )

    @bounded_control_plane_router.post(
        "/sessions/{session_id}/interrupt",
        response_class=EventSourceResponse,
        responses=BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    )
    async def interrupt_session(
        session_id: NonBlankString,
        http_request: Request,
        body: InterruptSessionBody | None = None,
        auth_context: AuthContext | None = optional_auth_context,
        mutation_id: MutationIdHeader = None,
    ):
        replay = await _replay_events_response(
            http_request,
            expected_session_id=session_id,
        )
        if replay is not None:
            return replay
        private_session_id = await _resolve_public_session_id(session_id)
        session = await session_store.load(private_session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {session_id}",
            )
        if session.status not in _SERVER_INTERRUPTIBLE_SESSION_STATUSES:
            raise HTTPException(
                status_code=409,
                detail=f"Session cannot be interrupted from status: {session.status.value}",
            )

        request = InterruptSessionRequest(
            session_id=session_id,
            reason=body.reason if body is not None else None,
            metadata=body.metadata if body is not None else {},
            requested_by=_request_interruption_actor(
                auth_context,
                body.requested_by if body is not None else None,
            ),
        )
        return await _accepted_event_stream_response(
            cayu_app.interrupt_session(request),
            cayu_app=cayu_app,
            session_id=private_session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="interrupt",
                session_id=private_session_id,
            ),
            conflict_error_types=(RuntimeError, TimeoutError, ValueError),
        )

    @bounded_control_plane_router.post(
        "/provider-operations/resolve",
        response_class=EventSourceResponse,
        responses=BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    )
    async def resolve_provider_operation(
        body: ProviderOperationResolutionBody,
        http_request: Request,
        auth_context: AuthContext | None = optional_auth_context,
        mutation_id: MutationIdHeader = None,
    ):
        replay = await _replay_events_response(
            http_request,
            expected_session_id=body.session_id,
        )
        if replay is not None:
            return replay
        session_id = await _resolve_public_session_id(body.session_id)
        if await session_store.load_state(session_id) is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {body.session_id}",
            )
        request = ProviderOperationResolutionRequest(
            session_id=body.session_id,
            task_worker_id=body.task_worker_id,
            task_handoff_id=body.task_handoff_id,
            stage_id=body.stage_id,
            expected_run_epoch=body.expected_run_epoch,
            action=body.action,
            reason=body.reason,
            metadata=body.metadata,
            resolved_by=_request_resolution_actor(auth_context, body.resolved_by),
        )
        return await _accepted_event_stream_response(
            cayu_app.resolve_provider_operation(request),
            cayu_app=cayu_app,
            session_id=session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="provider_operation.resolve",
                session_id=session_id,
            ),
            conflict_error_types=(RuntimeError, TimeoutError, ValueError),
        )

    async def _review_item_permitted(
        auth_context: AuthContext, session_id: str, view: HumanReviewView
    ) -> bool:
        """Whether the inbox access rule allows the interaction a review is for."""
        approval = view.kind == "tool_approval"
        return await inbox_gate.permits_item(
            auth_context,
            await _resolve_public_session_id(session_id),
            ("approval", "recovery") if approval else ("question", "recovery"),
            **{"approval_id" if approval else "input_id": view.interaction_id},
        )

    @router.get("/sessions/{session_id}/human-review", response_model=HumanReviewView)
    async def inspect_human_review(
        session_id: str,
        purpose: Annotated[str, Query(min_length=1, max_length=128)],
        auth_context: AuthContext | None = optional_auth_context,
    ):
        if auth_context is None:
            raise HTTPException(
                status_code=403, detail="Human-review inspection requires authentication."
            )
        try:
            view = await cayu_app.inspect_human_review(
                session_id,
                context=HumanReviewContext(
                    recipient=auth_context.subject,
                    tenant=auth_context.tenant,
                    purpose=purpose,
                ),
            )
        except (HumanReviewDenied, KeyError, ValueError):
            raise HTTPException(
                status_code=403, detail="Human-review access is not authorized."
            ) from None
        if view.kind is not None and not await _review_item_permitted(
            auth_context, session_id, view
        ):
            raise HTTPException(status_code=403, detail="Human-review access is not authorized.")
        return JSONResponse(
            view.model_dump(mode="json"),
            headers={
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @router.post(
        "/sessions/{session_id}/human-review/long-field",
        response_model=HumanReviewLongFieldView,
    )
    async def read_human_review_long_field(
        session_id: str,
        body: HumanReviewLongFieldBody,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        """Read one long field of the current protected review, whole.

        ``review_reference`` is the reference of the view listing ``key`` in its
        ``long_fields``; it must name the authenticated caller, who needs inspect
        and decide permission. A changed or no longer permitted review answers 409.
        """
        reference = body.review_reference
        if (
            auth_context is None
            or reference.context.recipient != auth_context.subject
            or reference.context.tenant != auth_context.tenant
        ):
            raise HTTPException(
                status_code=403, detail="Human-review recipient does not match authentication."
            )
        try:
            # The inbox access rule applies to the interaction the review is for.
            current = await cayu_app.inspect_human_review(session_id, context=reference.context)
            if current.kind is None:
                raise HumanReviewConflict()
            if not await _review_item_permitted(auth_context, session_id, current):
                raise HumanReviewDenied()
            field = await cayu_app.read_human_review_long_field(
                session_id, reference=reference, key=body.key
            )
        except HumanReviewConflict:
            raise HTTPException(
                status_code=409, detail="Human-review content is no longer current; inspect again."
            ) from None
        except (HumanReviewDenied, KeyError, ValueError):
            raise HTTPException(
                status_code=403, detail="Human-review access is not authorized."
            ) from None
        return JSONResponse(
            field.model_dump(mode="json"),
            headers={
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @bounded_control_plane_router.post(
        "/tool-approvals/resolve",
        response_class=EventSourceResponse,
        responses=BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    )
    async def resolve_tool_approval(
        body: ToolApprovalBody,
        http_request: Request,
        auth_context: AuthContext | None = optional_auth_context,
        mutation_id: MutationIdHeader = None,
    ):
        if body.review_reference is not None and (
            auth_context is None
            or body.review_reference.context.recipient != auth_context.subject
            or body.review_reference.context.tenant != auth_context.tenant
        ):
            raise HTTPException(
                status_code=403, detail="Human-review recipient does not match authentication."
            )
        if body.review_reference is not None and (
            auth_context is None
            or body.review_reference.context.recipient != auth_context.subject
            or body.review_reference.context.tenant != auth_context.tenant
        ):
            raise HTTPException(
                status_code=403, detail="Human-review recipient does not match authentication."
            )
        try:
            await cayu_app.require_human_review_resolution_authority(
                body.session_id, body.review_reference
            )
        except HumanReviewDenied:
            raise HTTPException(
                status_code=403, detail="Human-review decision is not authorized."
            ) from None
        await _require_settle_access(
            auth_context,
            session_id=body.session_id,
            kinds=("approval",),
            approval_id=body.approval_id,
        )
        replay = await _replay_events_response(
            http_request,
            expected_session_id=body.session_id,
        )
        if replay is not None:
            return replay
        session_id = await _resolve_public_session_id(body.session_id)
        session = await session_store.load(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {body.session_id}",
            )

        request = ToolApprovalRequest(
            review_reference=body.review_reference,
            session_id=body.session_id,
            task_worker_id=body.task_worker_id,
            task_handoff_id=body.task_handoff_id,
            approval_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.approval_id,
                field_name="approval_id",
            ),
            tool_round_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.tool_round_id,
                field_name="tool_round_id",
            ),
            tool_call_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.tool_call_id,
                field_name="tool_call_id",
            ),
            decision=body.decision,
            arguments=body.arguments,
            reason=body.reason,
            metadata=body.metadata,
            resolved_by=_request_resolution_actor(auth_context, body.resolved_by),
            max_steps=body.max_steps,
            limits=body.limits,
            budget_limits=body.budget_limits,
            retry_policy=body.retry_policy,
            structured_output=body.structured_output,
            thinking=body.thinking,
            profile_adoption=_request_profile_adoption(auth_context, body.profile_adoption),
            loop_policies=await _continuation_loop_policies(session_id),
        )

        request = with_approver_access(
            request,
            app=cayu_app,
            person=auth_context,
            gate=inbox_gate,
            workflow=None if knowledge_store is None else _knowledge_review_workflow(),
            roles=role_policy if isinstance(role_policy, ControlPlaneRoles) else None,
            seen=body.knowledge_seen,
        )
        return await _accepted_event_stream_response(
            cayu_app.resolve_tool_approval(request),
            cayu_app=cayu_app,
            session_id=session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="tool_approval.resolve",
                session_id=session_id,
            ),
            conflict_error_types=(RuntimeError, TimeoutError, ValueError),
        )

    @bounded_control_plane_router.post(
        "/tool-approvals/recover",
        response_class=EventSourceResponse,
        responses=BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    )
    async def recover_tool_approval(
        body: ToolApprovalRecoveryBody,
        http_request: Request,
        auth_context: AuthContext | None = optional_auth_context,
        mutation_id: MutationIdHeader = None,
    ):
        if body.review_reference is not None and (
            auth_context is None
            or body.review_reference.context.recipient != auth_context.subject
            or body.review_reference.context.tenant != auth_context.tenant
        ):
            raise HTTPException(
                status_code=403, detail="Human-review recipient does not match authentication."
            )
        try:
            await cayu_app.require_human_review_resolution_authority(
                body.session_id, body.review_reference
            )
        except HumanReviewDenied:
            raise HTTPException(
                status_code=403, detail="Human-review decision is not authorized."
            ) from None
        await _require_settle_access(
            auth_context,
            session_id=body.session_id,
            kinds=("recovery",),
            approval_id=body.approval_id,
            round_id=body.tool_round_id,
            tool_call_id=body.tool_call_id,
        )
        replay = await _replay_events_response(
            http_request,
            expected_session_id=body.session_id,
        )
        if replay is not None:
            return replay
        session_id = await _resolve_public_session_id(body.session_id)
        session = await session_store.load(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {body.session_id}",
            )

        request = ToolApprovalRecoveryRequest(
            review_reference=body.review_reference,
            session_id=body.session_id,
            task_worker_id=body.task_worker_id,
            task_handoff_id=body.task_handoff_id,
            approval_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.approval_id,
                field_name="approval_id",
            ),
            tool_round_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.tool_round_id,
                field_name="tool_round_id",
            ),
            tool_call_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.tool_call_id,
                field_name="tool_call_id",
            ),
            outcome=body.outcome,
            message=body.message,
            structured=body.structured,
            artifacts=body.artifacts,
            reason=body.reason,
            metadata=body.metadata,
            resolved_by=_request_resolution_actor(auth_context, body.resolved_by),
            max_steps=body.max_steps,
            limits=body.limits,
            budget_limits=body.budget_limits,
            retry_policy=body.retry_policy,
            structured_output=body.structured_output,
            thinking=body.thinking,
            loop_policies=await _continuation_loop_policies(session_id),
        )

        return await _accepted_event_stream_response(
            cayu_app.recover_tool_approval(request),
            cayu_app=cayu_app,
            session_id=session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="tool_approval.recover",
                session_id=session_id,
            ),
            conflict_error_types=(RuntimeError, TimeoutError, ValueError),
        )

    @bounded_control_plane_router.post(
        "/tool-rounds/recover",
        response_class=EventSourceResponse,
        responses=BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    )
    async def recover_tool_round(
        body: ToolRoundRecoveryBody,
        http_request: Request,
        auth_context: AuthContext | None = optional_auth_context,
        mutation_id: MutationIdHeader = None,
    ):
        await _require_settle_access(
            auth_context,
            session_id=body.session_id,
            kinds=("recovery",),
            round_id=body.round_id,
            tool_call_id=body.tool_call_id,
        )
        replay = await _replay_events_response(
            http_request,
            expected_session_id=body.session_id,
        )
        if replay is not None:
            return replay
        session_id = await _resolve_public_session_id(body.session_id)
        session = await session_store.load(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {body.session_id}",
            )

        request = ToolRoundRecoveryRequest(
            session_id=body.session_id,
            task_worker_id=body.task_worker_id,
            task_handoff_id=body.task_handoff_id,
            round_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.round_id,
                field_name="tool_round_id",
            ),
            tool_call_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.tool_call_id,
                field_name="tool_call_id",
            ),
            outcome=body.outcome,
            message=body.message,
            structured=body.structured,
            artifacts=body.artifacts,
            reason=body.reason,
            metadata=body.metadata,
            resolved_by=_request_resolution_actor(auth_context, body.resolved_by),
            max_steps=body.max_steps,
            limits=body.limits,
            budget_limits=body.budget_limits,
            retry_policy=body.retry_policy,
            structured_output=body.structured_output,
            thinking=body.thinking,
            loop_policies=await _continuation_loop_policies(session_id),
        )

        return await _accepted_event_stream_response(
            cayu_app.recover_tool_round(request),
            cayu_app=cayu_app,
            session_id=session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="tool_round.recover",
                session_id=session_id,
            ),
            conflict_error_types=(RuntimeError, TimeoutError, ValueError),
        )

    @bounded_control_plane_router.post(
        "/user-input/resolve",
        response_class=EventSourceResponse,
        responses=BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    )
    async def resolve_user_input(
        body: UserInputResolveBody,
        http_request: Request,
        auth_context: AuthContext | None = optional_auth_context,
        mutation_id: MutationIdHeader = None,
    ):
        if body.review_reference is not None and (
            auth_context is None
            or body.review_reference.context.recipient != auth_context.subject
            or body.review_reference.context.tenant != auth_context.tenant
        ):
            raise HTTPException(
                status_code=403, detail="Human-review recipient does not match authentication."
            )
        if body.review_reference is not None and (
            auth_context is None
            or body.review_reference.context.recipient != auth_context.subject
            or body.review_reference.context.tenant != auth_context.tenant
        ):
            raise HTTPException(
                status_code=403, detail="Human-review recipient does not match authentication."
            )
        try:
            await cayu_app.require_human_review_resolution_authority(
                body.session_id, body.review_reference
            )
        except HumanReviewDenied:
            raise HTTPException(
                status_code=403, detail="Human-review decision is not authorized."
            ) from None
        await _require_settle_access(
            auth_context,
            session_id=body.session_id,
            kinds=("question",),
            input_id=body.input_id,
        )
        replay = await _replay_events_response(
            http_request,
            expected_session_id=body.session_id,
        )
        if replay is not None:
            return replay
        session_id = await _resolve_public_session_id(body.session_id)
        session = await session_store.load(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {body.session_id}",
            )

        response = UserInputResponse(
            review_reference=body.review_reference,
            session_id=body.session_id,
            task_worker_id=body.task_worker_id,
            task_handoff_id=body.task_handoff_id,
            input_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.input_id,
                field_name="input_id",
            ),
            answer=body.answer,
            structured=body.structured,
            artifacts=body.artifacts,
            metadata=body.metadata,
            resolved_by=_request_resolution_actor(auth_context, body.resolved_by),
            max_steps=body.max_steps,
            limits=body.limits,
            budget_limits=body.budget_limits,
            retry_policy=body.retry_policy,
            structured_output=body.structured_output,
            thinking=body.thinking,
            loop_policies=await _continuation_loop_policies(session_id),
        )

        return await _accepted_event_stream_response(
            cayu_app.resolve_user_input(response),
            cayu_app=cayu_app,
            session_id=session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="user_input.resolve",
                session_id=session_id,
            ),
            conflict_error_types=(RuntimeError, TimeoutError, ValueError),
        )

    @bounded_control_plane_router.post(
        "/user-input/recover",
        response_class=EventSourceResponse,
        responses=BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    )
    async def recover_user_input(
        body: UserInputRecoveryBody,
        http_request: Request,
        auth_context: AuthContext | None = optional_auth_context,
        mutation_id: MutationIdHeader = None,
    ):
        if body.review_reference is not None and (
            auth_context is None
            or body.review_reference.context.recipient != auth_context.subject
            or body.review_reference.context.tenant != auth_context.tenant
        ):
            raise HTTPException(
                status_code=403, detail="Human-review recipient does not match authentication."
            )
        try:
            await cayu_app.require_human_review_resolution_authority(
                body.session_id, body.review_reference
            )
        except HumanReviewDenied:
            raise HTTPException(
                status_code=403, detail="Human-review decision is not authorized."
            ) from None
        await _require_settle_access(
            auth_context,
            session_id=body.session_id,
            kinds=("recovery",),
            input_id=body.input_id,
            tool_call_id=body.tool_call_id,
        )
        replay = await _replay_events_response(
            http_request,
            expected_session_id=body.session_id,
        )
        if replay is not None:
            return replay
        session_id = await _resolve_public_session_id(body.session_id)
        session = await session_store.load(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {body.session_id}",
            )

        request = UserInputRecoveryRequest(
            answer_review_reference=body.answer_review_reference,
            review_reference=body.review_reference,
            session_id=body.session_id,
            task_worker_id=body.task_worker_id,
            task_handoff_id=body.task_handoff_id,
            input_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.input_id,
                field_name="input_id",
            ),
            answer=body.answer,
            tool_call_id=await _resolve_public_linkage(
                session_id=session_id,
                value=body.tool_call_id,
                field_name="tool_call_id",
            ),
            outcome=body.outcome,
            message=body.message,
            structured=body.structured,
            artifacts=body.artifacts,
            reason=body.reason,
            metadata=body.metadata,
            resolved_by=_request_resolution_actor(auth_context, body.resolved_by),
            max_steps=body.max_steps,
            limits=body.limits,
            budget_limits=body.budget_limits,
            retry_policy=body.retry_policy,
            structured_output=body.structured_output,
            thinking=body.thinking,
            loop_policies=await _continuation_loop_policies(session_id),
        )

        return await _accepted_event_stream_response(
            cayu_app.recover_user_input(request),
            cayu_app=cayu_app,
            session_id=session_id,
            acceptance_callbacks=_mutation_acceptance_callbacks(
                mutation_id=mutation_id,
                mutation_kind="user_input.recover",
                session_id=session_id,
            ),
            conflict_error_types=(RuntimeError, TimeoutError, ValueError),
        )

    from cayu.server._tool_usage import register_tool_usage
    from cayu.server.tool_inventory import public_tool_names
    from cayu.sessions.tool_usage import ToolUsageReader

    register_tool_usage(
        router,
        protected=heavy_read(),
        reader=lambda: ToolUsageReader(
            session_store,
            names=public_tool_names(cayu_app),
            project_event=lambda record: _serialize_event_record(cayu_app, record),
        ),
    )

    def inventory_tools():
        from cayu.server.tool_inventory import tool_declarations

        return tool_declarations(
            cayu_app,
            project_root=(
                None if _project_context is None else _project_context.app_manifest_project_root
            ),
        )

    @router.get("/agents", response_model=AgentsResponse, dependencies=protected)
    async def list_agents():
        tools = inventory_tools()
        agents = [
            _serialize_agent(cayu_app, cayu_app.get_agent(name), tools[name])
            for name in cayu_app.list_agents()
        ]
        return {"agents": agents, "total_count": len(agents)}

    @router.get("/agents/{agent_name}", response_model=AgentsResponse, dependencies=protected)
    async def get_agent(agent_name: NonBlankString):
        try:
            agent = cayu_app.get_agent(agent_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Agent not found") from exc
        serialized = _serialize_agent(cayu_app, agent, inventory_tools()[agent_name])
        return {"agents": [serialized], "total_count": 1}

    @router.get(
        "/environments",
        response_model=EnvironmentsResponse,
        dependencies=protected,
    )
    async def list_environments(response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        records = cayu_app.list_environment_registrations()
        activity = await environment_activity_details(
            session_store, tuple(record.spec.name for record in records)
        )
        environments = [
            {**_serialize_environment(cayu_app, record), **activity[record.spec.name]}
            for record in records
        ]
        return {"environments": environments, "total_count": len(environments)}

    @router.get(
        "/environments/{environment_name:path}",
        response_model=EnvironmentsResponse,
        dependencies=protected,
    )
    async def get_environment(environment_name: NonBlankString, response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        record = next(
            (
                item
                for item in cayu_app.list_environment_registrations()
                if item.spec.name == environment_name
            ),
            None,
        )
        if record is None:
            raise HTTPException(status_code=404, detail="Environment not found")
        activity = await environment_activity_details(session_store, (record.spec.name,))
        return {
            "environments": [
                {**_serialize_environment(cayu_app, record), **activity[record.spec.name]}
            ],
            "total_count": 1,
        }

    register_shared_allocation_routes(
        router,
        mutation_router=bounded_control_plane_router,
        cayu_app=cayu_app,
        protected=protected,
        optional_auth_context=optional_auth_context,
    )
    register_fork_workspace_routes(
        router, mutation_router=bounded_control_plane_router, cayu_app=cayu_app, protected=protected
    )

    artifact_index.register_reindex_route(
        router,
        stores=lambda: _artifact_stores_by_id(cayu_app),
        dependencies=heavy_read(),
        responses=ARTIFACT_ENDPOINT_ERROR_RESPONSES,
    )

    @router.get(
        "/artifacts",
        response_model=ArtifactsResponse,
        responses=ARTIFACT_ENDPOINT_ERROR_RESPONSES,
        dependencies=protected,
    )
    async def list_artifacts(
        q: Annotated[str | None, Query(max_length=256)] = None,
        order_by: ArtifactOrder = "created_at_desc",
        limit: Annotated[int, Query(ge=1, le=_ARTIFACT_PAGE_LIMIT_MAX)] = 100,
        offset: Annotated[int, Query(ge=0, le=_ARTIFACT_PAGE_OFFSET_MAX)] = 0,
        cursor: Annotated[str | None, Query(max_length=2048)] = None,
        artifact_store_id: Annotated[str | None, Query()] = None,
        scope: ArtifactScope | None = None,
        session_id: Annotated[str | None, Query()] = None,
        agent_name: Annotated[str | None, Query()] = None,
        environment_name: Annotated[str | None, Query()] = None,
    ):
        requested_store_id = _clean_optional_query_value(
            artifact_store_id,
            "artifact_store_id",
        )
        requested_session_id = _clean_optional_query_value(session_id, "session_id")
        requested_agent_name = _clean_optional_query_value(agent_name, "agent_name")
        requested_environment_name = _clean_optional_query_value(
            environment_name,
            "environment_name",
        )
        stores = _artifact_stores_by_id(cayu_app)
        if requested_store_id is not None:
            store = stores.get(requested_store_id)
            if store is None:
                raise HTTPException(status_code=404, detail="Artifact store not found")
            selected_stores = {requested_store_id: store}
        else:
            selected_stores = stores

        filters = ArtifactScanFilter(
            scope, requested_session_id, requested_agent_name, requested_environment_name
        )

        def serialize(artifact: Any, store_id: str) -> dict[str, Any]:
            return _serialize_artifact(cayu_app, artifact, artifact_store_id=store_id)

        def redact(value: Any) -> Any:
            return _redact_control_plane_json(cayu_app, value, "artifact search")

        if selected_stores and await artifact_index.filled(selected_stores) == set(selected_stores):
            if cursor is not None and offset:
                raise HTTPException(422, "Artifact pages take a cursor or an offset, not both.")
            return await query_indexed_artifacts(
                session_store,
                tuple(selected_stores),
                serialize=serialize,
                redact=redact,
                redacts_secrets=getattr(cayu_app, "redacts_secrets", True) is not False,
                filters=filters,
                q=q,
                order_by=order_by,
                offset=offset,
                cursor=cursor,
                limit=limit,
                offset_max=_ARTIFACT_PAGE_OFFSET_MAX,
            )
        if cursor is not None:
            raise HTTPException(
                409, "Artifact cursors are available once the artifact index is filled."
            )
        if q is not None or order_by != "created_at_desc":
            return await query_artifacts(
                selected_stores,
                session_store,
                serialize=serialize,
                redact=redact,
                filters=filters,
                q=q,
                order_by=order_by,
                offset=offset,
                limit=limit,
            )

        return await list_store_artifacts(
            selected_stores,
            session_store,
            serialize=serialize,
            redact_title=lambda value: _redact_control_plane_json(cayu_app, value, "session title"),
            filters=filters,
            offset=offset,
            limit=limit,
            offset_max=_ARTIFACT_PAGE_OFFSET_MAX,
        )

    async def _read_artifact_from_request(
        artifact_id: str,
        artifact_store_id: str | None,
        *,
        max_bytes: int | None = None,
    ):
        try:
            artifact_id = require_clean_nonblank(artifact_id, "artifact_id")
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Artifact not found") from exc
        stores = _artifact_stores_by_id(cayu_app)
        requested_store_id = _clean_optional_query_value(
            artifact_store_id,
            "artifact_store_id",
        )
        if requested_store_id is not None:
            store = stores.get(requested_store_id)
            if store is None:
                raise HTTPException(status_code=404, detail="Artifact store not found")
            try:
                read = await store.read_bytes(artifact_id, max_bytes=max_bytes)
                return requested_store_id, copy_artifact_read_result(
                    read,
                    expected_artifact_id=artifact_id,
                    max_content_bytes=max_bytes,
                )
            except InvalidArtifactIdError as exc:
                raise HTTPException(status_code=404, detail="Artifact not found") from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail="Artifact not found") from exc
            except (ArtifactStoreUnavailableError, OSError) as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Artifact store is unavailable.",
                ) from exc
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=500,
                    detail="Artifact store returned invalid artifact data.",
                ) from exc

        matches = []
        for store_id, store in stores.items():
            try:
                read = await store.read_bytes(artifact_id, max_bytes=max_bytes)
                matches.append(
                    (
                        store_id,
                        copy_artifact_read_result(
                            read,
                            expected_artifact_id=artifact_id,
                            max_content_bytes=max_bytes,
                        ),
                    )
                )
            except (FileNotFoundError, InvalidArtifactIdError):
                continue
            except (ArtifactStoreUnavailableError, OSError) as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Artifact store is unavailable.",
                ) from exc
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=500,
                    detail="Artifact store returned invalid artifact data.",
                ) from exc
        if not matches:
            raise HTTPException(status_code=404, detail="Artifact not found")
        if len(matches) > 1:
            raise HTTPException(
                status_code=409,
                detail="Artifact id exists in multiple stores; pass artifact_store_id.",
            )
        return matches[0]

    @router.get(
        "/artifacts/{artifact_id}",
        response_model=ArtifactReadResponse,
        responses=ARTIFACT_ENDPOINT_ERROR_RESPONSES,
        dependencies=protected,
    )
    async def get_artifact(
        artifact_id: ArtifactIdPath,
        artifact_store_id: Annotated[str | None, Query()] = None,
        max_bytes: Annotated[int, Query(ge=1, le=262_144)] = 64_000,
    ):
        store_id, read = await _read_artifact_from_request(
            artifact_id,
            artifact_store_id,
            max_bytes=max_bytes,
        )
        preview_base64, text_preview = _artifact_read_preview(cayu_app, read)
        return {
            "artifact": _serialize_artifact(cayu_app, read.metadata, artifact_store_id=store_id),
            "preview_base64": preview_base64,
            "text_preview": text_preview,
            "total_bytes": read.total_bytes,
            "truncated": read.truncated,
        }

    @router.get(
        "/artifacts/{artifact_id}/content",
        response_class=Response,
        responses=ARTIFACT_CONTENT_ENDPOINT_RESPONSES,
        dependencies=protected,
    )
    async def get_artifact_content(
        artifact_id: ArtifactIdPath,
        artifact_store_id: Annotated[str, Query(min_length=1)],
        disposition: Annotated[Literal["attachment", "inline"], Query()] = "attachment",
        max_bytes: Annotated[int, Query(ge=1, le=_ARTIFACT_CONTENT_BYTES_MAX)] = (
            _ARTIFACT_CONTENT_BYTES_MAX
        ),
    ):
        store_id, read = await _read_artifact_from_request(
            artifact_id,
            artifact_store_id,
            max_bytes=max_bytes,
        )
        if read.truncated or read.total_bytes > max_bytes or len(read.content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    "Artifact exceeds the requested max_bytes for direct content "
                    "response. Use the bounded artifact preview, increase max_bytes "
                    "up to the server maximum, or use a store-native streaming/range "
                    "reader for artifacts above that maximum."
                ),
            )
        response_disposition = _artifact_content_disposition_kind(
            read.metadata.content_type,
            disposition,
        )
        return Response(
            content=read.content,
            media_type=read.metadata.content_type,
            headers={
                "Content-Disposition": _artifact_content_disposition(
                    read.metadata.filename,
                    response_disposition,
                ),
                "X-Content-Type-Options": "nosniff",
                "X-Cayu-Artifact-Id": _artifact_header_value(read.metadata.id, artifact_id),
                "X-Cayu-Artifact-Store-Id": _artifact_header_value(store_id, "artifact-store"),
                "Cache-Control": "private, no-store",
            },
        )

    @router.get(
        "/recovery/startup",
        response_model=StartupRecoveryResult,
        dependencies=protected,
        description="Latest process-local interruption sweep; authenticated server operator view.",
    )
    async def startup_recovery_status():
        return await cayu_app.get_startup_recovery_status()

    @router.get(
        "/event-side-effects/health",
        response_model=EventSideEffectHealthResponse,
        dependencies=protected,
        responses={503: {"description": "Delivery store unavailable"}},
    )
    async def event_side_effect_health(request: Request):
        try:
            durable = await cayu_app.get_persisted_event_side_effect_health()
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "event_side_effect_store_unavailable",
                    "message": "Event side-effect health is unavailable.",
                },
            ) from exc
        return EventSideEffectHealthResponse(
            durable=durable,
            recovery_loop=getattr(request.app.state, "cayu_event_side_effect_recovery", None),
        )

    @router.get(
        "/event-side-effects/deliveries",
        response_model=PersistedEventSideEffectPage,
        dependencies=protected,
        responses={
            400: {"description": "Invalid cursor"},
            503: {"description": "Delivery store unavailable"},
        },
    )
    async def event_side_effect_deliveries(
        status: EventSideEffectStatus | None = None,
        claimable_only: bool = False,
        outstanding_only: bool = True,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
        cursor: Annotated[str | None, Query(max_length=16384)] = None,
    ):
        try:
            query = PersistedEventSideEffectQuery(
                statuses=None if status is None else {status},
                claimable_only=claimable_only,
                outstanding_only=outstanding_only,
                limit=limit,
                cursor=cursor,
            )
            event_side_effect_cursor_key(query)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "invalid_event_side_effect_query",
                    "message": "Invalid inspection cursor or filters.",
                },
            ) from exc
        try:
            return await cayu_app.query_persisted_event_side_effect_deliveries(query)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "event_side_effect_store_unavailable",
                    "message": "Event side-effect inspection is unavailable.",
                },
            ) from exc

    @router.get(
        "/pending-actions",
        response_model=PendingActionsResponse,
        responses=PENDING_ACTION_ENDPOINT_RESPONSES,
        description=(
            "List the durable actions blocking sessions. With an inbox access rule, a "
            "caller sees only the actions the rule lets it see and settle: delegated parent "
            "rows and issues are left out, the cursor continues after the caller's own "
            "actions, `total_count` is null and `has_more` without a cursor means the scan "
            "stopped among actions the caller may not see."
        ),
    )
    async def list_pending_actions(
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        session_id: Annotated[str | None, Query()] = None,
        q: Annotated[str | None, Query()] = None,
        kind: ApiPendingActionKind | None = None,
        agent_name: Annotated[str | None, Query()] = None,
        environment_name: Annotated[str | None, Query()] = None,
        cursor: Annotated[str | None, Query()] = None,
        include: Annotated[list[Literal["execution_profile"]] | None, Query()] = None,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        requested_session_id = _clean_optional_query_value(session_id, "session_id")
        if requested_session_id is not None:
            requested_session_id = await _resolve_public_session_id(requested_session_id)
        search = _clean_optional_query_value(q, "q")
        requested_agent_name = _clean_optional_query_value(agent_name, "agent_name")
        requested_environment_name = _clean_optional_query_value(
            environment_name, "environment_name"
        )
        requested_cursor = _clean_optional_query_value(cursor, "cursor")
        # A limited caller's position among actions it may not see is sealed to
        # the caller and these filters.
        sealed_binding = {
            "subject": None if auth_context is None else auth_context.subject,
            "tenant": None if auth_context is None else auth_context.tenant,
            "query": [
                requested_session_id,
                None if kind is None else kind.value,
                requested_agent_name,
                requested_environment_name,
                search,
            ],
        }
        if (
            requested_cursor is not None
            and requested_cursor.startswith(_SEALED_CURSOR_PREFIX)
            and inbox_gate.applies(auth_context)
        ):
            requested_cursor = inbox_cursor.open(
                "pending-actions",
                requested_cursor.removeprefix(_SEALED_CURSOR_PREFIX),
                sealed_binding,
            )
        elif requested_cursor is not None:
            try:
                decode_session_cursor(requested_cursor)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        query = PendingActionQuery(
            session_id=requested_session_id,
            kind=None if kind is None else PendingActionKind(kind.value),
            agent_name=requested_agent_name,
            environment_name=requested_environment_name,
            q=search,
            cursor=requested_cursor,
            limit=limit,
        )
        sealed_next_cursor: str | None = None
        try:
            if inbox_gate.applies(auth_context):
                permitted = await inbox_gate.scan_pending(auth_context, query)
                if permitted.hidden_after is not None:
                    sealed_next_cursor = _SEALED_CURSOR_PREFIX + inbox_cursor.seal(
                        "pending-actions", permitted.hidden_after, sealed_binding
                    )
                result = PendingActionListResult(
                    actions=permitted.actions,
                    next_cursor=permitted.next_cursor,
                    has_more=permitted.next_cursor is not None or sealed_next_cursor is not None,
                    total_count=None,
                    inspected_candidate_count=len(permitted.actions),
                )
            else:
                result = await cayu_app._runtime_session_store.query_pending_actions(query)
        except CheckpointCompatibilityError as exc:
            raise HTTPException(
                status_code=409,
                detail=exc.safe_evidence(),
            ) from exc
        except PendingActionResultTooLarge as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        # A sleeping session waits on its timer, not on a person: it is not listed,
        # and the total leaves out every wake the store counted, not only this page's.
        if query.kind is None:
            total_count = result.total_count
            # Only an application with a wake tool can have wakes to leave out.
            if total_count is not None and cayu_app._uses_session_wakes:
                counted = await cayu_app._runtime_session_store.query_pending_actions(
                    query.model_copy(
                        # The store's total was exact, so the wakes fit one page of it.
                        update={"kind": PendingActionKind.WAKE, "cursor": None}
                    )
                )
                total_count = (
                    None if counted.total_count is None else total_count - counted.total_count
                )
            result = result.model_copy(
                update={
                    "actions": [
                        action
                        for action in result.actions
                        if action.kind is not PendingActionKind.WAKE
                    ],
                    "total_count": total_count,
                }
            )
        # A parent whose subagent sleeps, at any depth, waits on that timer, not on a person.
        if cayu_app._uses_session_wakes and query.kind in {
            None,
            PendingActionKind.DELEGATED_ACTION,
        }:
            store = cayu_app._runtime_session_store
            asleep = [
                action
                for action in result.actions
                if action.delegated_action is not None
                and await _delegation_ends_in_wake(store, action)
            ]
            total_count = result.total_count
            if (
                total_count is not None
                and (
                    await store.query_pending_actions(
                        query.model_copy(
                            update={
                                "kind": PendingActionKind.DELEGATED_ACTION,
                                "cursor": None,
                                "limit": 1,
                            }
                        )
                    )
                ).actions
            ):
                # Any of the store's delegated actions may end in a wake, on any page.
                total_count = None
            result = result.model_copy(
                update={
                    "actions": [action for action in result.actions if action not in asleep],
                    "total_count": total_count,
                }
            )
        execution_profiles = None
        if include is not None and "execution_profile" in include:
            execution_profiles = [
                await _exposed_session_execution_profiles(
                    cayu_app,
                    action.session.id,
                    partial(cayu_app.inspect_session_execution_profiles, action.session.id),
                )
                for action in result.actions
            ]
        return {
            "execution_profiles": execution_profiles,
            "actions": [_serialize_pending_action(cayu_app, action) for action in result.actions],
            "issues": [
                _redact_control_plane_values(
                    cayu_app,
                    issue.model_dump(mode="json"),
                    "pending_action_issue",
                    preserve_string_fields={"code", "status", "updated_at"},
                )
                for issue in result.issues
            ],
            "next_cursor": sealed_next_cursor
            or _serialize_session_cursor(cayu_app, result.next_cursor),
            "has_more": result.has_more,
            "total_count": result.total_count,
            "inspected_candidate_count": result.inspected_candidate_count,
        }

    @router.get(
        "/human-attention/{attention_id}",
        response_model=HumanAttentionObservation,
        responses=HUMAN_ATTENTION_ENDPOINT_RESPONSES,
        description=(
            "Read one human-attention request's exact state through "
            "`CayuApp.get_human_attention_state`. Query parameters are the exact "
            "reference a `cayu.human-attention-handoff/v1` observation carries; "
            "`session_id` may also be its public alias. The response carries state "
            "and reason only, never question text, choices or tool arguments. When "
            "the authenticated identity has a verified tenant, only sessions whose "
            "invocation origin has that tenant are visible."
        ),
    )
    async def get_human_attention_state(
        attention_id: HumanAttentionIdPath,
        response: Response,
        session_id: Annotated[str, Query(min_length=1, max_length=2048)],
        session_instance_id: Annotated[str, Query(min_length=1, max_length=512)],
        kind: AttentionKind,
        action_id: Annotated[str, Query(min_length=1, max_length=4096)],
        source_sequence: Annotated[int, Query(ge=1)],
        round_id: Annotated[str | None, Query(max_length=512)] = None,
        tool_call_id: Annotated[str | None, Query(max_length=512)] = None,
        auth_context: AuthContext | None = optional_auth_context,
    ) -> HumanAttentionObservation:
        response.headers["Cache-Control"] = "private, no-store"

        def unavailable(reason: AttentionReason) -> HumanAttentionObservation:
            return HumanAttentionObservation(
                attention_id=attention_id,
                state="unavailable",
                observed_at=datetime.now(UTC),
                reason=reason,
            )

        # Unknown, unresolvable, mismatched and other-tenant references share
        # one answer so the route cannot become an existence oracle.
        try:
            private_session_id = await cayu_app._resolve_public_session_id(session_id)
        except ValueError:
            return unavailable("session_unavailable")
        except Exception:
            return unavailable("store_unavailable")
        try:
            reference = HumanAttentionReference(
                attention_id=attention_id,
                session_id=private_session_id,
                session_instance_id=session_instance_id,
                kind=kind,
                action_id=action_id,
                round_id=round_id,
                tool_call_id=tool_call_id,
                source_sequence=source_sequence,
            )
        except ValidationError:
            return unavailable("session_unavailable")
        tenant = None if auth_context is None else auth_context.tenant
        if tenant is not None:
            try:
                session = await session_store.load(private_session_id)
            except Exception:
                return unavailable("store_unavailable")
            if session is None or session.invocation.origin.tenant != tenant:
                return unavailable("session_unavailable")
        if not await inbox_gate.permits_attention(
            auth_context,
            private_session_id,
            _ATTENTION_INBOX_KINDS[kind],
            reference.attention_id,
            {},
        ):
            return unavailable("session_unavailable")
        return await cayu_app.get_human_attention_state(reference)

    overview_service = SessionOverviewService(
        store=session_store,
        pricing=generated_evals_pricing,
        project_session=cayu_app.project_session_id_for_exposure,
        redact=cayu_app.redact_json,
        artifact_stores=lambda: _artifact_stores_by_id(cayu_app),
        artifact_index=artifact_index,
    )
    from cayu.server._session_displays import register_session_displays

    register_session_displays(
        router,
        app=cayu_app,
        protected=protected,
        resolve=cayu_app._resolve_public_session_id,
        title=overview_service.project_title,
    )
    register_session_overview_counts(
        router,
        service=overview_service,
        protected=heavy_read(),
        resolve_lineage_filters=_resolve_session_query_authority_filters,
    )

    @router.get(
        "/sessions",
        response_model=ListSessionsResponse,
        dependencies=heavy_read(_session_list_reads_aggregates),
    )
    async def list_sessions(
        response: Response,
        ids: Annotated[list[str] | None, Query(max_length=200)] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
        cursor: Annotated[str | None, Query()] = None,
        q: Annotated[str | None, Query()] = None,
        status: SessionStatus | None = None,
        debug_state: SessionDebugState | None = None,
        agent_name: str | None = None,
        provider_name: str | None = None,
        model: str | None = None,
        environment_name: str | None = None,
        parent_session_id: str | None = None,
        causal_budget_id: str | None = None,
        task_id: Annotated[
            str | None,
            Query(
                description=(
                    "Only sessions run under this task: attached to it, created while its "
                    "handler ran, or children of such a session."
                )
            ),
        ] = None,
        order_by: SessionOrder = SessionOrder.UPDATED_AT_DESC,
        label: Annotated[list[str] | None, Query()] = None,
        label_selector: Annotated[list[str] | None, Query()] = None,
        created_since: Annotated[
            datetime | None,
            Query(description="Only sessions created at or after this timezone-aware instant."),
        ] = None,
        created_before: Annotated[
            datetime | None,
            Query(description="Only sessions created before this timezone-aware instant."),
        ] = None,
        overview_state: Annotated[list[SessionOverviewStatus] | None, Query(max_length=32)] = None,
        include_eval: bool = True,
        include_forks: bool = True,
        include_tool_proposals: Annotated[
            bool,
            Query(
                description=(
                    "False leaves out tool-call proposal sessions, which each proposed "
                    "tool call runs as."
                )
            ),
        ] = True,
        include: Annotated[
            list[Literal["usage", "execution_profile", "overview", "first_message", "total"]]
            | None,
            Query(),
        ] = None,
    ):
        selection = SessionOverviewSelection(
            frozenset(overview_state or ()),
            include_eval,
            include_forks,
            text=_clean_optional_query_value(q, "q"),
        )
        if selection.overview_active and (
            include is None or "overview" not in include or offset or ids is not None
        ):
            raise HTTPException(
                422,
                detail="Overview filters require include=overview and cursor paging without IDs or offset.",
            )
        if include is not None and "first_message" in include and "overview" not in include:
            raise HTTPException(422, detail="include=first_message requires include=overview.")
        query_binding = ""
        # Overviews the filtered page already read; an ID batch reads them below.
        listed = None
        labels = _parse_session_label_filters(label)
        label_selectors = _parse_session_label_selectors(label_selector)
        (
            private_parent_session_id,
            private_causal_budget_id,
        ) = await _resolve_session_query_authority_filters(
            parent_session_id=parent_session_id,
            causal_budget_id=causal_budget_id,
        )
        if ids is not None and (
            offset
            or cursor is not None
            or q is not None
            or status is not None
            or debug_state is not None
            or agent_name is not None
            or provider_name is not None
            or model is not None
            or environment_name is not None
            or parent_session_id is not None
            or causal_budget_id is not None
            or task_id is not None
            or label
            or label_selector
            or created_since is not None
            or created_before is not None
            or limit != 50
            or order_by != SessionOrder.UPDATED_AT_DESC
        ):
            raise HTTPException(
                422, detail="Session IDs cannot be combined with listing filters or pagination."
            )
        try:
            if ids is not None:
                try:
                    private_ids = await resolve_public_session_ids(session_store, ids)
                except ValueError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
                unique_ids = list(dict.fromkeys(private_ids))
                loaded = await session_store.load_sessions(unique_ids)
                selected = [loaded[i] for i in unique_ids if i in loaded]
                result = SessionListResult(sessions=selected, total_count=len(selected))
            else:
                requested_query = SessionQuery(
                    q=_clean_optional_query_value(q, "q"),
                    status=status,
                    debug_state=debug_state,
                    agent_name=_clean_optional_query_value(agent_name, "agent_name"),
                    provider_name=_clean_optional_query_value(provider_name, "provider_name"),
                    model=_clean_optional_query_value(model, "model"),
                    environment_name=_clean_optional_query_value(
                        environment_name,
                        "environment_name",
                    ),
                    parent_session_id=private_parent_session_id,
                    causal_budget_id=private_causal_budget_id,
                    task_id=_clean_optional_query_value(task_id, "task_id"),
                    labels=labels,
                    label_selectors=label_selectors,
                    created_since=created_since,
                    created_before=created_before,
                    limit=limit,
                    offset=offset,
                    cursor=None,
                    include_total_count=include is not None and "total" in include,
                    include_tool_proposals=include_tool_proposals,
                    order_by=order_by,
                )
                result, query_binding, listed = await selection.read_page(
                    session_store,
                    requested_query,
                    cursor=cursor,
                    include=include,
                    project_session=partial(_serialize_session_base, cayu_app),
                    project_title=overview_service.project_title,
                    overviews=partial(overview_service.read, selection=selection)
                    if include is not None and "overview" in include
                    else None,
                )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (SessionOverviewUnavailable, NotImplementedError, OSError) as exc:
            raise overview_http_error(exc) from exc
        overviews = None
        if include is not None and "overview" in include:
            try:
                sessions, overviews = (
                    (result.sessions, listed)
                    if listed is not None
                    else await overview_service.read(result.sessions, selection=selection)
                )
                if "first_message" in include:
                    overviews = await overview_service.with_first_messages(sessions, overviews)
                result = result.model_copy(update={"sessions": sessions})
            except (
                SessionOverviewUnavailable,
                NotImplementedError,
                OSError,
                ArtifactStoreUnavailableError,
            ) as exc:
                raise overview_http_error(exc) from exc
            response.headers["Cache-Control"] = "private, no-store"
        usage = None
        if include is not None and "usage" in include:
            # Each read is incremental in the session store, so a polled page
            # costs the events appended since the last poll, not full histories.
            usage = [
                accounting.expose_session_usage_snapshot(
                    session.id,
                    await session_store.read_usage_accounting(EventQuery(session_id=session.id)),
                    project_session=cayu_app.project_session_id_for_exposure,
                ).summary
                for session in result.sessions
            ]
        execution_profiles = None
        if include is not None and "execution_profile" in include:
            # Opt-in: one checkpoint read per listed session. Profiles are the
            # redacted identities already used as decision evidence.
            async def listed_session_profiles(session: Session) -> SessionExecutionProfiles:
                checkpoint = await session_store.load_checkpoint(session.id)
                stage = await session_store.load_active_model_completion_stage(session.id)
                return session_execution_profiles(
                    session, checkpoint, model_completion_pending=stage is not None
                )

            execution_profiles = [
                await _exposed_session_execution_profiles(
                    cayu_app, session.id, partial(listed_session_profiles, session)
                )
                for session in result.sessions
            ]
        if overviews is not None:
            # Optional sibling reads can await after overview enrichment. Keep
            # every parallel representation aligned to the same incarnation.
            current = await session_store.load_session_instance_ids([s.id for s in result.sessions])
            retained = [
                index
                for index, session in enumerate(result.sessions)
                if current.get(session.id) == session.instance_id
            ]
            result = result.model_copy(
                update={"sessions": [result.sessions[index] for index in retained]}
            )
            overviews = [overviews[index] for index in retained]
            if usage is not None:
                usage = [usage[index] for index in retained]
            if execution_profiles is not None:
                execution_profiles = [execution_profiles[index] for index in retained]
        next_cursor = _serialize_session_cursor(cayu_app, result.next_cursor)
        try:
            next_cursor = selection.wrap(next_cursor, query_binding)
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from None
        return {
            "sessions": [_serialize_session_base(cayu_app, session) for session in result.sessions],
            "overviews": overviews,
            "next_cursor": next_cursor,
            "total_count": result.total_count,
            "usage": usage,
            "execution_profiles": execution_profiles,
        }

    async def get_session_topology(
        session_id: NonBlankString,
        body: SessionTopologyRequest,
        response: Response,
    ):
        expanded_parent_ids = (
            body.expanded_parent_ids if body.expanded_parent_ids else (str(session_id),)
        )
        for parent_id, cursor in body.child_cursors.items():
            try:
                decode_session_topology_cursor(
                    cursor,
                    parent_session_id=parent_id,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="Invalid session topology cursor.",
                ) from exc
        try:
            topology_query = SessionTopologyQuery(
                focus_session_id=str(session_id),
                expanded_parent_ids=expanded_parent_ids,
                child_cursors=body.child_cursors,
                ancestor_depth_limit=body.ancestor_depth_limit,
                child_limit=body.child_limit,
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=exc.errors(include_input=False),
            ) from exc
        observed_at = datetime.now(UTC)
        try:
            result = await session_store.query_session_topology(topology_query)
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail="The focus session or an expanded parent was not found.",
            ) from exc
        except SessionTopologyDepthExceeded as exc:
            raise HTTPException(
                status_code=413,
                detail=("The focus session's ancestry exceeds the requested ancestor_depth_limit."),
            ) from exc
        except SessionTopologyCycle as exc:
            raise HTTPException(
                status_code=409,
                detail="The focus session's durable ancestry contains a cycle.",
            ) from exc
        except NotImplementedError as exc:
            raise HTTPException(
                status_code=501,
                detail="The configured session store does not support topology queries.",
            ) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=409,
                detail="The session store returned an inconsistent topology projection.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=409,
                detail="The focus session's durable ancestry is inconsistent.",
            ) from exc

        _require_safe_session_topology_authority(cayu_app, result)
        loaded_session_ids = {
            result.focus.id,
            *(node.id for node in result.ancestors),
            *(node.id for node in result.expanded_parents),
            *(child.id for branch in result.branches for child in branch.children),
        }
        linked_task_session_ids = (
            body.linked_task_session_ids if body.linked_task_session_ids else (result.focus.id,)
        )
        if set(linked_task_session_ids).difference(loaded_session_ids):
            raise HTTPException(
                status_code=422,
                detail=(
                    "linked_task_session_ids may contain only sessions loaded by "
                    "this topology request."
                ),
            )
        if set(body.task_session_cursors).difference(linked_task_session_ids):
            raise HTTPException(
                status_code=422,
                detail=("task_session_cursors keys must identify selected task-linked sessions."),
            )
        if set(body.task_child_cursors).difference(body.expanded_task_parent_ids):
            raise HTTPException(
                status_code=422,
                detail=("task_child_cursors keys must identify expanded task parents."),
            )
        for session_id_with_cursor, cursor in body.task_session_cursors.items():
            try:
                decode_task_topology_cursor(
                    cursor,
                    scope_kind="session",
                    scope_id=session_id_with_cursor,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="Invalid task topology cursor.",
                ) from exc
        for parent_task_id, cursor in body.task_child_cursors.items():
            try:
                decode_task_topology_cursor(
                    cursor,
                    scope_kind="parent_task",
                    scope_id=parent_task_id,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="Invalid task topology cursor.",
                ) from exc
        try:
            task_query = TaskTopologyQuery(
                linked_session_ids=linked_task_session_ids,
                session_cursors=body.task_session_cursors,
                expanded_parent_ids=body.expanded_task_parent_ids,
                child_cursors=body.task_child_cursors,
                session_task_limit=body.task_session_limit,
                child_limit=body.task_child_limit,
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=exc.errors(include_input=False),
            ) from exc

        task_result: TaskTopologyStoreResult | None = None
        if task_store is None:
            task_projection_status: Literal["available", "not_configured", "unsupported"] = (
                "not_configured"
            )
        elif not task_store.supports_task_topology:
            task_projection_status = "unsupported"
        else:
            try:
                task_result = await task_store.query_task_topology(task_query)
                task_result.validate_for_query(task_query)
            except KeyError as exc:
                raise HTTPException(
                    status_code=404,
                    detail="A requested expanded task parent was not found.",
                ) from exc
            except TaskTopologyCycle as exc:
                raise HTTPException(
                    status_code=409,
                    detail="The loaded durable task topology contains a cycle.",
                ) from exc
            except TaskTopologyTraversalLimitExceeded as exc:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        "Task topology ancestry exceeds the server's bounded validation limits."
                    ),
                ) from exc
            except (TaskTopologyInconsistent, ValidationError, ValueError) as exc:
                raise HTTPException(
                    status_code=409,
                    detail="The task store returned an inconsistent topology projection.",
                ) from exc
            except NotImplementedError:
                task_projection_status = "unsupported"
            else:
                task_projection_status = "available"
                _require_safe_task_topology_authority(cayu_app, task_result)

        serialized_branches = []
        for branch in result.branches:
            next_cursor = _serialize_session_topology_cursor(
                cayu_app,
                branch.next_cursor,
                parent_session_id=branch.parent_session_id,
            )
            serialized_branches.append(
                {
                    "parent_session_id": _redact_control_plane_values(
                        cayu_app,
                        {"parent_session_id": branch.parent_session_id},
                        "session_topology.branch",
                    )["parent_session_id"],
                    "children": [
                        _serialize_session_topology_node(cayu_app, child)
                        for child in branch.children
                    ],
                    "next_cursor": next_cursor,
                    "has_more": branch.has_more,
                }
            )

        unique_node_ids = {
            result.focus.id,
            *(node.id for node in result.ancestors),
            *(node.id for node in result.expanded_parents),
            *(child.id for branch in result.branches for child in branch.children),
        }
        response_value = SessionTopologyResponse.model_validate(
            {
                "observed_at": observed_at,
                "cross_store_atomic": False,
                "focus": _serialize_session_topology_node(cayu_app, result.focus),
                "ancestors": [
                    _serialize_session_topology_node(cayu_app, node) for node in result.ancestors
                ],
                "expanded_parents": [
                    _serialize_session_topology_node(cayu_app, node)
                    for node in result.expanded_parents
                ],
                "branches": serialized_branches,
                "unique_node_count": len(unique_node_ids),
                "task_projection": _serialize_task_topology_projection(
                    cayu_app,
                    task_result,
                    status=task_projection_status,
                ),
                "edges": _execution_topology_edges(result, task_result),
            }
        )
        response_payload = response_value.model_dump(mode="json")
        if not json_utf8_size_within_limit(
            response_payload,
            body.max_result_bytes,
        ):
            raise HTTPException(
                status_code=413,
                detail=(
                    "Session topology exceeds max_result_bytes. Request fewer "
                    "expanded session/task branches or smaller branch limits."
                ),
            )
        response.headers["Cache-Control"] = "private, no-store"
        return response_payload

    router.add_api_route(
        "/sessions/{session_id}/topology",
        get_session_topology,
        methods=["POST"],
        response_model=SessionTopologyResponse,
        responses=SESSION_TOPOLOGY_ENDPOINT_RESPONSES,
        dependencies=protected,
        route_class_override=_BoundedSessionTopologyRoute,
    )

    @router.post(
        "/sessions/summary",
        response_model=SessionsSummaryResponse,
        dependencies=protected,
    )
    async def get_sessions_summary(
        body: SessionsSummaryBody | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 1000,
        offset: Annotated[int, Query(ge=0)] = 0,
        cursor: Annotated[str | None, Query()] = None,
        q: Annotated[str | None, Query()] = None,
        status: SessionStatus | None = None,
        debug_state: SessionDebugState | None = None,
        agent_name: str | None = None,
        provider_name: str | None = None,
        model: str | None = None,
        environment_name: str | None = None,
        parent_session_id: str | None = None,
        causal_budget_id: str | None = None,
        order_by: SessionOrder = SessionOrder.UPDATED_AT_DESC,
        label: Annotated[list[str] | None, Query()] = None,
        label_selector: Annotated[list[str] | None, Query()] = None,
    ):
        body = body or SessionsSummaryBody()
        selection = SessionOverviewSelection(text=_clean_optional_query_value(q, "q"))
        labels = _parse_session_label_filters(label)
        label_selectors = _parse_session_label_selectors(label_selector)
        (
            private_parent_session_id,
            private_causal_budget_id,
        ) = await _resolve_session_query_authority_filters(
            parent_session_id=parent_session_id,
            causal_budget_id=causal_budget_id,
        )
        try:
            result, query_binding, _ = await selection.read_page(
                session_store,
                SessionQuery(
                    q=_clean_optional_query_value(q, "q"),
                    status=status,
                    debug_state=debug_state,
                    agent_name=_clean_optional_query_value(agent_name, "agent_name"),
                    provider_name=_clean_optional_query_value(provider_name, "provider_name"),
                    model=_clean_optional_query_value(model, "model"),
                    environment_name=_clean_optional_query_value(
                        environment_name,
                        "environment_name",
                    ),
                    parent_session_id=private_parent_session_id,
                    causal_budget_id=private_causal_budget_id,
                    labels=labels,
                    label_selectors=label_selectors,
                    limit=limit,
                    offset=offset,
                    cursor=None,
                    include_total_count=True,
                    order_by=order_by,
                ),
                cursor=cursor,
                include=("summary",),
                project_session=partial(_serialize_session_base, cayu_app),
                project_title=overview_service.project_title,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        sessions = result.sessions
        from cayu.runtime._cost_accounting import causal_cost_summary
        from cayu.runtime._usage_accounting import UsageAccountingReducer, causal_usage_summary

        session_ids = list(dict.fromkeys(session.id for session in sessions))
        query = EventQuery(session_ids=tuple(session_ids))
        usage_snapshot = (
            await session_store.read_usage_accounting(query, by_session=True, by_identity=True)
            if session_ids
            else UsageAccountingReducer(query, by_session=True).snapshot()
        )
        usage_summary = _serialize_causal_budget_usage_summary(
            cayu_app,
            causal_usage_summary(usage_snapshot, "session-query", session_ids),
        )
        usage_summary.pop("causal_budget_id", None)
        provider_breakdown = _usage_breakdown(usage_snapshot.provider_summaries)
        model_breakdown = _usage_breakdown(usage_snapshot.model_summaries)
        cost_summary = None
        if body.pricing is not None:
            from cayu.runtime._cost_accounting import CostAccountingReducer

            cost_query = query.model_copy(
                update={
                    "before_sequence": usage_snapshot.through_sequence + 1
                    if usage_snapshot.through_sequence < MAX_DURABLE_JSON_INTEGER
                    else None
                }
            )
            cost_snapshot = (
                await session_store.read_cost_accounting(
                    cost_query, body.pricing, currency=body.currency, details=True, by_session=True
                )
                if session_ids
                else CostAccountingReducer(
                    cost_query, body.pricing, currency=body.currency, details=True, by_session=True
                ).snapshot()
            )
            cost_summary = _serialize_causal_budget_cost_summary(
                cayu_app,
                causal_cost_summary(cost_snapshot, "session-query", session_ids),
            )
            cost_summary.pop("causal_budget_id", None)

        session_items = []
        for session in sessions:
            outcome = await session_store.summarize_outcome(session.id)
            event_summary = await session_store.summarize_events(session.id)
            session_items.append(
                {
                    "session": _serialize_session(cayu_app, session),
                    "outcome": _serialize_session_outcome(cayu_app, outcome),
                    "events": {
                        "total_events": event_summary.total_events,
                        "counts_by_type": event_summary.counts_by_type,
                        "latest_event": (
                            None
                            if event_summary.latest_event is None
                            else _serialize_event_record(cayu_app, event_summary.latest_event)
                        ),
                    },
                }
            )

        try:
            next_cursor = selection.wrap(
                _serialize_session_cursor(cayu_app, result.next_cursor), query_binding
            )
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from None
        return {
            "session_count": len(sessions),
            "sessions": session_items,
            "next_cursor": next_cursor,
            "total_count": result.total_count,
            "usage": usage_summary,
            "provider_breakdown": provider_breakdown,
            "model_breakdown": model_breakdown,
            "cost": cost_summary,
        }

    @router.get(
        "/sessions/{session_id}/usage",
        response_model=SessionUsageSummary,
        responses={304: {"description": "The summary still matches `If-None-Match`."}},
        dependencies=protected,
    )
    async def get_session_usage(
        session_id: NonBlankString,
        response: Response,
        if_none_match: Annotated[str | None, Header()] = None,
    ):
        try:
            snapshot = await accounting.read_session_usage_snapshot(
                session_id,
                session_store=cayu_app.session_store,
                resolve_session=cayu_app._resolve_public_session_id,
                project_session=cayu_app.project_session_id_for_exposure,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Session not found") from exc
        headers = {"ETag": _session_usage_etag(snapshot), "Cache-Control": "private, no-cache"}
        if if_none_match_matches(if_none_match, headers["ETag"]):
            return Response(status_code=304, headers=headers)
        response.headers.update(headers)
        return snapshot.summary

    @router.post(
        "/sessions/{session_id}/cost",
        response_model=SessionCostSummary,
        dependencies=protected,
    )
    async def estimate_session_cost(session_id: NonBlankString, body: SessionCostBody):
        try:
            summary = await cayu_app.get_session_cost(
                session_id,
                body.pricing,
                currency=body.currency,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Session not found") from exc
        return summary

    @router.get(
        "/causal-budgets/{causal_budget_id}/usage",
        response_model=CausalBudgetUsageSummary,
        dependencies=protected,
    )
    async def get_causal_budget_usage(causal_budget_id: NonBlankString):
        try:
            summary = await cayu_app.get_causal_budget_usage(causal_budget_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Causal budget not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return summary

    @router.post(
        "/causal-budgets/{causal_budget_id}/cost",
        response_model=CausalBudgetCostSummary,
        dependencies=protected,
    )
    async def estimate_causal_budget_cost(
        causal_budget_id: NonBlankString,
        body: SessionCostBody,
    ):
        try:
            summary = await cayu_app.get_causal_budget_cost(
                causal_budget_id,
                body.pricing,
                currency=body.currency,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Causal budget not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return summary

    @router.post(
        "/causal-budgets/{causal_budget_id}/summary",
        response_model=CausalBudgetSummaryResponse,
        responses=CAUSAL_BUDGET_SUMMARY_ENDPOINT_RESPONSES,
        dependencies=protected,
    )
    async def get_causal_budget_summary(
        causal_budget_id: NonBlankString,
        body: SessionCostBody,
    ):
        try:
            private_causal_budget_id = await cayu_app._resolve_public_causal_budget_id(
                causal_budget_id
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        sessions = await _list_all_causal_sessions(
            private_causal_budget_id,
            max_sessions=_CAUSAL_BUDGET_SUMMARY_MAX_SESSIONS,
        )
        if not sessions:
            raise HTTPException(status_code=404, detail="Causal budget not found")

        from cayu.runtime._cost_accounting import CostAccountingOutputTooLarge, causal_cost_summary
        from cayu.runtime._usage_accounting import causal_usage_summary

        session_ids = list(dict.fromkeys(session.id for session in sessions))
        query = EventQuery(
            causal_budget_id=private_causal_budget_id, session_ids=tuple(session_ids)
        )
        try:
            usage_snapshot = await session_store.read_usage_accounting(query, by_session=True)
            cost_snapshot = await session_store.read_cost_accounting(
                query.model_copy(
                    update={
                        "before_sequence": usage_snapshot.through_sequence + 1
                        if usage_snapshot.through_sequence < MAX_DURABLE_JSON_INTEGER
                        else None
                    }
                ),
                body.pricing,
                currency=body.currency,
                details=True,
                by_session=True,
                max_detail_bytes=_CAUSAL_BUDGET_SUMMARY_MAX_RESULT_BYTES,
            )
        except CostAccountingOutputTooLarge as exc:
            raise HTTPException(
                status_code=413, detail="Causal-budget summary exceeds max_result_bytes."
            ) from exc
        except NotImplementedError as exc:
            raise HTTPException(
                status_code=501,
                detail="The configured session store cannot enforce bounded accounting reads.",
            ) from exc
        usage_summary = causal_usage_summary(usage_snapshot, private_causal_budget_id, session_ids)
        cost_summary = causal_cost_summary(cost_snapshot, private_causal_budget_id, session_ids)
        session_items = []
        for session in sessions:
            outcome = await session_store.summarize_outcome(session.id)
            event_summary = await session_store.summarize_events(session.id)
            session_items.append(
                {
                    "session": _serialize_session(cayu_app, session),
                    "outcome": _serialize_session_outcome(cayu_app, outcome),
                    "events": {
                        "total_events": event_summary.total_events,
                        "counts_by_type": event_summary.counts_by_type,
                        "latest_event": (
                            None
                            if event_summary.latest_event is None
                            else _serialize_event_record(cayu_app, event_summary.latest_event)
                        ),
                    },
                }
            )

        response_value = {
            "causal_budget_id": cayu_app.project_causal_budget_id_for_exposure(
                private_causal_budget_id,
                session_ids=(session.id for session in sessions),
            ),
            "session_count": len(sessions),
            "sessions": session_items,
            "usage": _serialize_causal_budget_usage_summary(cayu_app, usage_summary),
            "cost": _serialize_causal_budget_cost_summary(cayu_app, cost_summary),
        }
        if not json_utf8_size_within_limit(
            response_value,
            _CAUSAL_BUDGET_SUMMARY_MAX_RESULT_BYTES,
        ):
            raise HTTPException(
                status_code=413,
                detail=(
                    "Causal-budget summary exceeds max_result_bytes. Use the bounded "
                    "session topology and store-native usage rollup for large workflows."
                ),
            )
        return response_value

    @router.get(
        "/sessions/{session_id}/state",
        response_model=SessionStateResponse,
        responses=SESSION_STATE_ENDPOINT_RESPONSES,
        dependencies=protected,
        description=(
            "Return bounded lifecycle state. The response carries a weak `ETag`; "
            "a matching `If-None-Match` returns `304` without a body."
        ),
    )
    async def get_session_state(
        session_id: NonBlankString,
        http_request: Request,
        response: Response,
    ):
        session_id = await _resolve_public_session_id(session_id)
        state = await session_store.load_state(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        interruption_cascade = await cayu_app.interruption_cascade_status(session_id)
        provider_operation = await inspect_provider_operation(session_store, session_id)
        model_stage = await inspect_model_stage(session_store, session_id)
        execution = await cayu_app.inspect_session_execution(session_id)
        from cayu.environments.snapshot_lifecycle import inspect_execution_snapshots

        execution_snapshots = await inspect_execution_snapshots(session_store, session_id)
        body = {
            "session_id": cayu_app.project_session_id_for_exposure(state.id),
            "status": state.status,
            "updated_at": state.updated_at.isoformat(),
            "last_activity_at": state.last_activity_at.isoformat(),
            "interruption_cascade": interruption_cascade,
            "provider_operation": provider_operation.model_dump(mode="json"),
            "model_stage": _public_model_stage(model_stage),
            "execution": execution.model_dump(mode="json"),
            "execution_snapshots": [item.model_dump(mode="json") for item in execution_snapshots],
        }
        # `no-cache` lets a browser store the body but revalidate every read,
        # so repeated polls of an unchanged session cost a 304 and no body.
        return tagged_json(
            http_request, response, body, tagged=body, cache_control="private, no-cache"
        )

    async def get_session_tool_view(
        session_id: NonBlankString,
        limit: Annotated[
            int,
            Query(ge=1, le=TOOL_DISCOVERY_INSPECTION_MAX_GRANTS),
        ] = TOOL_DISCOVERY_INSPECTION_MAX_GRANTS,
        auth_context: AuthContext = tool_view_auth_context,
    ) -> ToolDiscoveryViewInspection:
        """Inspect one tenant-bound current view without callable authority."""

        private_session_id = await _resolve_tool_view_session_id(session_id)
        session = await session_store.load(private_session_id)
        if session is None or session.invocation.origin.tenant != auth_context.tenant:
            # Do not disclose whether another tenant owns the supplied identity.
            raise HTTPException(
                status_code=404,
                detail="Tool view not found.",
            )
        try:
            inspection = await cayu_app._inspect_tool_discovery_view_for_session(
                session,
                limit=limit,
            )
        except KeyError:
            raise HTTPException(
                status_code=404,
                detail="Tool view not found.",
            ) from None
        except ToolDiscoveryViewNotEnabledError:
            raise HTTPException(
                status_code=404,
                detail="Tool view not found.",
            ) from None
        except ToolDiscoveryViewInconsistentError as exc:
            raise HTTPException(
                status_code=409,
                detail="Tool view is inconsistent.",
            ) from exc
        return inspection

    router.add_api_route(
        "/sessions/{session_id}/tool-view",
        get_session_tool_view,
        methods=["GET"],
        response_model=ToolDiscoveryViewInspection,
        responses=TOOL_DISCOVERY_VIEW_ENDPOINT_RESPONSES,
        route_class_override=_private_tool_discovery_view_route_class(cayu_app),
    )

    @router.get(
        "/sessions/{session_id}/summary",
        response_model=SessionSummaryResponse,
        dependencies=protected,
    )
    async def get_session_summary(session_id: NonBlankString):
        session_id = await _resolve_public_session_id(session_id)
        session = await session_store.load(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        event_summary = await session_store.summarize_events(session_id)
        outcome = await session_store.summarize_outcome(session_id)
        transcript_page = await session_store.query_transcript(
            TranscriptQuery(session_id=session_id, limit=1)
        )
        usage_summary = await cayu_app.get_session_usage(session_id)

        return {
            "session": _serialize_session(cayu_app, session),
            "events": {
                "total_events": event_summary.total_events,
                "counts_by_type": event_summary.counts_by_type,
                "latest_event": (
                    None
                    if event_summary.latest_event is None
                    else _serialize_event_record(cayu_app, event_summary.latest_event)
                ),
            },
            "transcript": {
                "total_messages": transcript_page.total_records,
            },
            "outcome": _serialize_session_outcome(cayu_app, outcome),
            "usage": usage_summary,
        }

    async def _list_all_causal_sessions(
        causal_budget_id: str,
        *,
        max_sessions: int,
    ) -> list[Session]:
        sessions: list[Session] = []
        cursor = None
        while True:
            remaining_with_sentinel = max_sessions + 1 - len(sessions)
            result = await session_store.list_sessions(
                SessionQuery(
                    causal_budget_id=causal_budget_id,
                    limit=min(1000, remaining_with_sentinel),
                    cursor=cursor,
                    order_by=SessionOrder.CREATED_AT_ASC,
                )
            )
            page = result.sessions
            if not page:
                return sessions
            sessions.extend(page)
            if len(sessions) > max_sessions:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Causal-budget summary exceeds the {max_sessions}-session "
                        "safety limit. Use the bounded session topology."
                    ),
                )
            if result.next_cursor is None:
                return sessions
            cursor = result.next_cursor

    @router.get(
        "/sessions/{session_id}/interactions",
        response_model=ListSessionInteractionsResponse,
        dependencies=protected,
    )
    async def list_session_interactions(
        session_id: NonBlankString,
        before_sequence: int | None = Query(default=None, ge=1),
        limit: int = Query(default=50, ge=1, le=100),
    ):
        session_id = await _resolve_public_session_id(session_id)
        public_session_id = cayu_app.project_session_id_for_exposure(session_id)
        state = await session_store.load_state(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        records = await session_store.query_latest_interaction_events(
            session_id,
            before_sequence=before_sequence,
            limit=limit + 1,
        )
        page = records[:limit]
        return {
            "session_id": public_session_id,
            "interactions": [_serialize_interaction_record(cayu_app, record) for record in page],
            "next_sequence": page[-1].sequence if page else before_sequence,
            "has_more": len(records) > limit,
        }

    @router.get(
        "/sessions/{session_id}/interactions/{interaction_id}",
        response_model=ApiInteractionSummary,
        dependencies=protected,
    )
    async def get_session_interaction(
        session_id: NonBlankString,
        interaction_id: NonBlankString,
    ):
        session_id = await _resolve_public_session_id(session_id)
        state = await session_store.load_state(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        interaction_id = await _resolve_public_interaction_id(
            session_id=session_id,
            value=interaction_id,
        )
        records = await session_store.query_events(
            EventQuery(
                session_id=session_id,
                interaction_id=interaction_id,
                event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=1,
            )
        )
        if not records:
            raise HTTPException(status_code=404, detail="Interaction not found")
        return _serialize_interaction_record(cayu_app, records[0])

    register_session_call_routes(
        router,
        protected=protected,
        store=session_store,
        resolve_session=_resolve_public_session_id,
        resolve_interaction=lambda session_id, value: _resolve_public_interaction_id(
            session_id=session_id, value=value
        ),
        project_session=cayu_app.project_session_id_for_exposure,
        redact=cayu_app.redact_json,
        codec=lambda: cayu_app._public_authority_alias_codec,
        pricing_route=_BoundedSessionPricingRoute,
    )
    register_runtime_timing_route(
        router,
        protected=protected,
        cayu_app=cayu_app,
        store=session_store,
        timing_recorder=lambda: cayu_app._event_writer.timing,
        resolve_session=_resolve_public_session_id,
        redact=cayu_app.redact_json,
        codec=lambda: cayu_app._public_authority_alias_codec,
    )
    register_session_rollup_route(
        router,
        protected=protected,
        store=session_store,
        redact=cayu_app.redact_json,
        serialize_cursor=partial(_serialize_session_cursor, cayu_app),
        pricing_route=_BoundedSessionPricingRoute,
        resolve_scope=_resolve_rollup_scope,
    )
    register_session_forks_route(
        router,
        protected=protected,
        compare=cayu_app.compare_session_forks,
        redact=cayu_app.redact_json,
        pricing_route=_BoundedSessionPricingRoute,
    )
    register_session_trace(
        router,
        protected=protected,
        resolve_session=_resolve_public_session_id,
        reader=SessionTraceReader(
            session_store,
            project_event=lambda record: _serialize_event_record(cayu_app, record),
            project_part=lambda part: _serialize_message_part(cayu_app, part),
            project_session=cayu_app.project_session_id_for_exposure,
            # The tool name the event projection gives every public event.
            project_tool_name=cayu_app._secret_redactor.redact_text,
        ),
    )

    register_session_chain(
        router,
        protected=protected,
        store=session_store,
        resolve_session=_resolve_public_session_id,
        project_session=cayu_app.project_session_id_for_exposure,
    )
    register_transcript_message(
        router,
        protected=protected,
        store=session_store,
        resolve_session=_resolve_public_session_id,
        serialize_message=partial(_serialize_transcript_message, cayu_app),
        app=cayu_app,
    )
    register_session_events(
        router,
        protected=protected,
        store=session_store,
        serialize_event=partial(_serialize_event_record, cayu_app),
        project_session=cayu_app.project_session_id_for_exposure,
        project_head=cayu_app._project_persisted_event_head_for_exposure,
        resolve_session=_resolve_public_session_id,
        resolve_interaction=_resolve_public_interaction_id,
        resolve_event_record=_public_or_legacy_event_record,
    )

    @router.get(
        SESSION_FOLLOW_PATH,
        response_class=EventSourceResponse,
        responses=SESSION_FOLLOW_ENDPOINT_RESPONSES,
        description=(
            "Follow one session's durable events over Server-Sent Events without "
            "admitting or re-running any mutation. Start after `after_sequence`, or "
            "resume after the event named by the standard `Last-Event-ID` header, "
            "which takes precedence so a browser EventSource reconnects natively. "
            "Filters match `GET /sessions/{session_id}/events`. The stream sends SSE "
            "comment heartbeats and, after the session's terminal event, one "
            "`event: end` frame before closing; an already-terminal session drains "
            "and closes immediately. Concurrent streams are capped per caller and "
            "per session and return `429` with `Retry-After` when exceeded."
        ),
    )
    async def follow_session_events(
        session_id: NonBlankString,
        http_request: Request,
        after_sequence: int | None = Query(
            default=None,
            ge=0,
            description=(
                "Stream only events with a greater durable sequence. Ignored when "
                "a `Last-Event-ID` header is present."
            ),
        ),
        event_type: str | None = Query(
            default=None,
            description="Send only events of this type.",
        ),
        exclude_event_type: str | None = Query(
            default=None,
            description="Do not send events of this type.",
        ),
        interaction_id: str | None = Query(
            default=None,
            description="Send only events attributed to this interaction.",
        ),
        auth_context: AuthContext | None = optional_auth_context,
    ):
        session_id = await _resolve_public_session_id(session_id)
        public_session_id = cayu_app.project_session_id_for_exposure(session_id)
        state = await session_store.load_state(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if interaction_id is not None:
            interaction_id = await _resolve_public_interaction_id(
                session_id=session_id,
                value=interaction_id,
            )
        try:
            # Validate filters exactly as the list endpoint does. The follow
            # loop reads unfiltered pages so terminal tracking sees every event.
            filter_query = EventQuery(
                session_id=session_id,
                event_type=event_type,
                interaction_id=interaction_id,
                exclude_event_types=(exclude_event_type,) if exclude_event_type is not None else (),
                after_sequence=after_sequence,
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=exc.errors(include_context=False, include_url=False),
            ) from exc
        included_type = None if filter_query.event_type is None else str(filter_query.event_type)
        excluded_types = frozenset(map(str, filter_query.exclude_event_types))
        included_interaction_id = filter_query.interaction_id

        def include_event(event: Event) -> bool:
            event_type_name = str(event.type)
            if included_type is not None and event_type_name != included_type:
                return False
            if event_type_name in excluded_types:
                return False
            return included_interaction_id is None or (
                event.interaction_id == included_interaction_id
            )

        marker_record: EventRecord | None = None
        start_after_sequence = filter_query.after_sequence
        last_event_id = http_request.headers.get("last-event-id")
        if last_event_id is not None:
            marker = parse_last_event_id(
                last_event_id,
                expected_session_id=session_id,
                public_session_id=public_session_id,
            )
            if marker is None:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Last-Event-ID must use a session-bound Cayu public event id "
                        f"or the explicit `{SSE_REPLAY_START_MARKER_FORMAT}` start marker."
                    ),
                )
            marker_session_id, last_seen_event_id = marker
            if marker_session_id not in {session_id, public_session_id}:
                raise HTTPException(
                    status_code=422,
                    detail="Last-Event-ID session does not match the request session_id.",
                )
            start_after_sequence = None
            if last_seen_event_id is not None:
                marker_record = await _marker_record(session_id, last_seen_event_id)
                start_after_sequence = marker_record.sequence
        elif start_after_sequence is not None:
            # The latest event at or before the cursor is the client's boundary.
            # It lets an already-terminal session close as soon as it drains.
            boundary_records = await session_store.query_events(
                EventQuery(
                    session_id=session_id,
                    before_sequence=min(start_after_sequence + 1, MAX_DURABLE_JSON_INTEGER),
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
            )
            marker_record = boundary_records[0] if boundary_records else None

        principal: _SessionFollowPrincipal = (
            None if auth_context is None else (auth_context.tenant, auth_context.subject)
        )
        if not session_follow_limiter.try_acquire(principal, session_id):
            raise HTTPException(
                status_code=429,
                detail="Too many concurrent session follow streams.",
                headers={"Retry-After": str(SESSION_FOLLOW_RETRY_AFTER_SECONDS)},
            )
        return _SessionFollowEventSourceResponse(
            _stream_durable_session_events(
                session_id=session_id,
                initial_status=state.status,
                after_sequence=start_after_sequence,
                marker_record=marker_record,
                include_event=include_event,
                end_on_terminal=True,
                inspect_payload=True,
            ),
            send_timeout=SSE_SEND_TIMEOUT_SECONDS,
            heartbeat_s=session_follow_heartbeat_s,
            release=lambda: session_follow_limiter.release(principal, session_id),
        )

    @router.get(
        "/sessions/{session_id}/transcript",
        response_model=SessionTranscriptResponse,
        dependencies=protected,
        description=TRANSCRIPT_DESCRIPTION,
    )
    async def get_session_transcript(
        session_id: NonBlankString,
        role: MessageRole | None = None,
        interaction_id: Annotated[
            NonBlankString | None,
            Query(description="Return only transcript records attributed to this interaction."),
        ] = None,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=_TRANSCRIPT_PAGE_LIMIT_MAX),
        include_thinking: bool = Query(default=True),
        max_part_bytes: int | None = Query(
            default=None,
            ge=MIN_PART_BYTES,
            description=(
                "Cut longer text and tool-result content to this many UTF-8 bytes and leave "
                "out longer tool-result `structured` data and `artifacts`, marking each such "
                "part `truncated` with its `full_bytes`. Read the whole message from "
                "`GET /sessions/{session_id}/transcript/{message_index}`."
            ),
        ),
    ):
        session_id = await _resolve_public_session_id(session_id)
        public_session_id = cayu_app.project_session_id_for_exposure(session_id)
        state = await session_store.load_state(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")

        if interaction_id is not None:
            interaction_id = await _resolve_public_interaction_id(
                session_id=session_id,
                value=interaction_id,
            )

        transcript_page = await session_store.query_transcript(
            TranscriptQuery(
                session_id=session_id,
                role=role,
                interaction_id=interaction_id,
                offset=offset,
                limit=limit,
                include_thinking=include_thinking,
            )
        )
        # Advance by the queried window size, not the returned record count: the
        # include_thinking filter can drop thinking-only records from a page, so
        # len(records) under-counts the messages consumed and would stall pagination.
        consumed = min(limit, max(0, transcript_page.total_records - offset))
        next_offset = offset + consumed

        messages = [
            _serialize_transcript_message(
                cayu_app, session_id, record.index, record.message, record.interaction_id
            )
            for record in transcript_page.records
        ]
        await add_outcomes(session_store, session_id, transcript_page, messages, cayu_app)
        if max_part_bytes is not None:
            messages = [truncate_message_parts(item, max_part_bytes) for item in messages]
        return {
            "session_id": public_session_id,
            "messages": messages,
            "offset": offset,
            "next_offset": next_offset,
            "has_more": next_offset < transcript_page.total_records,
            "total_messages": transcript_page.total_records,
        }

    @router.get(
        "/sessions/{session_id}",
        response_model=ApiSessionDetail,
        dependencies=protected,
    )
    async def get_session(session_id: NonBlankString):
        try:
            session_id = await cayu_app._resolve_public_session_id(session_id)
        except PublicSessionAliasNotFound:
            raise HTTPException(status_code=404, detail="Session not found") from None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        session = await session_store.load(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return _serialize_session_detail(cayu_app, session)

    @router.delete("/sessions/{session_id}", status_code=204, dependencies=protected)
    async def delete_session(session_id: NonBlankString):
        try:
            session_id = await cayu_app._resolve_public_session_id(session_id)
        except PublicSessionAliasNotFound:
            return None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        try:
            # The HTTP API deletes any session the closure admits, not only finished ones.
            await cayu_app.delete_session(session_id, finished_only=False)
        except (ValueError, NotImplementedError) as exc:
            # A store the closure can't use (one that can't fence it) refuses the
            # deletion as any other unprovable closure does.
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return None

    @router.post(
        "/sessions/{session_id}/close",
        response_model=ApiSessionCloseResult,
        dependencies=protected,
        summary="Close a session nobody will continue, or one a lost worker left running",
    )
    async def close_session(
        session_id: NonBlankString,
        body: CloseSessionBody,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        """Fail a pending or interrupted session as closed, keeping its history.

        The session's pending approval or question leaves the inbox, and the
        reason and the caller are recorded on its ``session.failed`` event. A
        running session is closed when its owner is provably gone (a lapsed
        execution lease, a process that died, or every task of it finished),
        including where its environment isn't registered. A running session
        whose owner is live or not known to be gone, one already ended, or one
        with unfinished tasks or child sessions is refused with 409. Repeating a
        close returns the closed session.
        """

        try:
            private_session_id = await cayu_app._resolve_public_session_id(session_id)
        except PublicSessionAliasNotFound:
            raise HTTPException(status_code=404, detail="Session not found") from None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        closed_by = _request_actor(auth_context, body.closed_by, field_name="resolved_by")
        try:
            result = await cayu_app.close_session(
                session_id, reason=body.reason, closed_by=closed_by, waiting_on=body.waiting_on
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Session not found") from None
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=cayu_app.redact_json(str(exc))) from exc
        session = await session_store.load(private_session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return {
            "session": _serialize_session_detail(cayu_app, session),
            "actions": [action.value for action in result.actions],
            "message": result.message,
        }

    @router.post(
        "/sessions/{session_id}/rollover",
        response_model=SessionRollover,
        dependencies=protected,
        summary="Continue a long-lived session that has ended in a fresh successor",
    )
    async def roll_over_session(session_id: NonBlankString, body: RollOverSessionBody):
        """Start a successor of an ended session from its context summary, as
        ``CayuApp.roll_over_session`` does: a fork that starts from the session's
        compaction summary and the messages after it, or from the ``seed`` the caller
        wrote instead, linked to the source. Sending it again from the same source
        position returns the same successor; another seed or other metadata under the
        same ``successor_session_id`` is refused with 409. So is a session that still
        runs, waits on anything, didn't complete and has something open, was followed by
        another attempt, or has neither a summary nor a seed, and a successor that can't
        fit its first request. ``unknown_tool_calls`` names the calls a closed session left
        without a known outcome.
        """

        try:
            private_session_id = await cayu_app._resolve_public_session_id(session_id)
        except PublicSessionAliasNotFound:
            raise HTTPException(status_code=404, detail="Session not found") from None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if await session_store.load(private_session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        try:
            return await cayu_app.roll_over_session(
                session_id,
                successor_session_id=body.successor_session_id,
                seed=body.seed,
                metadata=body.metadata,
            )
        except (KeyError, RuntimeError, ValueError, ExecutionDeadlineExceeded) as exc:
            detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            raise HTTPException(status_code=409, detail=cayu_app.redact_json(str(detail))) from exc

    @router.post(
        "/sessions/deletions",
        response_model=SessionBulkDeletion,
        dependencies=protected,
        summary="Delete every session the filters match, as DELETE /sessions/{session_id} does one",
    )
    async def delete_matching_sessions(
        body: DeleteSessionsBody,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        """At least one filter is required. Matches are examined oldest first, at most
        ``max_sessions`` per request; ``has_more`` says more match, so send the request
        again with ``after`` set to ``next_after``. Refused sessions aren't examined
        again on the next page."""

        filters = body.model_dump(
            include={"labels", "agent_name", "task_id", "status"}, exclude_defaults=True
        )
        if not filters:
            raise HTTPException(422, "Give at least one filter; deleting every session is refused.")
        try:
            query = SessionQuery.model_validate(filters)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_context=False)) from exc
        # A position names a private session id, so it leaves sealed to these filters.
        binding = [
            filters,
            None if auth_context is None else [auth_context.subject, auth_context.tenant],
        ]
        after = (
            None
            if body.after is None
            else inbox_cursor.open("session-deletions", body.after, binding)
        )
        result = await delete_sessions(
            cayu_app,
            query,
            close_reason=body.close_reason,
            closed_by=_request_actor(auth_context, None, field_name="resolved_by"),
            max_sessions=body.max_sessions,
            after=after,
        )
        # Session ids leave the API only as their public projection.
        expose = cayu_app.project_session_id_for_exposure
        return result.model_copy(
            update={
                "deleted": tuple(expose(item) for item in result.deleted),
                "closed": tuple(expose(item) for item in result.closed),
                "refused": tuple(
                    item.model_copy(update={"session_id": expose(item.session_id)})
                    for item in result.refused
                ),
                "next_after": (
                    None
                    if result.next_after is None
                    else inbox_cursor.seal("session-deletions", result.next_after, binding)
                ),
            }
        )

    @router.patch(
        "/sessions/{session_id}/labels",
        dependencies=protected,
        response_model=ApiSession,
    )
    async def update_session_labels(
        session_id: NonBlankString,
        body: UpdateSessionLabelsBody,
    ):
        session_id = await _resolve_public_session_id(session_id)
        try:
            require_durable_json_text(body.labels, "labels")
            session = await session_store.update_labels(session_id, body.labels)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _serialize_session(cayu_app, session)

    @router.patch(
        "/sessions/{session_id}/metadata",
        dependencies=protected,
        response_model=ApiSession,
    )
    async def update_session_metadata(
        session_id: NonBlankString,
        body: UpdateSessionMetadataBody,
    ):
        session_id = await _resolve_public_session_id(session_id)
        try:
            require_durable_json_text(body.metadata, "metadata")
            session = await session_store.update_metadata(session_id, body.metadata)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _serialize_session(cayu_app, session)

    @router.get(
        "/tasks",
        response_model=list[ApiTaskListItem] | ApiTaskIndex | list[ApiTaskDetail],
        dependencies=protected,
        responses={304: {"description": "The list still matches `If-None-Match`."}},
        description=(
            "List tasks. `input` and `metadata` filters (repeatable, `key=value`) match a "
            "top-level value of the task's input or metadata as the task detail shows it; "
            "numbers match by value and booleans as true or false. `label` filters (repeatable, "
            "`key=value`) keep tasks created with every one of those labels. `ids` alone returns "
            "those tasks' details. It has a weak `ETag`; a matching `If-None-Match` returns `304`."
        ),
    )
    async def list_tasks(
        http_request: Request,
        response: Response,
        auth_context: AuthContext | None = optional_auth_context,
        include: Literal["counts"] | None = None,
        include_internal: bool = True,
        cursor: str | None = None,
        q: str | None = None,
        status: TaskStatus | None = None,
        statuses: Annotated[list[TaskStatus] | None, Query()] = None,
        task_type: str | None = Query(default=None, alias="type"),
        types: Annotated[list[str] | None, Query()] = None,
        session_id: str | None = None,
        parent_task_id: str | None = None,
        assigned_agent_name: str | None = None,
        input_filter: Annotated[list[str] | None, Query(alias="input")] = None,
        metadata_filter: Annotated[list[str] | None, Query(alias="metadata")] = None,
        label: Annotated[list[str] | None, Query()] = None,
        order_by: TaskOrder = TaskOrder.UPDATED_AT_DESC,
        limit: int = 50,
        offset: int = 0,
        ids: Annotated[list[str] | None, Query()] = None,
    ):
        response.headers["Cache-Control"] = "private, no-store"
        if ids is not None:
            return await read_tasks_by_ids(cayu_app, http_request, response, ids)
        values = parse_task_value_filters(input_filter, metadata_filter)
        labels = _parse_session_label_filters(label)
        if task_store is None:
            if include == "counts":
                raise HTTPException(501, "Task index is unavailable.")
            return []
        try:
            query = TaskQuery(
                q=q,
                status=status,
                type=task_type,
                types=None if not types else tuple(types),
                session_id=session_id,
                parent_task_id=parent_task_id,
                assigned_agent_name=assigned_agent_name,
                labels=labels,
                order_by=order_by,
                limit=limit,
                offset=offset,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_context=False)) from exc
        if cursor is not None and include is None:
            raise HTTPException(422, "Task cursors require include=counts.")
        if (
            include == "counts"
            or q is not None
            or not include_internal
            or statuses
            or types
            or values
            or any(
                value is not None
                for value in (task_type, session_id, parent_task_id, assigned_agent_name)
            )
        ):
            page = await read_task_index(
                cayu_app,
                query,
                include_internal=include_internal,
                cursor=cursor,
                prerequisite_task_id=None,
                serialize=_serialize_task_list_item,
                seal=inbox_cursor,
                actor=auth_context,
                statuses=tuple(statuses or ()),
                allow_offset=include is None,
                values=values,
                redact=lambda value, field: _redact_control_plane_json(cayu_app, value, field),
            )
            body: Any = page if include == "counts" else page["items"]
        else:
            tasks = await task_store.list_tasks(query)
            body = [_serialize_task_list_item(cayu_app, t) for t in tasks]
        # A watch that reads an unchanged list gets a 304 and no body.
        return tagged_json(
            http_request, response, body, tagged={"tasks": body}, cache_control="private, no-store"
        )

    async def _require_task_store():
        if task_store is None:
            raise HTTPException(status_code=404, detail="Task store is not configured.")
        return task_store

    async def _apply_schedule_mutation(body: TaskRescheduleRequest | TaskScheduleCancelRequest):
        await _require_task_store()
        try:
            if isinstance(body, TaskRescheduleRequest):
                receipt = await cayu_app.reschedule_task(body)
            else:
                receipt = await cayu_app.cancel_scheduled_task(body)
        except KeyError:
            raise HTTPException(status_code=404, detail="Scheduled task was not found.") from None
        except TaskScheduleConflict:
            raise HTTPException(
                status_code=409, detail="Task schedule authority conflicts."
            ) from None
        except ValueError:
            raise HTTPException(
                status_code=422, detail="Task schedule request is invalid."
            ) from None
        except Exception:
            raise HTTPException(
                status_code=503, detail="Task schedule mutation is unavailable."
            ) from None
        return _serialize_task_schedule_receipt(cayu_app, receipt)

    async def reschedule_task(body: TaskRescheduleRequest):
        return await _apply_schedule_mutation(body)

    async def cancel_scheduled_task(body: TaskScheduleCancelRequest):
        return await _apply_schedule_mutation(body)

    async def list_task_schedule_events(
        task_id: NonBlankString,
        after_sequence: int = Query(default=0, ge=0, le=9007199254740991),
        limit: int = Query(default=100, ge=1, le=1000),
    ):
        await _require_task_store()
        try:
            events = await cayu_app.list_task_schedule_events(
                task_id, after_sequence=after_sequence, limit=limit
            )
        except TaskScheduleConflict:
            raise HTTPException(
                status_code=503, detail="Schedule history is unavailable."
            ) from None
        except ValueError:
            raise HTTPException(
                status_code=422, detail="Schedule history is unavailable."
            ) from None
        except Exception:
            raise HTTPException(
                status_code=503, detail="Schedule history is unavailable."
            ) from None
        return [
            {
                "task_id": cayu_app.redact_json(event.task_id),
                "sequence": event.sequence,
                "type": event.type.value,
                "revision": event.revision,
                "occurred_at": event.occurred_at.isoformat(),
                "available_at": event.available_at.isoformat(),
                "policy": {
                    "expires_at": (
                        event.policy.expires_at.isoformat() if event.policy.expires_at else None
                    ),
                    "misfire_policy": event.policy.misfire_policy.value,
                    "misfire_grace_seconds": event.policy.misfire_grace_seconds,
                },
                "invocation_id": cayu_app.redact_json(event.invocation_id),
                "operation_id": cayu_app.redact_json(event.operation_id),
            }
            for event in events
        ]

    router.add_api_route(
        "/tasks/{task_id}/schedule/events",
        list_task_schedule_events,
        methods=["GET"],
        dependencies=protected,
        response_model=list[ApiTaskScheduleEvent],
        route_class_override=_task_schedule_route_class(auth),
    )

    router.add_api_route(
        "/tasks/schedule/reschedule",
        reschedule_task,
        methods=["POST"],
        dependencies=protected,
        response_model=ApiTaskScheduleReceipt,
        route_class_override=_task_schedule_route_class(auth),
    )
    router.add_api_route(
        "/tasks/schedule/cancel",
        cancel_scheduled_task,
        methods=["POST"],
        dependencies=protected,
        response_model=ApiTaskScheduleReceipt,
        route_class_override=_task_schedule_route_class(auth),
    )

    register_task_latest_route(
        router, cayu_app=cayu_app, protected=protected, serialize_task=_serialize_task_detail
    )

    @router.get(
        "/tasks/{task_id}",
        response_model=ApiTaskDetail,
        dependencies=protected,
    )
    async def get_task(task_id: NonBlankString):
        store = await _require_task_store()
        task = await store.load_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
        return await with_waits_for(cayu_app, store, task, _serialize_task_detail(cayu_app, task))

    async def _apply_task_action(action, task_id: str):
        try:
            task = await action(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _serialize_task_detail(cayu_app, task)

    @router.post(
        "/tasks/{task_id}/pause",
        dependencies=protected,
        response_model=ApiTaskDetail,
    )
    async def pause_task(task_id: NonBlankString, body: TaskHoldBody | None = None):
        store = await _require_task_store()
        request_body = body or TaskHoldBody()
        return await _apply_task_action(
            lambda task_id: store.pause_task(
                task_id,
                reason=request_body.reason,
                payload=request_body.payload,
            ),
            task_id,
        )

    @router.post(
        "/tasks/{task_id}/block",
        dependencies=protected,
        response_model=ApiTaskDetail,
    )
    async def block_task(task_id: NonBlankString, body: TaskHoldBody | None = None):
        store = await _require_task_store()
        request_body = body or TaskHoldBody()
        return await _apply_task_action(
            lambda task_id: store.block_task(
                task_id,
                reason=request_body.reason,
                payload=request_body.payload,
            ),
            task_id,
        )

    @router.post(
        "/tasks/{task_id}/needs-attention",
        dependencies=protected,
        response_model=ApiTaskDetail,
    )
    async def mark_task_needs_attention(
        task_id: NonBlankString,
        body: TaskHoldBody | None = None,
    ):
        store = await _require_task_store()
        request_body = body or TaskHoldBody()
        return await _apply_task_action(
            lambda task_id: store.mark_task_needs_attention(
                task_id,
                reason=request_body.reason,
                payload=request_body.payload,
            ),
            task_id,
        )

    @router.post(
        "/tasks/{task_id}/resume",
        dependencies=protected,
        response_model=ApiTaskDetail,
    )
    async def resume_task(task_id: NonBlankString):
        store = await _require_task_store()
        return await _apply_task_action(store.resume_task, task_id)

    def _knowledge_review_workflow() -> KnowledgeReviewWorkflow:
        if knowledge_store is None:
            raise HTTPException(status_code=404, detail="Knowledge store is not configured.")
        return KnowledgeReviewWorkflow(
            knowledge_store,
            access_scope=knowledge_access_scope,
            namespace=knowledge_review_namespace,
            labels=knowledge_review_labels,
            default_limit=50,
        )

    async def _require_knowledge_access(
        auth_context: AuthContext | None,
        workflow: KnowledgeReviewWorkflow,
        entry_id: str,
        keeping: bool = False,
    ) -> None:
        """Refuse reviewing a proposal the inbox access rule hides, as if it were absent."""

        await inbox_gate.require_review(auth_context, workflow, entry_id, keeping=keeping)

    async def _refuse_keeping_own_proposal(
        workflow: KnowledgeReviewWorkflow, entry_id: str, reviewer_identity: str
    ) -> None:
        """Say plainly why keeping refuses the one who added a proposal (the activation rules
        forbid an entry's creator authorizing it), instead of the rule's own error."""

        try:
            entry = await workflow.get_entry(entry_id)
        except (PermissionError, ValueError):
            return  # The approval itself reports these.
        if (
            entry is not None
            and entry.status is KnowledgeStatus.PENDING
            and entry.created_by == reviewer_identity
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "You added this proposal, so someone else must keep it; you can still drop it."
                ),
            )

    async def _apply_knowledge_review_action(
        action, entry_id: str, auth_context: AuthContext | None
    ):
        try:
            result = await action(entry_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KnowledgeRevisionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KnowledgeActivationConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        decided = isinstance(result, KnowledgeReviewApproval | KnowledgeReviewRejection)
        if result.receipt.replayed if decided else result.replayed:
            # A repeat answers with the revision decided then, which can be another than
            # the current one that the rule was asked about.
            await inbox_gate.require_knowledge(auth_context, result.entry)
        await settle_kept_correction(cayu_app, result)
        cayu_app._knowledge_decided()
        kept_correction = None
        if isinstance(result, KnowledgeReviewApproval):
            recorded = result.receipt.authority.decision.annotations.get("reason")
            reason = recorded if type(recorded) is str else None
        elif isinstance(result, KnowledgeReviewRejection):
            reason = result.decision.reason
        else:  # a kept merge, or a KnowledgeCorrectionKept: the revision it became
            reason = result.reason
            kept_correction = entry_id if isinstance(result, KnowledgeCorrectionKept) else None
        return {
            **_serialize_reviewed_knowledge_entry(result.entry),
            "reason": cayu_app.redact_json(reason),
            "kept_correction": kept_correction,
        }

    @router.get(
        "/knowledge/pending",
        response_model=PendingKnowledgeListResponse,
    )
    async def list_pending_knowledge(
        namespace: str | None = None,
        label: Annotated[list[str] | None, Query()] = None,
        kind: Annotated[list[str] | None, Query()] = None,
        aspect: Annotated[list[str] | None, Query()] = None,
        visibility: Annotated[list[KnowledgeVisibility] | None, Query()] = None,
        source_type: str | None = None,
        source_id: str | None = None,
        cursor: str | None = Query(default=None, max_length=6144),
        limit: int = 50,
        max_bytes: int = 20_000,
        text: bool = Query(default=False, description=TEXT_QUERY),
        auth_context: AuthContext | None = optional_auth_context,
    ):
        text_page_limit(text, limit)
        workflow = _knowledge_review_workflow()
        try:
            filters: dict[str, Any] = {
                "namespace": _clean_optional_query_value(namespace, "namespace"),
                "labels": _parse_knowledge_label_filters(label),
                "kinds": (
                    _parse_knowledge_string_filters(kind, "kind") if kind is not None else None
                ),
                "visibilities": visibility,
                "aspects": _parse_knowledge_string_filters(aspect, "aspect"),
                "source_type": _clean_optional_query_value(source_type, "source_type"),
                "source_id": _clean_optional_query_value(source_id, "source_id"),
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # A cursor continues only the listing that returned it: the same caller, filters
        # and review scope. It is sealed because it names the page's last entry, which
        # the inbox access rule may hide from this caller.
        binding = {
            "subject": None if auth_context is None else auth_context.subject,
            "tenant": None if auth_context is None else auth_context.tenant,
            "filters": filters,
            "namespace": workflow.namespace,
            "labels": workflow.labels,
            "scope": workflow.access_scope.model_dump(mode="json"),
        }
        position = (
            None if cursor is None else inbox_cursor.open("pending-knowledge", cursor, binding)
        )
        try:
            result = await workflow.list_pending(
                **filters, cursor=position, limit=limit, max_bytes=max_bytes
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        after = None
        if (
            result.truncated
            and result.entries
            and (
                result.total_entries_known is None
                or result.total_entries_known > len(result.entries)
            )
        ):
            after = encode_knowledge_list_cursor(result.entries[-1].entry)
            if after == position:
                raise HTTPException(status_code=409, detail="Knowledge listing could not advance.")
        shown = await inbox_gate.reviewable(
            auth_context, workflow, [item.entry for item in result.entries]
        )
        page = await pending_rows(
            [item for item in result.entries if item.entry.id in shown],
            serialize=_serialize_knowledge_list_item,
            redact=cayu_app.redact_json,
            max_bytes=result.max_bytes,
            text=text,
            store=workflow.store,
            scope=workflow.access_scope,
        )
        entries, truncated = page.rows, result.truncated or page.truncated
        if page.cut_after is not None:
            after = encode_knowledge_list_cursor(page.cut_after)
        return {
            "entries": entries,
            "text_included": text,
            "next_cursor": (
                None if after is None else inbox_cursor.seal("pending-knowledge", after, binding)
            ),
            "truncated": truncated,
            "limit": result.limit,
            "max_bytes": result.max_bytes,
            # The store's count would include proposals the inbox access rule hides.
            "total_entries_known": (
                len(entries)
                if inbox_gate.applies(auth_context)
                else await listed_total(
                    workflow,
                    result.total_entries_known,
                    filters,
                    cursor=position,
                    listed=len(entries),
                )
            ),
        }

    @router.post(
        "/knowledge/{entry_id}/approve",
        response_model=ApiReviewedKnowledgeEntry,
    )
    async def approve_knowledge(
        entry_id: NonBlankString,
        body: KnowledgeReviewDecisionRequest | None = None,
        idempotency_key: Annotated[
            str | None,
            Header(alias="Idempotency-Key", min_length=1, max_length=256),
        ] = None,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        workflow = _knowledge_review_workflow()
        await _require_knowledge_access(auth_context, workflow, entry_id, keeping=True)
        operation_id = idempotency_key or f"server-knowledge-review-{uuid4().hex}"
        reviewer_identity, reviewer_annotations = _knowledge_reviewer_attribution(auth_context)
        await _refuse_keeping_own_proposal(workflow, entry_id, reviewer_identity)
        if body is not None and body.reason is not None:
            # Where the inbox's keep records its reason too.
            reviewer_annotations["reason"] = cayu_app.redact_json(body.reason)
        return await _apply_knowledge_review_action(
            lambda item_id: workflow.keep(
                item_id,
                operation_id=operation_id,
                reviewer_identity=reviewer_identity,
                reviewer_version=KNOWLEDGE_REVIEWER_VERSION,
                annotations=reviewer_annotations,
                expected_revision=None if body is None else body.expected_revision,
            ),
            entry_id,
            auth_context,
        )

    @router.post(
        "/knowledge/{entry_id}/reject",
        response_model=ApiReviewedKnowledgeEntry,
    )
    async def reject_knowledge(
        entry_id: NonBlankString,
        body: KnowledgeReviewDecisionRequest | None = None,
        idempotency_key: Annotated[
            str | None,
            Header(alias="Idempotency-Key", min_length=1, max_length=256),
        ] = None,
        auth_context: AuthContext | None = optional_auth_context,
    ):
        workflow = _knowledge_review_workflow()
        await _require_knowledge_access(auth_context, workflow, entry_id)
        reason = None if body is None else body.reason
        # The archived revision records the reviewer and the reason, as the inbox's drop
        # does, so a retry under the same key replays it.
        operation_id = idempotency_key or f"server-knowledge-drop-{uuid4().hex}"
        reviewer_identity, reviewer_annotations = _knowledge_reviewer_attribution(auth_context)

        async def drop(item_id: str) -> KnowledgeReviewRejection:
            return await drop_proposal(
                workflow,
                item_id,
                authorize=partial(inbox_gate.require_knowledge, auth_context),
                operation_id=operation_id,
                reviewer_identity=reviewer_identity,
                reason=cayu_app.redact_json(reason),
                annotations=reviewer_annotations,
                expected_revision=None if body is None else body.expected_revision,
            )

        return await _apply_knowledge_review_action(drop, entry_id, auth_context)

    register_kept_knowledge(
        bounded_control_plane_router,
        app=cayu_app,
        pending_router=router,
        protected=protected,
        heavy_read=heavy_read(),
        workflow=_knowledge_review_workflow,
        gate=inbox_gate,
        roles=role_policy if isinstance(role_policy, ControlPlaneRoles) else None,
        seal=inbox_cursor,
        optional_auth_context=optional_auth_context,
        serialize_item=_serialize_knowledge_list_item,
        serialize_detail=_serialize_knowledge_detail,
        serialize_chunk=_serialize_knowledge_chunk,
        parse_labels=_parse_knowledge_label_filters,
        parse_strings=_parse_knowledge_string_filters,
    )
    register_knowledge_addition(
        bounded_control_plane_router,
        app=cayu_app,
        protected=protected,
        workflow=_knowledge_review_workflow,
        gate=inbox_gate,
        optional_auth_context=optional_auth_context,
        serialize_entry=_serialize_knowledge_entry_base,
    )
    register_knowledge_routes(
        bounded_control_plane_router,
        app=cayu_app,
        protected=protected,
        workflow=_knowledge_review_workflow,
        gate=inbox_gate,
        optional_auth_context=optional_auth_context,
        control_plane_roles=role_policy if isinstance(role_policy, ControlPlaneRoles) else None,
    )

    register_inbox_routes(
        router,
        bounded_control_plane_router,
        cayu_app=cayu_app,
        session_store=cayu_app._runtime_session_store,
        knowledge_review_workflow=(
            _knowledge_review_workflow if knowledge_store is not None else None
        ),
        continuation_loop_policies=_continuation_loop_policies,
        optional_auth_context=optional_auth_context,
        inbox_gate=inbox_gate,
        inbox_cursor=inbox_cursor,
        control_plane_roles=role_policy if isinstance(role_policy, ControlPlaneRoles) else None,
        notice_store=getattr(cayu_app, "notice_store", None),
    )

    @router.get("/health", response_model=HealthResponse)
    async def health():
        return {"ok": True}

    router.include_router(bounded_control_plane_router)
    router.include_router(session_message_router)
    router.include_router(bounded_evaluation_promotion_router)
    router.include_router(bounded_captured_evaluation_router)
    router.include_router(bounded_evals_router)
    router.include_router(bounded_memory_report_router)
    return _bind_routes(router)
