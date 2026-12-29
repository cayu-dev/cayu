"""Public server API contract models."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal, cast

from pydantic import (
    UUID4,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from cayu._command_summary import EffectClass
from cayu._server_contract_version import SERVER_CONTRACT_VERSION
from cayu._time_buckets import TimeSeriesSpec, time_buckets
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    json_utf8_size_within_limit,
    require_durable_nonblank,
    require_unicode_scalar_text,
)
from cayu.approvals.actors import ResolutionActorSource
from cayu.approvals.revisions import ApprovalArgumentsRevision, ApprovalRevision
from cayu.approvals.tools import ApprovalContext
from cayu.budgets.aggregates import (
    MAX_USAGE_PRICING_TIER_BOUNDARIES,
    AggregateAccuracy,
    AggregateCount,
    UsageAggregateBreakdown,
    UsageAggregateTotals,
    UsageCostRollup,
    UsageSessionAggregateBreakdown,
    UsageSessionCostBreakdown,
    UsageTimeSeries,
)
from cayu.budgets.pricing import (
    CausalBudgetCostSummary,
    CostLineItem,
    PriceBook,
    SessionCostSummary,
)
from cayu.budgets.reported import ReportedCostPage
from cayu.budgets.run_limits import RunLimits
from cayu.budgets.usage import (
    AggregateUsageMetrics,
    CausalBudgetUsageSummary,
    SessionUsageSummary,
    UsageMetrics,
)
from cayu.budgets.usage_costs import (
    UsageDimensionCostBreakdown,
    UsageSessionOrder,
    UsageSessionRanking,
)
from cayu.configuration import MAX_STEPS
from cayu.deadlines import ExecutionDeadlineReport
from cayu.environments.lifecycle import EnvironmentLifecyclePolicy
from cayu.environments.snapshots import ExecutionSnapshotCapability, ExecutionSnapshotInspection
from cayu.evals.calibration import (
    EvalJudgeCalibrationDefinitionV1,
    EvalJudgeCalibrationDraftV1,
    EvalJudgeCalibrationReportV1,
)
from cayu.evals.capacity import EVAL_MAX_CONCURRENCY
from cayu.evals.corpus import (
    EVAL_CORPUS_MAX_ASSERTIONS_PER_CASE,
    EVAL_CORPUS_MAX_BYTES,
    EVAL_CORPUS_MAX_CASES,
    EVAL_CORPUS_MAX_DESCRIPTION_CHARS,
    EVAL_CORPUS_MAX_NAME_CHARS,
    EVAL_CORPUS_MAX_TIMEOUT_SECONDS,
    EVAL_CORPUS_MAX_TRIALS,
    JudgeProfileIdentityV1,
    PrivateJudgeReferenceV1,
    RunInputSpec,
    TrialRequestSpec,
)
from cayu.evals.execution import CorpusExecutionResult
from cayu.evals.execution_comparison import CorpusExecutionComparison
from cayu.evals.execution_profiles import EvalExecutionProfileV1
from cayu.evals.promotion import (
    CAPTURED_EVALUATION_CANDIDATE_MAX_BYTES,
    PROMOTION_CANDIDATE_MAX_BYTES,
    CapturedEvaluationCandidateV1,
    CapturedRunScoreV1,
    PromotionCandidateV1,
)
from cayu.evals.result_presentation import EvalResultPresentationV2, present_eval_result
from cayu.evals.results import CapturedEvaluationResultV1
from cayu.evals.scenario import EvalScenarioDocumentV2
from cayu.evals.scenario_authoring import EvalScenarioDraftV2
from cayu.evals.scenario_capture import ScenarioCaptureResultV2
from cayu.evals.scenario_preflight import (
    ScenarioArtifactMaterializationV2,
    ScenarioLaunchPreflightResultV2,
    ScenarioLaunchSettingsV2,
)
from cayu.evals.store import (
    EVAL_STORE_MAX_CLAIM_TARGETS,
    EvalAuthoredSuiteCatalogEntry,
    EvalBaselineMutationRecord,
    EvalBaselineRecord,
    EvalResultRecord,
    EvalRunCostBudget,
    EvalRunRecord,
    EvalRunStatus,
    EvalScenarioCatalogEntry,
    EvalTrialEvidenceLinkV1,
)
from cayu.evals.suite_authoring import (
    EvalSuiteAuthoringAssertionSpecV1,
    EvalSuiteDocument,
    EvalSuiteDraft,
    EvalSuiteSelectionV1,
)
from cayu.evals.trial_policy import EvalSuiteRunExposureV1
from cayu.events import EVENT_ID_MAX_CHARS
from cayu.knowledge.records import (
    MAX_KNOWLEDGE_BASIS_ITEMS,
    MAX_KNOWLEDGE_REVISION,
    _require_not_future,
)
from cayu.observability.timing import RuntimePhaseTiming
from cayu.releases import RELEASE_ID_MAX_CHARS
from cayu.runtime.build_provenance import RuntimeBuildProvenance
from cayu.runtime.system_diagnostics import (
    MAX_SYSTEM_ARTIFACT_STORE_REGISTRATIONS as MAX_SYSTEM_ARTIFACT_STORE_REGISTRATIONS,
)
from cayu.runtime.system_diagnostics import (
    MAX_SYSTEM_DEPLOYMENT_NAME_CHARS as MAX_SYSTEM_DEPLOYMENT_NAME_CHARS,
)
from cayu.runtime.system_diagnostics import (
    MAX_SYSTEM_PRICING_METADATA_CHARS as MAX_SYSTEM_PRICING_METADATA_CHARS,
)
from cayu.runtime.system_diagnostics import (
    ArtifactStoreDiagnostic as ArtifactStoreDiagnostic,
)
from cayu.runtime.system_diagnostics import (
    ArtifactStoreDiagnostics as ArtifactStoreDiagnostics,
)
from cayu.runtime.system_diagnostics import (
    CapabilityOperation as CapabilityOperation,
)
from cayu.runtime.system_diagnostics import (
    CapabilityUnavailableReason as CapabilityUnavailableReason,
)
from cayu.runtime.system_diagnostics import (
    ConfiguredStoreRole as ConfiguredStoreRole,
)
from cayu.runtime.system_diagnostics import (
    ControlPlaneCapabilities as ControlPlaneCapabilities,
)
from cayu.runtime.system_diagnostics import (
    ControlPlaneMutationCapabilities as ControlPlaneMutationCapabilities,
)
from cayu.runtime.system_diagnostics import (
    ControlPlaneSurfaceCapabilities as ControlPlaneSurfaceCapabilities,
)
from cayu.runtime.system_diagnostics import (
    EvalsOperationReadiness as EvalsOperationReadiness,
)
from cayu.runtime.system_diagnostics import (
    EvalsReadiness as EvalsReadiness,
)
from cayu.runtime.system_diagnostics import (
    EvalsReadinessReasonCode as EvalsReadinessReasonCode,
)
from cayu.runtime.system_diagnostics import (
    EvalsReadinessState as EvalsReadinessState,
)
from cayu.runtime.system_diagnostics import (
    OptionalSurfaceCapability as OptionalSurfaceCapability,
)
from cayu.runtime.system_diagnostics import (
    PricingCatalogDiagnostics as PricingCatalogDiagnostics,
)
from cayu.runtime.system_diagnostics import (
    ServerContractActor as ServerContractActor,
)
from cayu.runtime.system_diagnostics import (
    SystemAccessKind as SystemAccessKind,
)
from cayu.runtime.system_diagnostics import (
    SystemDeploymentDiagnostics as SystemDeploymentDiagnostics,
)
from cayu.runtime.system_diagnostics import (
    SystemDiagnosticsResponse as SystemDiagnosticsResponse,
)
from cayu.runtime.system_diagnostics import (
    SystemDiagnosticTextStatus as SystemDiagnosticTextStatus,
)
from cayu.runtime.system_diagnostics import (
    SystemVersionDiagnostics as SystemVersionDiagnostics,
)
from cayu.server.inbox import MergedKnowledgeNote
from cayu.server.sse import (
    SSE_ERROR_TEXT_MAX_BYTES,
    SSE_EVENT_DATA_MAX_BYTES,
    SSE_REPLAY_START_MARKER_FORMAT,
    SseErrorCode,
    SseErrorKind,
)
from cayu.session_metadata import MAX_SESSION_SUMMARY_LENGTH, MAX_SESSION_TITLE_LENGTH, SummaryTone
from cayu.sessions._environment_evidence import (
    AllocationDisposal,
    AllocationDisposalProof,
    CopyBackOutcome,
    Settlement,
)
from cayu.sessions._execution_profile_checkpoint import SessionExecutionProfiles
from cayu.sessions._rollup import SessionTiming
from cayu.sessions.execution import SessionExecutionState
from cayu.sessions.interactions import InteractionSummaryEvidence
from cayu.sessions.invocation import (
    InvocationOriginTrust,
    SessionExecutionSource,
    TaskExecutionSource,
)
from cayu.sessions.overview import SessionOverviewStatus, SessionStartSeries
from cayu.sessions.pending_action_contracts import DelegatedActionReference, PendingActionDecision
from cayu.sessions.queries import SessionAggregateFilter
from cayu.sessions.summaries import SessionOperationalSnapshot
from cayu.sessions.supervision_events import (
    SUPERVISION_EVENT_DEFAULT_LIMIT,
    SUPERVISION_EVENT_DEFAULT_RESULT_BYTES,
    SUPERVISION_EVENT_MAX_CURSOR_BYTES,
    SUPERVISION_EVENT_MAX_LIMIT,
    SUPERVISION_EVENT_MAX_RESULT_BYTES,
    SupervisionAttentionState,
    SupervisionEventKind,
    SupervisionEventOutcome,
    SupervisionGrantRole,
    SupervisionMessageOrigin,
)
from cayu.sessions.topology import (
    SESSION_TOPOLOGY_DEFAULT_CHILD_LIMIT,
    SESSION_TOPOLOGY_MAX_ANCESTOR_DEPTH,
    SESSION_TOPOLOGY_MAX_CHILD_LIMIT,
    SESSION_TOPOLOGY_MAX_CURSOR_BYTES,
    SESSION_TOPOLOGY_MAX_EXPANDED_PARENTS,
    SESSION_TOPOLOGY_MAX_IDENTIFIER_BYTES,
    SESSION_TOPOLOGY_MAX_NODES,
)
from cayu.sessions.usage import MAX_USAGE_ROLLUP_WINDOW
from cayu.tasks.queries import TaskAggregateFilter, TaskOperationalSnapshot, TaskStatusCounts
from cayu.tasks.records import TASK_ERROR_CODE_MAX_CHARS, TASK_ERROR_SUMMARY_MAX_CHARS
from cayu.tasks.scheduling import TaskScheduleEventType
from cayu.tasks.topology import (
    TASK_TOPOLOGY_DEFAULT_BRANCH_LIMIT,
    TASK_TOPOLOGY_MAX_BRANCH_LIMIT,
    TASK_TOPOLOGY_MAX_CURSOR_BYTES,
    TASK_TOPOLOGY_MAX_DISPLAY_TEXT_BYTES,
    TASK_TOPOLOGY_MAX_EXPANDED_PARENTS,
    TASK_TOPOLOGY_MAX_EXPANDED_SESSIONS,
    TASK_TOPOLOGY_MAX_IDENTIFIER_BYTES,
    TASK_TOPOLOGY_MAX_NODES,
    TaskTopologyTruncatedField,
)
from cayu.tool_inventory import ToolApproval, ToolSource

SERVER_API_PREFIX = "/api"
SSE_CONTENT_TYPE = "text/event-stream"
SSE_LAST_EVENT_ID_FORMAT = "session_id:cayu_event_<sequence>"
SESSION_FOLLOW_PATH = "/sessions/{session_id}/events/stream"
DEFAULT_REPLAY_IDLE_TIMEOUT_SECONDS = 300.0
DEFAULT_SESSION_FOLLOW_HEARTBEAT_SECONDS = 15.0
DEFAULT_SESSION_FOLLOW_MAX_STREAMS_PER_PRINCIPAL = 16
DEFAULT_SESSION_FOLLOW_MAX_STREAMS_PER_SESSION = 32
SESSION_FOLLOW_RETRY_AFTER_SECONDS = 5
SESSION_EVENTS_MAX_WAIT_SECONDS = 25.0
DEFAULT_SESSION_TOPOLOGY_RESULT_BYTES = 1024 * 1024
MAX_SESSION_TOPOLOGY_RESULT_BYTES = 4 * 1024 * 1024
MAX_SESSION_TOPOLOGY_REQUEST_BYTES = 256 * 1024
MAX_CONTROL_PLANE_METADATA_BYTES = 64 * 1024
MAX_CONTROL_PLANE_METADATA_MEMBERS = 1024
MAX_CONTROL_PLANE_METADATA_NESTING = 32
MAX_CONTROL_PLANE_REQUEST_BYTES = 1024 * 1024
# A prompt may use the whole request apart from a small JSON envelope.
MAX_CONTROL_PLANE_PROMPT_BYTES = MAX_CONTROL_PLANE_REQUEST_BYTES - 64 * 1024
MAX_EVALUATION_PROMOTION_REQUEST_BYTES = PROMOTION_CANDIDATE_MAX_BYTES + (64 * 1024)
MAX_CAPTURED_EVALUATION_REQUEST_BYTES = CAPTURED_EVALUATION_CANDIDATE_MAX_BYTES + (64 * 1024)
MAX_EVALS_REQUEST_BYTES = EVAL_CORPUS_MAX_BYTES + (64 * 1024)
MAX_EXECUTION_TOPOLOGY_EDGES = 1500
MAX_EVAL_TARGETS = EVAL_STORE_MAX_CLAIM_TARGETS
MAX_EVAL_TARGET_COMPONENT_CHARS = 256

SessionTopologyIdentifier = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=SESSION_TOPOLOGY_MAX_IDENTIFIER_BYTES,
    ),
]
SessionTopologyCursor = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=SESSION_TOPOLOGY_MAX_CURSOR_BYTES,
    ),
]
TaskTopologyIdentifier = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=TASK_TOPOLOGY_MAX_IDENTIFIER_BYTES,
    ),
]
TaskTopologyCursor = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=TASK_TOPOLOGY_MAX_CURSOR_BYTES,
    ),
]


class ApiBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthResponse(ApiBaseModel):
    ok: StrictBool


class OperationalSnapshotRequest(ApiBaseModel):
    session_filter: SessionAggregateFilter = Field(default_factory=SessionAggregateFilter)
    task_filter: TaskAggregateFilter = Field(default_factory=TaskAggregateFilter)
    include_tasks: StrictBool = True


class OperationalSnapshotResponse(ApiBaseModel):
    scope: Literal["configured_stores"]
    cross_store_atomic: Literal[False]
    sessions: SessionOperationalSnapshot
    task_snapshot_status: Literal[
        "available",
        "not_requested",
        "not_configured",
        "unsupported",
    ]
    tasks: TaskOperationalSnapshot | None

    @model_validator(mode="after")
    def validate_task_availability(self) -> OperationalSnapshotResponse:
        if self.task_snapshot_status == "available" and self.tasks is None:
            raise ValueError("Available task snapshots must include tasks.")
        if self.task_snapshot_status != "available" and self.tasks is not None:
            raise ValueError("Unavailable task snapshots cannot include tasks.")
        return self


MAX_USAGE_ROLLUP_PRICE_BOOK_BYTES = 2 * 1024 * 1024
MAX_USAGE_ROLLUP_PRICES = 500
MAX_USAGE_ROLLUP_PRICE_MATCH_RULES = 2000
MAX_USAGE_ROLLUP_RESOURCE_MAPPINGS = 1000
MAX_USAGE_ROLLUP_CONTEXT_REQUIREMENTS = 100
MAX_USAGE_ROLLUP_CONTEXT_SELECTOR_VALUES = 2000
MAX_USAGE_ROLLUP_PRICE_RESOLUTION_WORK = 500_000
MAX_USAGE_ROLLUP_REQUEST_BYTES = 3 * 1024 * 1024
MAX_USAGE_ROLLUP_RESULT_BYTES = 4 * 1024 * 1024
MAX_USAGE_ROLLUP_CURRENCY_BYTES = 64


class UsageRollupRequest(ApiBaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    start_at: datetime
    end_at: datetime
    series: TimeSeriesSpec | None = None
    session_filter: SessionAggregateFilter = Field(default_factory=SessionAggregateFilter)
    group_limit: StrictInt = Field(
        default=20,
        ge=1,
        le=100,
        description=(
            "Maximum returned groups, applied independently to provider, model, and billing "
            "identity breakdowns. Omitted groups are represented by an explicit remainder."
        ),
    )
    session_group_limit: StrictInt | None = Field(
        default=None,
        ge=1,
        le=100,
        description=(
            "Opt-in maximum number of per-session usage groups. Omitted matching sessions "
            "are represented by an exact aggregate remainder. When omitted, stores perform "
            "no per-session breakdown or session-aware pricing work."
        ),
    )
    session_order: UsageSessionOrder = "tokens"

    pricing_input_limit: StrictInt = Field(
        default=1000,
        ge=1,
        le=5000,
        description=(
            "Maximum canonical price-input groups, applied independently to the shared "
            "projection and, when session_group_limit is present, the session-aware "
            "projection."
        ),
    )
    pricing: PriceBook | None = Field(
        default=None,
        description=(
            "Optional bounded price book. The serialized value may contain at most "
            "2 MiB, 500 prices, 2,000 price match rules, 1,000 resource mappings, "
            "100 contextual requirements, and 2,000 contextual selector values. "
            "Each currency identity may contain at most 64 UTF-8 bytes. "
            "The price-input limit multiplied by the resolution candidates may not "
            "exceed 500,000."
        ),
    )

    @model_validator(mode="after")
    def require_session_limit_for_cost_order(self) -> UsageRollupRequest:
        if self.session_order == "cost" and self.session_group_limit is None:
            raise ValueError("Cost ordering requires session_group_limit.")
        return self

    @field_validator("pricing", mode="before")
    @classmethod
    def bound_raw_pricing(cls, value: object) -> object:
        if value is None or isinstance(value, PriceBook):
            return value
        if type(value) is not dict:
            return value
        raw_pricing = cast("dict[str, object]", value)
        if not json_utf8_size_within_limit(value, MAX_USAGE_ROLLUP_PRICE_BOOK_BYTES):
            raise ValueError(
                f"pricing cannot exceed {MAX_USAGE_ROLLUP_PRICE_BOOK_BYTES} JSON bytes."
            )
        prices = _bounded_raw_sequence(
            raw_pricing.get("prices"),
            field_name="pricing.prices",
            limit=MAX_USAGE_ROLLUP_PRICES,
        )
        _bounded_raw_sequence(
            raw_pricing.get("resource_mappings", ()),
            field_name="pricing.resource_mappings",
            limit=MAX_USAGE_ROLLUP_RESOURCE_MAPPINGS,
        )
        _bounded_raw_sequence(
            raw_pricing.get("contextual_pricing_requirements", ()),
            field_name="pricing.contextual_pricing_requirements",
            limit=MAX_USAGE_ROLLUP_CONTEXT_REQUIREMENTS,
        )
        match_rule_count = 0
        context_selector_value_count = 0
        for raw_price in prices:
            match_rule_count += 1
            if type(raw_price) is dict:
                price = cast("dict[str, object]", raw_price)
                match_rule_count += len(
                    _bounded_raw_sequence(
                        price.get("aliases", ()),
                        field_name="pricing.prices[].aliases",
                        limit=MAX_USAGE_ROLLUP_PRICE_MATCH_RULES,
                    )
                )
                match_rule_count += len(
                    _bounded_raw_sequence(
                        price.get("match_prefixes", ()),
                        field_name="pricing.prices[].match_prefixes",
                        limit=MAX_USAGE_ROLLUP_PRICE_MATCH_RULES,
                    )
                )
                raw_context = price.get("pricing_context")
                if type(raw_context) is dict:
                    raw_dimensions = cast("dict[str, object]", raw_context).get("dimensions")
                    if type(raw_dimensions) is dict:
                        for raw_values in cast("dict[object, object]", raw_dimensions).values():
                            context_selector_value_count += len(
                                _bounded_raw_sequence(
                                    raw_values,
                                    field_name=("pricing.prices[].pricing_context.dimensions[]"),
                                    limit=MAX_USAGE_ROLLUP_CONTEXT_SELECTOR_VALUES,
                                )
                            )
                            if (
                                context_selector_value_count
                                > MAX_USAGE_ROLLUP_CONTEXT_SELECTOR_VALUES
                            ):
                                raise ValueError(
                                    "pricing cannot contain more than "
                                    f"{MAX_USAGE_ROLLUP_CONTEXT_SELECTOR_VALUES} total "
                                    "contextual selector values."
                                )
            if match_rule_count > MAX_USAGE_ROLLUP_PRICE_MATCH_RULES:
                raise ValueError(
                    "pricing cannot contain more than "
                    f"{MAX_USAGE_ROLLUP_PRICE_MATCH_RULES} total match rules."
                )
        return value

    @field_validator("start_at", "end_at")
    @classmethod
    def normalize_window_timestamp(cls, value: datetime, info) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{info.field_name} must be timezone-aware.")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def bound_pricing_resolution_work(self) -> UsageRollupRequest:
        if self.start_at >= self.end_at:
            raise ValueError("Usage rollup start_at must be before end_at.")
        if self.end_at - self.start_at > MAX_USAGE_ROLLUP_WINDOW:
            raise ValueError(
                f"Usage rollup window cannot exceed {MAX_USAGE_ROLLUP_WINDOW.days} days."
            )
        if self.series is not None:
            time_buckets(self.start_at, self.end_at, self.series)
        if self.pricing is None:
            return self
        for price in self.pricing.prices:
            for schedule in price.schedules:
                currency = require_unicode_scalar_text(
                    schedule.pricing.currency,
                    "pricing currency",
                )
                if len(currency.encode("utf-8")) > MAX_USAGE_ROLLUP_CURRENCY_BYTES:
                    raise ValueError(
                        "pricing currencies cannot exceed "
                        f"{MAX_USAGE_ROLLUP_CURRENCY_BYTES} UTF-8 bytes."
                    )
        if not json_utf8_size_within_limit(
            self.pricing.model_dump(mode="json"),
            MAX_USAGE_ROLLUP_PRICE_BOOK_BYTES,
        ):
            raise ValueError(
                f"pricing cannot exceed {MAX_USAGE_ROLLUP_PRICE_BOOK_BYTES} JSON bytes."
            )
        if len(self.pricing.prices) > MAX_USAGE_ROLLUP_PRICES:
            raise ValueError(
                f"pricing.prices cannot contain more than {MAX_USAGE_ROLLUP_PRICES} items."
            )
        if len(self.pricing.resource_mappings) > MAX_USAGE_ROLLUP_RESOURCE_MAPPINGS:
            raise ValueError(
                "pricing.resource_mappings cannot contain more than "
                f"{MAX_USAGE_ROLLUP_RESOURCE_MAPPINGS} items."
            )
        if (
            len(self.pricing.contextual_pricing_requirements)
            > MAX_USAGE_ROLLUP_CONTEXT_REQUIREMENTS
        ):
            raise ValueError(
                "pricing.contextual_pricing_requirements cannot contain more than "
                f"{MAX_USAGE_ROLLUP_CONTEXT_REQUIREMENTS} items."
            )
        if len(self.pricing.input_token_tier_boundaries()) > MAX_USAGE_PRICING_TIER_BOUNDARIES:
            raise ValueError(
                "pricing cannot contain more than "
                f"{MAX_USAGE_PRICING_TIER_BOUNDARIES} distinct tier max_input_tokens values."
            )
        rule_counts = tuple(
            1 + len(price.aliases) + len(price.match_prefixes) for price in self.pricing.prices
        )
        match_rules = sum(rule_counts)
        if match_rules > MAX_USAGE_ROLLUP_PRICE_MATCH_RULES:
            raise ValueError(
                "pricing cannot contain more than "
                f"{MAX_USAGE_ROLLUP_PRICE_MATCH_RULES} total match rules."
            )
        context_selector_values = sum(
            len(values)
            for price in self.pricing.prices
            if price.pricing_context is not None
            for values in price.pricing_context.dimensions.values()
        )
        if context_selector_values > MAX_USAGE_ROLLUP_CONTEXT_SELECTOR_VALUES:
            raise ValueError(
                "pricing cannot contain more than "
                f"{MAX_USAGE_ROLLUP_CONTEXT_SELECTOR_VALUES} total contextual selector values."
            )
        match_work = sum(
            rule_count
            * (
                1
                + (
                    0
                    if price.pricing_context is None
                    else len(price.pricing_context.dimensions)
                    + sum(len(values) for values in price.pricing_context.dimensions.values())
                )
            )
            for price, rule_count in zip(self.pricing.prices, rule_counts, strict=True)
        )
        schedule_work = max(
            (
                len(price.schedules)
                + max(len(schedule.pricing.standard) for schedule in price.schedules)
                for price in self.pricing.prices
            ),
            default=0,
        )
        resolution_work = (
            1
            + match_work
            + len(self.pricing.resource_mappings)
            + len(self.pricing.contextual_pricing_requirements)
            + schedule_work
        )
        pricing_projection_count = 2 if self.session_group_limit is not None else 1
        if (
            self.pricing_input_limit * resolution_work * pricing_projection_count
            > MAX_USAGE_ROLLUP_PRICE_RESOLUTION_WORK
        ):
            raise ValueError(
                "pricing_input_limit, requested projections, and pricing candidates exceed the "
                f"{MAX_USAGE_ROLLUP_PRICE_RESOLUTION_WORK}-candidate resolution bound."
            )
        return self


def validate_usage_rollup_price_book(value: object) -> PriceBook:
    """Validate a default catalog against the usage endpoint's exact bounds."""

    validation_request = UsageRollupRequest.model_validate(
        {
            "start_at": datetime(2000, 1, 1, tzinfo=UTC),
            "end_at": datetime(2000, 1, 2, tzinfo=UTC),
            "pricing": value,
        }
    )
    if validation_request.pricing is None:
        raise ValueError("A default usage price book cannot be null.")
    return validation_request.pricing


def _bounded_raw_sequence(
    value: object,
    *,
    field_name: str,
    limit: int,
) -> Sequence[object]:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        if len(value) > limit:
            raise ValueError(f"{field_name} cannot contain more than {limit} items.")
        return value
    return ()


class UsageRollupResponse(ApiBaseModel):
    series: UsageTimeSeries | None = None
    reported_costs: ReportedCostPage | None = None
    scope: Literal["configured_session_store"]
    time_basis: Literal["event.timestamp"]
    session_filter_basis: Literal["current_session_attributes"]
    as_of: datetime
    start_at: datetime
    end_at: datetime
    accuracy: AggregateAccuracy
    matching_session_count: AggregateCount = Field(ge=0)
    active_session_count: AggregateCount = Field(ge=0)
    includes_active_sessions: StrictBool
    totals: UsageAggregateTotals
    provider_breakdown: UsageAggregateBreakdown
    model_breakdown: UsageAggregateBreakdown
    cost: UsageCostRollup | None
    session_breakdown: UsageSessionAggregateBreakdown | None = None
    session_ranking: UsageSessionRanking | None = None
    provider_cost_breakdown: UsageDimensionCostBreakdown | None = None
    model_cost_breakdown: UsageDimensionCostBreakdown | None = None
    session_cost_breakdown: UsageSessionCostBreakdown | None = None

    @model_validator(mode="after")
    def validate_session_breakdown_alignment(self) -> UsageRollupResponse:
        if self.session_cost_breakdown is None:
            return self
        if self.session_breakdown is None or self.cost is None:
            raise ValueError("Session costs require session usage and shared cost results.")
        usage_ids = tuple(group.session_id for group in self.session_breakdown.groups)
        cost_ids = tuple(group.session_id for group in self.session_cost_breakdown.groups)
        if cost_ids != usage_ids:
            raise ValueError("Session cost groups must match retained session usage groups.")
        for usage_group, cost_group in zip(
            self.session_breakdown.groups,
            self.session_cost_breakdown.groups,
            strict=True,
        ):
            represented_steps = (
                cost_group.cost.evaluated_model_steps + cost_group.cost.unevaluated_model_steps
            )
            if represented_steps != usage_group.totals.model_steps:
                raise ValueError("Session cost groups must account for session model steps.")
        usage_remainder_count = (
            None
            if self.session_breakdown.remainder is None
            else self.session_breakdown.remainder.group_count
        )
        cost_remainder_count = (
            None
            if self.session_cost_breakdown.remainder is None
            else self.session_cost_breakdown.remainder.group_count
        )
        if cost_remainder_count != usage_remainder_count:
            raise ValueError("Session cost remainder must match the session usage remainder.")
        if (
            self.session_breakdown.remainder is not None
            and self.session_cost_breakdown.remainder is not None
            and (
                self.session_cost_breakdown.remainder.cost.evaluated_model_steps
                + self.session_cost_breakdown.remainder.cost.unevaluated_model_steps
                != self.session_breakdown.remainder.totals.model_steps
            )
        ):
            raise ValueError("Session cost remainder must account for omitted model steps.")
        return self


class ApiErrorResponse(ApiBaseModel):
    detail: str


class RoleForbiddenDetail(ApiBaseModel):
    code: Literal["role_forbidden"] = "role_forbidden"
    message: Literal["Your role can't use this."] = "Your role can't use this."


class RoleForbiddenResponse(ApiBaseModel):
    detail: RoleForbiddenDetail


CheckpointCompatibilityReason = Literal[
    "invalid_root_checkpoint",
    "invalid_checkpoint_schema_version",
    "checkpoint_schema_version_too_new",
    "checkpoint_schema_version_too_old",
]


class CheckpointCompatibilityEvidence(ApiBaseModel):
    checkpoint_kind: Literal["root"]
    observed_version: StrictInt | None = Field(ge=1)
    reason: CheckpointCompatibilityReason
    recovery_disposition: Literal["cannot_migrate"]
    resumable_in_place: Literal[False]
    session_id: str
    supported_max_version: StrictInt = Field(ge=1)
    supported_min_version: StrictInt = Field(ge=1)


class CheckpointCompatibilityErrorResponse(ApiBaseModel):
    detail: CheckpointCompatibilityEvidence


AGGREGATE_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    501: {
        "description": "The configured store does not implement this aggregate read.",
        "model": ApiErrorResponse,
    }
}
USAGE_ROLLUP_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    **AGGREGATE_ENDPOINT_RESPONSES,
    409: {
        "description": ("A per-session identity cannot cross the configured redaction boundary."),
        "model": ApiErrorResponse,
    },
    413: {
        "description": "The usage-rollup request or serialized response exceeds its byte limit.",
        "model": ApiErrorResponse,
    },
    500: {
        "description": "The configured store returned an inconsistent usage projection.",
        "model": ApiErrorResponse,
    },
}


MAX_SUPERVISION_EVENTS_REQUEST_BYTES = 64 * 1024


class SupervisionEventsRequest(ApiBaseModel):
    """Half-open ``[start_at, end_at)`` window over settled supervision touches."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    start_at: datetime
    end_at: datetime
    session_filter: SessionAggregateFilter = Field(default_factory=SessionAggregateFilter)
    exclude_forked_sessions: StrictBool = False
    execution_profile_fingerprint: StrictStr | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    release_id: StrictStr | None = Field(
        default=None, min_length=1, max_length=RELEASE_ID_MAX_CHARS
    )
    kinds: tuple[SupervisionEventKind, ...] = ()
    actor_sources: tuple[ResolutionActorSource, ...] = ()
    limit: StrictInt = Field(
        default=SUPERVISION_EVENT_DEFAULT_LIMIT, ge=1, le=SUPERVISION_EVENT_MAX_LIMIT
    )
    max_bytes: StrictInt = Field(
        default=SUPERVISION_EVENT_DEFAULT_RESULT_BYTES,
        ge=1,
        le=SUPERVISION_EVENT_MAX_RESULT_BYTES,
    )
    cursor: StrictStr | None = Field(
        default=None, min_length=1, max_length=SUPERVISION_EVENT_MAX_CURSOR_BYTES
    )


class ApiSupervisionActor(ApiBaseModel):
    subject: str
    tenant: str | None = None
    source: ResolutionActorSource | None = None


class ApiSupervisionEvent(ApiBaseModel):
    """One settled supervision touch; linkage ids are event-scoped public aliases."""

    supervision_id: str
    kind: SupervisionEventKind
    outcome: SupervisionEventOutcome
    event_id: str
    session_id: str
    parent_session_id: str | None = None
    forked: bool
    agent_name: str | None = None
    environment_name: str | None = None
    tool_name: str | None = None
    execution_profile_fingerprint: str | None = None
    release_id: str | None = None
    release_snapshot_root: str | None = None
    model_step_id: str | None = None
    model_attempt_id: str | None = None
    tool_round_id: str | None = None
    tool_call_count: StrictInt = Field(ge=0)
    approval_id: str | None = None
    input_id: str | None = None
    queue_id: str | None = None
    interruption_request_id: str | None = None
    message_origin: SupervisionMessageOrigin | None = None
    actor: ApiSupervisionActor | None = None
    reason: str | None = None
    attention_id: str | None = Field(
        default=None,
        description=(
            "Human-attention identity of the request this touch settled; the same value "
            "pending-action reads report as attention_id. Never resolution authority."
        ),
    )
    attention_state: SupervisionAttentionState | None = None
    approval_revision: ApprovalRevision | None = Field(
        default=None,
        description="Application-declared proposed and approved revision digests.",
    )
    arguments_revision: ApprovalArgumentsRevision | None = Field(
        default=None,
        description=(
            "Runtime evidence of an approval with changed arguments: salted digests of "
            "both versions and the schema-declared top-level fields that changed."
        ),
    )
    authorization_grant_id: str | None = None
    authorization_grant_role: SupervisionGrantRole | None = None
    requested_at: datetime | None = None
    resolved_at: datetime
    usage: UsageMetrics | None = None


class SupervisionEventsResponse(ApiBaseModel):
    events: list[ApiSupervisionEvent]
    next_cursor: str
    has_more: bool


SUPERVISION_EVENTS_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    **AGGREGATE_ENDPOINT_RESPONSES,
    413: {
        "description": "The request, an evidence read, or the response exceeds its byte limit.",
        "model": ApiErrorResponse,
    },
}


class SseEventEnvelope(ApiBaseModel):
    """JSON payload in each runtime event SSE ``data:`` frame."""

    id: str = Field(max_length=EVENT_ID_MAX_CHARS)
    type: str
    session_id: str
    interaction_id: str | None
    agent_name: str | None
    environment_name: str | None = None
    workflow_name: str | None = None
    tool_name: str | None
    payload: dict[str, Any]
    timestamp: str


class SseErrorEnvelope(ApiBaseModel):
    """JSON payload in classified terminal SSE ``event: error`` frames."""

    type: Literal["stream.error"]
    kind: SseErrorKind
    code: SseErrorCode
    error: str
    error_type: str
    retryable: StrictBool
    session_id: str | None


def _sse_event_example() -> SseEventEnvelope:
    return SseEventEnvelope(
        id="event_123",
        type="session.started",
        session_id="session-123",
        interaction_id="interaction-123",
        agent_name="assistant",
        environment_name="production",
        workflow_name=None,
        tool_name=None,
        payload={"status": "running"},
        timestamp="2026-07-06T00:00:00+00:00",
    )


def _sse_error_example() -> SseErrorEnvelope:
    return SseErrorEnvelope(
        type="stream.error",
        kind="runtime",
        code="runtime_failed",
        error="Runtime stream failed.",
        error_type="RuntimeError",
        retryable=False,
        session_id="session-123",
    )


class SseFrameExamples(ApiBaseModel):
    event_data: SseEventEnvelope = Field(default_factory=_sse_event_example)
    error_data: SseErrorEnvelope = Field(default_factory=_sse_error_example)


class SseSessionFollowEndEnvelope(ApiBaseModel):
    """JSON payload in the final ``event: end`` frame of a session follow stream."""

    type: Literal["session.follow.end"]
    session_id: str
    status: Literal["pending", "running", "interrupting", "completed", "failed", "interrupted"]


def _session_follow_end_example() -> SseSessionFollowEndEnvelope:
    return SseSessionFollowEndEnvelope(
        type="session.follow.end",
        session_id="session-123",
        status="completed",
    )


class SessionFollowContract(ApiBaseModel):
    """Read-only SSE stream that follows one session's durable events.

    The stream never admits, re-runs, or acknowledges a mutation. It emits the
    same ``SseEventEnvelope`` frames as mutation streams, SSE comment heartbeats,
    and one final ``event: end`` frame after the session's terminal event.
    """

    method: Literal["GET"] = "GET"
    path_template: str = f"{SERVER_API_PREFIX}{SESSION_FOLLOW_PATH}"
    event_id_format: Literal["session_id:cayu_event_<sequence>"] = SSE_LAST_EVENT_ID_FORMAT
    start_query_param: Literal["after_sequence"] = "after_sequence"
    resume_header: Literal["Last-Event-ID"] = "Last-Event-ID"
    unknown_event_marker_behavior: Literal["reject"] = "reject"
    filter_query_params: tuple[
        Literal["event_type", "exclude_event_type", "interaction_id"], ...
    ] = ("event_type", "exclude_event_type", "interaction_id")
    event_data_schema: Literal["SseEventEnvelope"] = "SseEventEnvelope"
    heartbeat_interval_seconds: float = Field(
        default=DEFAULT_SESSION_FOLLOW_HEARTBEAT_SECONDS,
        gt=0,
        description="Seconds between SSE comment heartbeat lines that start with `:`.",
    )
    end_event_name: Literal["end"] = "end"
    end_data_schema: Literal["SseSessionFollowEndEnvelope"] = "SseSessionFollowEndEnvelope"
    terminal_behavior: Literal["end_after_terminal_event"] = "end_after_terminal_event"
    idle_timeout_seconds: float = Field(
        default=DEFAULT_REPLAY_IDLE_TIMEOUT_SECONDS,
        gt=0,
        description=(
            "Seconds a running session may produce no durable events before the "
            "stream sends a retryable `replay_idle_timeout` error and closes."
        ),
    )
    max_streams_per_principal: StrictInt = Field(
        default=DEFAULT_SESSION_FOLLOW_MAX_STREAMS_PER_PRINCIPAL,
        ge=1,
    )
    max_streams_per_session: StrictInt = Field(
        default=DEFAULT_SESSION_FOLLOW_MAX_STREAMS_PER_SESSION,
        ge=1,
    )
    limit_exceeded_status: Literal[429] = 429
    end_data_example: SseSessionFollowEndEnvelope = Field(
        default_factory=_session_follow_end_example
    )


class SseContract(ApiBaseModel):
    content_type: Literal["text/event-stream"] = SSE_CONTENT_TYPE
    event_id_format: Literal["session_id:cayu_event_<sequence>"] = SSE_LAST_EVENT_ID_FORMAT
    replay_header: Literal["Last-Event-ID"] = "Last-Event-ID"
    max_event_id_chars: StrictInt = Field(default=EVENT_ID_MAX_CHARS, ge=1)
    mutation_id_header: Literal["Cayu-Mutation-ID"] = "Cayu-Mutation-ID"
    mutation_acceptance_event_type: Literal["server.mutation.accepted"] = "server.mutation.accepted"
    replay_start_marker_format: Literal["session_id:"] = SSE_REPLAY_START_MARKER_FORMAT
    unknown_event_marker_behavior: Literal["reject"] = "reject"
    event_data_schema: Literal["SseEventEnvelope"] = "SseEventEnvelope"
    error_event_name: Literal["error"] = "error"
    error_data_schema: Literal["SseErrorEnvelope"] = "SseErrorEnvelope"
    max_event_data_bytes: StrictInt = Field(
        default=SSE_EVENT_DATA_MAX_BYTES,
        ge=1,
        description="Maximum UTF-8 bytes in one live SSE event data value.",
    )
    max_error_text_bytes: StrictInt = Field(
        default=SSE_ERROR_TEXT_MAX_BYTES,
        ge=1,
        description="Maximum UTF-8 bytes in the redacted error field.",
    )
    examples: SseFrameExamples = Field(default_factory=SseFrameExamples)
    session_follow: SessionFollowContract = Field(default_factory=SessionFollowContract)


BROWSER_CLIENT_VERSION = "1"
BROWSER_CLIENT_GUIDE_TOPIC = "app-ui"


class BrowserClientContract(ApiBaseModel):
    """Where to load the dependency-free browser client served with the API.

    ``module_url`` and ``types_url`` are ``None`` when the host did not serve
    the module, for example when it composed ``create_router`` itself or used
    an API path whose last segment is not ``api``.
    """

    module_url: str | None = None
    types_url: str | None = None
    version: Literal["1"] = BROWSER_CLIENT_VERSION
    guide_topic: Literal["app-ui"] = BROWSER_CLIENT_GUIDE_TOPIC


class ClientGenerationContract(ApiBaseModel):
    openapi_url: str | None = "/openapi.json"
    supported_targets: tuple[Literal["typescript", "python"], ...] = ("typescript", "python")
    source_of_truth: Literal["openapi"] = "openapi"


PromotionPortableId = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=128,
        pattern=r"^[a-z][a-z0-9._-]{0,127}$",
    ),
]

EvalRevision = Annotated[
    str,
    StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$", min_length=71, max_length=71),
]
EvalSha256Hex = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{64}$", min_length=64, max_length=64),
]
EvalServerIdentifier = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$",
    ),
]

_EVAL_EXECUTION_PROFILE_DIAGNOSTIC_COPY = {
    "not_resolved": (
        "The runtime execution profile has not been resolved.",
        "Refresh the target catalog to resolve current execution authority.",
    ),
    "application_identity_changed": (
        "The current application identity no longer matches this published eval target.",
        "Restart or republish the application before launching this target.",
    ),
    "runtime_authority_unavailable": (
        "The current runtime execution profile is unavailable.",
        "Restore the target's provider, model, environment, and runtime authority, then refresh.",
    ),
}


class EvalExecutionProfileDiagnostic(ApiBaseModel):
    """Stable public reason that an eval target cannot publish a current profile."""

    code: Literal[
        "not_resolved",
        "application_identity_changed",
        "runtime_authority_unavailable",
    ]
    message: StrictStr = Field(min_length=1, max_length=512)
    remediation: StrictStr = Field(min_length=1, max_length=512)

    @model_validator(mode="after")
    def validate_copy(self) -> EvalExecutionProfileDiagnostic:
        if (self.message, self.remediation) != _EVAL_EXECUTION_PROFILE_DIAGNOSTIC_COPY[self.code]:
            raise ValueError("Eval execution-profile diagnostic copy does not match its code.")
        return self

    @classmethod
    def for_code(
        cls,
        code: Literal[
            "not_resolved",
            "application_identity_changed",
            "runtime_authority_unavailable",
        ],
    ) -> EvalExecutionProfileDiagnostic:
        message, remediation = _EVAL_EXECUTION_PROFILE_DIAGNOSTIC_COPY[code]
        return cls(code=code, message=message, remediation=remediation)


class EvalJudgePrivateReferenceCatalogEntry(ApiBaseModel):
    """Safe identity of evaluator-only truth published for one exact judge."""

    judge_profile_key: PromotionPortableId
    judge_profile_revision: EvalRevision
    reference: PrivateJudgeReferenceV1

    @model_validator(mode="after")
    def validate_policy(self) -> EvalJudgePrivateReferenceCatalogEntry:
        if self.reference.kind != "private_reference":
            raise ValueError("Judge private-reference catalogs require private identities.")
        return self


class EvalJudgeProfileRouteCatalogEntry(ApiBaseModel):
    """Server-derived relationship between one judge and the candidate route."""

    judge_profile_key: PromotionPortableId
    judge_profile_revision: EvalRevision
    candidate_route_relation: Literal["independent_model", "same_model"]


class EvalTargetCatalogEntry(ApiBaseModel):
    """Bounded public identity for one server-owned eval execution target."""

    target_key: PromotionPortableId
    project_id: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_EVAL_TARGET_COMPONENT_CHARS,
    )
    agent_name: StrictStr = Field(
        min_length=1,
        max_length=MAX_EVAL_TARGET_COMPONENT_CHARS,
    )
    profile_id: PromotionPortableId
    label: StrictStr = Field(min_length=1, max_length=MAX_EVAL_TARGET_COMPONENT_CHARS * 2)
    source: Literal["generated", "explicit"]
    application_release_id: StrictStr = Field(
        min_length=1,
        max_length=MAX_EVAL_TARGET_COMPONENT_CHARS,
    )
    app_manifest_fingerprint: EvalSha256Hex
    max_trials: StrictInt = Field(ge=1, le=EVAL_CORPUS_MAX_TRIALS)
    max_concurrency: StrictInt = Field(ge=1, le=EVAL_MAX_CONCURRENCY)
    max_timeout_seconds: StrictInt = Field(ge=1, le=EVAL_CORPUS_MAX_TIMEOUT_SECONDS)
    max_steps: StrictInt | None = Field(ge=1, le=MAX_STEPS)
    cost_budget_available: StrictBool
    cost_budget_currencies: tuple[StrictStr, ...] = Field(max_length=32)
    judge_profiles: tuple[JudgeProfileIdentityV1, ...] = Field(default=(), max_length=32)
    judge_profile_routes: tuple[EvalJudgeProfileRouteCatalogEntry, ...] = Field(
        default=(),
        max_length=32,
    )
    judge_private_references: tuple[EvalJudgePrivateReferenceCatalogEntry, ...] = Field(
        default=(),
        max_length=8_192,
    )
    execution_profile_ready: StrictBool
    execution_profile: EvalExecutionProfileV1 | None
    execution_profile_diagnostics: tuple[EvalExecutionProfileDiagnostic, ...] = Field(max_length=4)

    @field_validator(
        "project_id",
        "agent_name",
        "label",
        "application_release_id",
    )
    @classmethod
    def validate_identity_text(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        if value != value.strip():
            raise ValueError(f"{info.field_name} must not have surrounding whitespace.")
        return require_unicode_scalar_text(value, info.field_name)

    @field_validator("cost_budget_currencies")
    @classmethod
    def validate_cost_budget_currencies(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        validated = tuple(
            require_unicode_scalar_text(currency, "cost_budget_currencies").upper()
            for currency in value
        )
        if any(
            not currency
            or len(currency) > 16
            or any(
                character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for character in currency
            )
            for currency in validated
        ):
            raise ValueError("Cost-budget currencies must use portable uppercase identifiers.")
        if validated != tuple(sorted(set(validated))):
            raise ValueError("Cost-budget currencies must be unique and sorted.")
        return validated

    @field_validator("judge_profiles")
    @classmethod
    def validate_judge_profiles(
        cls,
        value: tuple[JudgeProfileIdentityV1, ...],
    ) -> tuple[JudgeProfileIdentityV1, ...]:
        keys = tuple(profile.key for profile in value)
        if keys != tuple(sorted(set(keys))):
            raise ValueError("Judge profiles must be unique and sorted by key.")
        return value

    @field_validator("judge_profile_routes")
    @classmethod
    def validate_judge_profile_routes(
        cls,
        value: tuple[EvalJudgeProfileRouteCatalogEntry, ...],
    ) -> tuple[EvalJudgeProfileRouteCatalogEntry, ...]:
        identities = tuple((item.judge_profile_key, item.judge_profile_revision) for item in value)
        if identities != tuple(sorted(set(identities))):
            raise ValueError("Judge profile routes must be unique and canonically sorted.")
        return value

    @field_validator("judge_private_references")
    @classmethod
    def validate_judge_private_references(
        cls,
        value: tuple[EvalJudgePrivateReferenceCatalogEntry, ...],
    ) -> tuple[EvalJudgePrivateReferenceCatalogEntry, ...]:
        identities = tuple(
            (item.judge_profile_key, item.reference.key, item.reference.revision) for item in value
        )
        if identities != tuple(sorted(set(identities))):
            raise ValueError("Judge private references must be unique and canonically sorted.")
        return value

    @model_validator(mode="after")
    def validate_judge_reference_profiles(self) -> EvalTargetCatalogEntry:
        profiles = {(item.key, item.revision) for item in self.judge_profiles}
        route_profiles = {
            (item.judge_profile_key, item.judge_profile_revision)
            for item in self.judge_profile_routes
        }
        if route_profiles != profiles:
            raise ValueError("Every judge profile requires one exact candidate-route relation.")
        if any(
            (item.judge_profile_key, item.judge_profile_revision) not in profiles
            for item in self.judge_private_references
        ):
            raise ValueError("Judge private references require their exact published profile.")
        return self

    @model_validator(mode="after")
    def validate_cost_budget_availability(self) -> EvalTargetCatalogEntry:
        if self.cost_budget_available != bool(self.cost_budget_currencies):
            raise ValueError("Cost-budget availability contradicts its compatible currencies.")
        return self

    @model_validator(mode="after")
    def validate_source(self) -> EvalTargetCatalogEntry:
        if self.source == "generated" and self.project_id is None:
            raise ValueError("Generated eval targets require project identity.")
        if self.source == "explicit" and self.project_id is not None:
            raise ValueError("Explicit eval targets do not claim generated project identity.")
        return self

    @model_validator(mode="after")
    def validate_execution_profile_readiness(self) -> EvalTargetCatalogEntry:
        if self.execution_profile_ready != (self.execution_profile is not None):
            raise ValueError("Eval execution-profile readiness contradicts its snapshot.")
        if self.execution_profile_ready == bool(self.execution_profile_diagnostics):
            raise ValueError("Eval execution-profile readiness contradicts its diagnostics.")
        if self.execution_profile is not None and (
            self.execution_profile.profile_id != self.profile_id
            or self.execution_profile.target_key != self.target_key
            or self.execution_profile.application_release_id != self.application_release_id
            or self.execution_profile.app_manifest_fingerprint != self.app_manifest_fingerprint
            or self.execution_profile.ceilings.max_trials != self.max_trials
            or self.execution_profile.ceilings.max_concurrency != self.max_concurrency
            or self.execution_profile.ceilings.max_timeout_seconds != self.max_timeout_seconds
            or self.execution_profile.ceilings.max_steps != self.max_steps
        ):
            raise ValueError(
                "Eval execution-profile snapshot contradicts its target catalog entry."
            )
        return self


class EvalTargetCatalogResponse(ApiBaseModel):
    """Complete bounded registry projection for target selection."""

    items: tuple[EvalTargetCatalogEntry, ...] = Field(
        min_length=1,
        max_length=MAX_EVAL_TARGETS,
    )
    default_target_key: PromotionPortableId

    @model_validator(mode="after")
    def validate_registry_projection(self) -> EvalTargetCatalogResponse:
        keys = tuple(item.target_key for item in self.items)
        if len(keys) != len(set(keys)):
            raise ValueError("Eval target catalog keys must be unique.")
        if self.default_target_key not in keys:
            raise ValueError("The default eval target must be present in the catalog.")
        return self


class EvalRunCreateRequest(ApiBaseModel):
    """Authority-free request to execute one stored suite on the attached target."""

    corpus_revision: EvalRevision
    suite_id: PromotionPortableId
    expected_execution_profile_revision: EvalRevision
    max_concurrency: StrictInt = Field(default=1, ge=1, le=EVAL_MAX_CONCURRENCY)
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    cost_budget: EvalRunCostBudget | None = None

    @field_validator("limits", mode="before")
    @classmethod
    def require_run_scoped_limits(cls, value: object) -> object:
        if isinstance(value, RunLimits) and value.scope != "run":
            raise ValueError("Eval execution limits must use run scope.")
        if isinstance(value, Mapping):
            scope = cast("Mapping[str, object]", value).get("scope", "run")
            if scope != "run":
                raise ValueError("Eval execution limits must use run scope.")
        return value


class EvalComparisonRequest(ApiBaseModel):
    baseline_run_id: EvalServerIdentifier
    current_run_id: EvalServerIdentifier


class EvalComparisonResponse(ApiBaseModel):
    baseline: EvalRunRecord
    current: EvalRunRecord
    comparison: CorpusExecutionComparison

    @model_validator(mode="after")
    def validate_terminal_runs(self) -> EvalComparisonResponse:
        if self.baseline.status is not EvalRunStatus.COMPLETED:
            raise ValueError("Eval comparison baseline must have a completed result.")
        if self.current.status is not EvalRunStatus.COMPLETED:
            raise ValueError("Eval comparison current run must have a completed result.")
        baseline_summary = self.baseline.result
        current_summary = self.current.result
        if baseline_summary is None or current_summary is None:
            raise ValueError("Eval comparison runs must retain result summaries.")
        if (
            self.comparison.baseline.result_revision != baseline_summary.revision
            or self.comparison.baseline.status != baseline_summary.status
            or self.comparison.baseline.score != baseline_summary.score
        ):
            raise ValueError("Eval comparison baseline does not match its run record.")
        if (
            self.comparison.current.result_revision != current_summary.revision
            or self.comparison.current.status != current_summary.status
            or self.comparison.current.score != current_summary.score
        ):
            raise ValueError("Eval comparison current result does not match its run record.")
        return self


class EvalResultComparisonRequest(ApiBaseModel):
    """Compare two immutable captured or fresh results by content revision."""

    baseline_result_revision: EvalRevision
    current_result_revision: EvalRevision
    score_tolerance: StrictFloat = Field(default=0.0, ge=0.0, le=1.0)


class EvalResultComparisonResponse(ApiBaseModel):
    """Shared comparison projection with origin-neutral catalog identities."""

    baseline: EvalResultRecord
    current: EvalResultRecord
    comparison: CorpusExecutionComparison

    @model_validator(mode="after")
    def validate_result_records(self) -> EvalResultComparisonResponse:
        for label, record, summary in (
            ("Baseline", self.baseline, self.comparison.baseline),
            ("Current", self.current, self.comparison.current),
        ):
            if (
                summary.result_revision != record.revision
                or summary.status != record.status
                or summary.score != record.score
                or summary.target_key != record.target.target_key
                or summary.application_release_id != record.target.application_release_id
                or summary.app_manifest_fingerprint != record.target.app_manifest_fingerprint
                or summary.corpus_revision != record.corpus_revision
                or summary.suite_id != record.suite_id
                or summary.suite_revision != record.suite_revision
            ):
                raise ValueError(f"{label} comparison summary does not match its result record.")
        return self


class EvalResultResponse(ApiBaseModel):
    run: EvalRunRecord
    result: CorpusExecutionResult
    presentation: EvalResultPresentationV2
    baseline: EvalBaselineRecord | None = None
    trial_evidence_links: tuple[EvalTrialEvidenceLinkV1, ...] = Field(
        default=(), max_length=100_000
    )

    @model_validator(mode="after")
    def validate_run_result(self) -> EvalResultResponse:
        if self.run.status is not EvalRunStatus.COMPLETED or self.run.result is None:
            raise ValueError("Eval result response requires a completed run.")
        spec = self.run.spec
        published = self.result.run
        slots = {
            (case.case_id, trial.trial_number): trial.source_trial_revision
            for case in published.cases
            for trial in case.trials
        }
        seen = set()
        for link in self.trial_evidence_links:
            key = (link.case_id, link.trial_number)
            if key in seen or slots.get(key) != link.source_trial_revision:
                raise ValueError("Private trial evidence link does not match its published result.")
            seen.add(key)
        if (
            spec.corpus_revision != published.corpus_revision
            or spec.target_key != published.target_key
            or spec.suite_id != published.suite_id
            or spec.suite_revision != published.suite_revision
        ):
            raise ValueError("Eval result response does not match its run specification.")
        summary = self.run.result
        if (
            summary.revision != self.result.revision
            or summary.status != published.status
            or summary.score != published.score
            or summary.duration_ms != published.duration_ms
        ):
            raise ValueError("Eval result response does not match its run summary.")
        if self.baseline is not None and (
            self.baseline.key.target_key != spec.target_key
            or self.baseline.key.corpus_revision != spec.corpus_revision
            or self.baseline.key.suite_id != spec.suite_id
        ):
            raise ValueError("Eval result baseline does not match its run specification.")
        if self.presentation != present_eval_result(self.result):
            raise ValueError("Eval result presentation does not match its immutable result.")
        return self


EVALS_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"description": "The request is incompatible with the attached eval target."},
    404: {"description": "The requested eval resource does not exist."},
    409: {"description": "The requested eval lifecycle transition is not currently valid."},
    413: {"description": "The request or bounded store result exceeds its byte limit."},
    422: {"description": "The request is invalid or contains unsafe public data."},
}


class EvaluationPromotionSuiteDraft(ApiBaseModel):
    """Complete authority-free suite fields editable in one preview."""

    id: PromotionPortableId
    name: StrictStr = Field(min_length=1, max_length=EVAL_CORPUS_MAX_NAME_CHARS)
    description: StrictStr | None = Field(
        default=None, min_length=1, max_length=EVAL_CORPUS_MAX_DESCRIPTION_CHARS
    )
    trial_request: TrialRequestSpec


class EvaluationPromotionCaseDraft(ApiBaseModel):
    """Complete authority-free case fields editable in one preview."""

    id: PromotionPortableId
    suite_id: PromotionPortableId
    name: StrictStr = Field(min_length=1, max_length=EVAL_CORPUS_MAX_NAME_CHARS)
    description: StrictStr | None = Field(
        default=None, min_length=1, max_length=EVAL_CORPUS_MAX_DESCRIPTION_CHARS
    )
    input: RunInputSpec
    assertions: tuple[EvalSuiteAuthoringAssertionSpecV1, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_ASSERTIONS_PER_CASE,
    )


class EvaluationPromotionDraft(ApiBaseModel):
    """Complete editable projection bound to one server-owned promotion baseline."""

    expected_baseline_revision: StrictStr = Field(min_length=71, max_length=71)
    suite: EvaluationPromotionSuiteDraft
    case: EvaluationPromotionCaseDraft


class EvaluationPromotionPreviewRequest(ApiBaseModel):
    draft: EvaluationPromotionDraft | None = None


class EvaluationPromotionPreviewResponse(ApiBaseModel):
    baseline_revision: StrictStr = Field(min_length=71, max_length=71)
    candidate: PromotionCandidateV1
    captured_score: CapturedRunScoreV1


class EvaluationPromotionExportRequest(ApiBaseModel):
    expected_candidate_revision: StrictStr = Field(min_length=71, max_length=71)
    candidate: PromotionCandidateV1

    @field_validator("candidate", mode="before")
    @classmethod
    def validate_json_candidate(cls, value: object) -> PromotionCandidateV1 | object:
        if type(value) is PromotionCandidateV1:
            return value
        if isinstance(value, Mapping):
            return PromotionCandidateV1.model_validate_json(
                json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            )
        return value


EVALUATION_PROMOTION_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"description": "The submitted candidate contains unsafe or inconsistent editable data."},
    404: {"description": "The requested source session does not exist."},
    409: {"description": "The source is ineligible, changed, or no longer matches the preview."},
    413: {"description": "The encoded promotion request or bounded evidence exceeds its limit."},
}


class CapturedEvaluationSuiteDraft(ApiBaseModel):
    """Operator-editable suite identity for one captured evaluation."""

    id: PromotionPortableId
    name: StrictStr = Field(min_length=1, max_length=EVAL_CORPUS_MAX_NAME_CHARS)
    description: StrictStr | None = Field(
        default=None, min_length=1, max_length=EVAL_CORPUS_MAX_DESCRIPTION_CHARS
    )


class CapturedEvaluationCaseDraft(ApiBaseModel):
    """Operator-editable expectation set without runnable input."""

    id: PromotionPortableId
    suite_id: PromotionPortableId
    name: StrictStr = Field(min_length=1, max_length=EVAL_CORPUS_MAX_NAME_CHARS)
    description: StrictStr | None = Field(
        default=None, min_length=1, max_length=EVAL_CORPUS_MAX_DESCRIPTION_CHARS
    )
    assertions: tuple[EvalSuiteAuthoringAssertionSpecV1, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_ASSERTIONS_PER_CASE,
    )


class CapturedEvaluationDraft(ApiBaseModel):
    """Editable fields bound to one server-owned captured-evidence baseline."""

    expected_baseline_revision: EvalRevision
    suite: CapturedEvaluationSuiteDraft
    case: CapturedEvaluationCaseDraft


class CapturedEvaluationPreviewRequest(ApiBaseModel):
    draft: CapturedEvaluationDraft | None = None


class CapturedEvaluationConversion(ApiBaseModel):
    """Independent corpus-v2 conversion availability for this source session."""

    available: StrictBool
    reason_code: StrictStr | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def validate_availability(self) -> CapturedEvaluationConversion:
        if self.available == (self.reason_code is not None):
            raise ValueError("Runnable conversion availability contradicts its reason code.")
        return self


class CapturedEvaluationPreviewResponse(ApiBaseModel):
    baseline_revision: EvalRevision
    candidate: CapturedEvaluationCandidateV1
    captured_score: CapturedRunScoreV1
    runnable_conversion: CapturedEvaluationConversion
    scenario_conversion: ScenarioCaptureResultV2


class CapturedEvaluationSaveRequest(ApiBaseModel):
    expected_candidate_revision: EvalRevision
    candidate: CapturedEvaluationCandidateV1

    @field_validator("candidate", mode="before")
    @classmethod
    def validate_json_candidate(cls, value: object) -> CapturedEvaluationCandidateV1 | object:
        if type(value) is CapturedEvaluationCandidateV1:
            return value
        if isinstance(value, Mapping):
            return CapturedEvaluationCandidateV1.model_validate_json(
                json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            )
        return value


class CapturedEvaluationSaveResponse(ApiBaseModel):
    record: EvalResultRecord
    result: CapturedEvaluationResultV1


class CapturedEvaluationLaunchRequest(CapturedEvaluationSaveRequest):
    """Reviewed captured contract plus bounded fresh-execution settings."""

    trial_request: TrialRequestSpec = Field(default_factory=TrialRequestSpec)
    expected_execution_profile_revision: EvalRevision
    max_concurrency: StrictInt = Field(default=1, ge=1, le=EVAL_MAX_CONCURRENCY)
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    cost_budget: EvalRunCostBudget | None = None

    @field_validator("limits", mode="before")
    @classmethod
    def require_run_scoped_limits(cls, value: object) -> object:
        return EvalRunCreateRequest.require_run_scoped_limits(value)


class CapturedEvaluationLaunchResponse(ApiBaseModel):
    captured: CapturedEvaluationSaveResponse
    run: EvalRunRecord


class CapturedEvaluationExportRequest(CapturedEvaluationSaveRequest):
    pass


def _eval_scenario_json_input(value: object) -> EvalScenarioDocumentV2 | object:
    if type(value) is EvalScenarioDocumentV2:
        return value
    if isinstance(value, Mapping):
        return EvalScenarioDocumentV2.model_validate_json(
            json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        )
    return value


class EvalScenarioPreviewRequest(ApiBaseModel):
    """Authority-free editor material plus current launch selections."""

    draft: EvalScenarioDraftV2
    settings: ScenarioLaunchSettingsV2 = Field(default_factory=ScenarioLaunchSettingsV2)


class EvalScenarioPreviewResponse(ApiBaseModel):
    scenario: EvalScenarioDocumentV2
    preflight: ScenarioLaunchPreflightResultV2
    execution_profile_revision: EvalRevision | None = None

    @model_validator(mode="after")
    def validate_profile_readiness(self) -> EvalScenarioPreviewResponse:
        if self.preflight.ready != (self.execution_profile_revision is not None):
            raise ValueError("Scenario readiness contradicts its execution-profile revision.")
        return self


class EvalScenarioSaveRequest(ApiBaseModel):
    """One reviewed immutable revision; settings affect only returned preflight."""

    expected_scenario_revision: EvalRevision
    scenario: EvalScenarioDocumentV2
    settings: ScenarioLaunchSettingsV2 = Field(default_factory=ScenarioLaunchSettingsV2)

    @field_validator("scenario", mode="before")
    @classmethod
    def validate_json_scenario(cls, value: object) -> EvalScenarioDocumentV2 | object:
        return _eval_scenario_json_input(value)


class EvalScenarioSaveResponse(ApiBaseModel):
    entry: EvalScenarioCatalogEntry
    scenario: EvalScenarioDocumentV2
    preflight: ScenarioLaunchPreflightResultV2
    execution_profile_revision: EvalRevision | None = None

    @model_validator(mode="after")
    def validate_profile_readiness(self) -> EvalScenarioSaveResponse:
        if self.preflight.ready != (self.execution_profile_revision is not None):
            raise ValueError("Saved scenario readiness contradicts its execution profile.")
        return self


class EvalSuiteAuthoringDiagnostic(ApiBaseModel):
    code: Literal[
        "target_unavailable",
        "judge_profile_unavailable",
        "judge_profile_changed",
        "judge_evidence_not_allowed",
        "judge_reference_unavailable",
        "same_model_forbidden",
        "unsafe_public_material",
        "scenario_store_unavailable",
        "scenario_unavailable",
        "scenario_id_mismatch",
        "scenario_target_mismatch",
        "scenario_source_mismatch",
    ]
    case_id: StrictStr | None = None
    message: StrictStr


class EvalSuitePreviewRequest(ApiBaseModel):
    """Authority-free editor material; preview never persists or executes it."""

    draft: EvalSuiteDraft


class EvalSuitePreviewResponse(ApiBaseModel):
    suite: EvalSuiteDocument
    full_selection: EvalSuiteSelectionV1
    ready: StrictBool
    diagnostics: tuple[EvalSuiteAuthoringDiagnostic, ...] = ()


class EvalSuiteSaveRequest(ApiBaseModel):
    """One reviewed canonical suite revision guarded by optimistic identity."""

    expected_suite_revision: EvalRevision
    suite: EvalSuiteDocument
    parent_suite_revision: EvalRevision | None = None


class EvalSuiteSaveResponse(ApiBaseModel):
    entry: EvalAuthoredSuiteCatalogEntry
    suite: EvalSuiteDocument
    full_selection: EvalSuiteSelectionV1


class EvalJudgeCalibrationDiagnostic(ApiBaseModel):
    code: Literal[
        "target_unavailable",
        "judge_profile_unavailable",
        "judge_profile_changed",
        "same_model_forbidden",
        "reference_unavailable",
        "evidence_not_allowed",
        "unsafe_public_material",
        "invalid_contract",
    ]
    message: StrictStr = Field(min_length=1, max_length=2_048)


class EvalJudgeCalibrationPreviewRequest(ApiBaseModel):
    """Authority-free fixed evidence and human labels; preview never executes."""

    draft: EvalJudgeCalibrationDraftV1


class EvalJudgeCalibrationWorkPreview(ApiBaseModel):
    judge_calls: StrictInt = Field(ge=1, le=10)
    max_input_tokens: StrictInt = Field(ge=1)
    max_output_tokens: StrictInt = Field(ge=1)
    max_total_tokens: StrictInt = Field(ge=1)
    max_estimated_cost: StrictStr | None = None
    cost_currency: StrictStr | None = None

    @model_validator(mode="after")
    def validate_cost(self) -> EvalJudgeCalibrationWorkPreview:
        if (self.max_estimated_cost is None) != (self.cost_currency is None):
            raise ValueError("Calibration cost preview requires complete priced identity.")
        return self


class EvalJudgeCalibrationPreviewResponse(ApiBaseModel):
    definition: EvalJudgeCalibrationDefinitionV1
    ready: StrictBool
    diagnostics: tuple[EvalJudgeCalibrationDiagnostic, ...] = Field(default=(), max_length=16)
    judge_profile: JudgeProfileIdentityV1 | None = None
    candidate_route_relation: Literal["independent_model", "same_model"] | None = None
    work: EvalJudgeCalibrationWorkPreview | None = None

    @model_validator(mode="after")
    def validate_readiness(self) -> EvalJudgeCalibrationPreviewResponse:
        material = (
            self.judge_profile,
            self.candidate_route_relation,
            self.work,
        )
        if self.ready != all(item is not None for item in material):
            raise ValueError("Calibration readiness contradicts its authority preview.")
        if self.ready == bool(self.diagnostics):
            raise ValueError("Calibration readiness contradicts its diagnostics.")
        return self


class EvalJudgeCalibrationRunRequest(ApiBaseModel):
    """One reviewed immutable definition guarded by exact preview identity."""

    run_id: PromotionPortableId
    expected_definition_revision: EvalRevision
    definition: EvalJudgeCalibrationDefinitionV1


class EvalJudgeCalibrationRunResponse(ApiBaseModel):
    report: EvalJudgeCalibrationReportV1


class EvalAuthoredSuiteRunSelectionRequest(ApiBaseModel):
    """Select all or an explicit non-empty subset of one stored suite revision."""

    case_ids: tuple[PromotionPortableId, ...] | None = Field(
        default=None,
        min_length=1,
        max_length=EVAL_CORPUS_MAX_CASES,
    )
    cost_budget: EvalRunCostBudget | None = None

    @field_validator("case_ids")
    @classmethod
    def validate_case_ids(
        cls,
        value: tuple[str, ...] | None,
    ) -> tuple[str, ...] | None:
        if value is None:
            return None
        if len(value) != len(set(value)):
            raise ValueError("Authored suite launch case IDs must be unique.")
        return value


class EvalAuthoredSuiteLaunchDiagnostic(ApiBaseModel):
    code: Literal[
        "trial_policy_exceeds_execution_profile",
        "execution_profile_unavailable",
        "execution_profile_changed",
        "tool_argument_evidence_unavailable",
        "tool_result_evidence_unavailable",
        "artifact_text_evidence_unavailable",
        "simple_launch_not_ready",
        "scenario_execution_unavailable",
        "trial_checkpointing_unavailable",
        "scenario_launch_not_ready",
        "work_exposure_unavailable",
    ]
    case_id: PromotionPortableId | None = None
    message: StrictStr = Field(min_length=1, max_length=2_048)


class EvalAuthoredSuiteLaunchPlanItem(ApiBaseModel):
    kind: Literal["simple_input", "scenario"]
    case_ids: tuple[PromotionPortableId, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_CASES,
    )
    scenario_revision: EvalRevision | None = None
    execution_profile_revision: EvalRevision | None = None

    @model_validator(mode="after")
    def validate_plan_item(self) -> EvalAuthoredSuiteLaunchPlanItem:
        if self.case_ids != tuple(sorted(set(self.case_ids))):
            raise ValueError("Authored suite launch plan case IDs must be unique and sorted.")
        if (self.kind == "scenario") != (self.scenario_revision is not None):
            raise ValueError("Only authored scenario launch items require a scenario revision.")
        if self.kind == "scenario" and len(self.case_ids) != 1:
            raise ValueError("Each authored scenario launch item must identify exactly one case.")
        return self


class EvalAuthoredSuiteRunPreviewResponse(ApiBaseModel):
    selection: EvalSuiteSelectionV1
    ready: StrictBool
    launches: tuple[EvalAuthoredSuiteLaunchPlanItem, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_CASES,
    )
    diagnostics: tuple[EvalAuthoredSuiteLaunchDiagnostic, ...] = Field(
        default_factory=tuple,
        max_length=EVAL_CORPUS_MAX_CASES + 1,
    )
    exposure: EvalSuiteRunExposureV1 | None = None

    @model_validator(mode="after")
    def validate_readiness(self) -> EvalAuthoredSuiteRunPreviewResponse:
        if self.ready == bool(self.diagnostics):
            raise ValueError("Authored suite launch readiness contradicts its diagnostics.")
        planned = tuple(case_id for item in self.launches for case_id in item.case_ids)
        selected = tuple(item.id for item in self.selection.cases)
        if tuple(sorted(planned)) != selected or len(planned) != len(set(planned)):
            raise ValueError("Authored suite launch plan does not match its immutable selection.")
        if self.ready != all(item.execution_profile_revision is not None for item in self.launches):
            raise ValueError(
                "Authored suite launch readiness contradicts execution-profile bindings."
            )
        if self.ready != (self.exposure is not None):
            raise ValueError("Authored suite launch readiness contradicts its work exposure.")
        if (
            self.exposure is not None
            and self.exposure.selection_revision != self.selection.revision
        ):
            raise ValueError("Authored suite work exposure does not match its selection.")
        return self


class EvalAuthoredSuiteExecutionProfileExpectation(ApiBaseModel):
    """Browser-held CAS identity for one previewed authored-suite launch item."""

    case_ids: tuple[PromotionPortableId, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_CASES,
    )
    execution_profile_revision: EvalRevision

    @field_validator("case_ids")
    @classmethod
    def validate_case_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if value != tuple(sorted(set(value))):
            raise ValueError("Execution-profile expectation case IDs must be unique and sorted.")
        return value


class EvalAuthoredSuiteRunLaunchRequest(EvalAuthoredSuiteRunSelectionRequest):
    """Exact reviewed selection and per-launch execution-profile expectations."""

    expected_execution_profiles: tuple[EvalAuthoredSuiteExecutionProfileExpectation, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_CASES,
    )
    expected_exposure_revision: EvalRevision

    @model_validator(mode="after")
    def validate_profile_expectations(self) -> EvalAuthoredSuiteRunLaunchRequest:
        case_ids = tuple(
            case_id
            for expectation in self.expected_execution_profiles
            for case_id in expectation.case_ids
        )
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Execution-profile expectations must not overlap case IDs.")
        return self


class EvalAuthoredSuiteAdmittedRun(ApiBaseModel):
    kind: Literal["simple_input", "scenario"]
    case_ids: tuple[PromotionPortableId, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_CASES,
    )
    run: EvalRunRecord

    @model_validator(mode="after")
    def validate_case_ids(self) -> EvalAuthoredSuiteAdmittedRun:
        if self.case_ids != tuple(sorted(set(self.case_ids))):
            raise ValueError("Admitted authored suite case IDs must be unique and sorted.")
        if self.kind == "scenario" and len(self.case_ids) != 1:
            raise ValueError("Each admitted authored scenario run must identify exactly one case.")
        return self


class EvalAuthoredSuiteRunLaunchResponse(ApiBaseModel):
    selection: EvalSuiteSelectionV1
    runs: tuple[EvalAuthoredSuiteAdmittedRun, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_CASES,
    )

    @model_validator(mode="after")
    def validate_runs(self) -> EvalAuthoredSuiteRunLaunchResponse:
        admitted = tuple(case_id for item in self.runs for case_id in item.case_ids)
        selected = tuple(item.id for item in self.selection.cases)
        if tuple(sorted(admitted)) != selected or len(admitted) != len(set(admitted)):
            raise ValueError("Admitted authored suite runs do not match their immutable selection.")
        return self


class EvalScenarioArtifactMaterializationRequest(ApiBaseModel):
    """Explicit immutable fixture preparation bound to one reviewed revision."""

    expected_scenario_revision: EvalRevision
    scenario: EvalScenarioDocumentV2
    settings: ScenarioLaunchSettingsV2 = Field(default_factory=ScenarioLaunchSettingsV2)

    @field_validator("scenario", mode="before")
    @classmethod
    def validate_json_scenario(cls, value: object) -> EvalScenarioDocumentV2 | object:
        return _eval_scenario_json_input(value)


class EvalScenarioArtifactMaterializationResponse(ApiBaseModel):
    materialization: ScenarioArtifactMaterializationV2
    preflight: ScenarioLaunchPreflightResultV2
    execution_profile_revision: EvalRevision | None = None

    @model_validator(mode="after")
    def validate_profile_readiness(self) -> EvalScenarioArtifactMaterializationResponse:
        if self.preflight.ready != (self.execution_profile_revision is not None):
            raise ValueError("Materialized scenario readiness contradicts its execution profile.")
        return self


class EvalScenarioRunCreateRequest(ApiBaseModel):
    """Launch one stored scenario only from the exact reviewed current binding."""

    expected_binding_revision: EvalRevision
    expected_execution_profile_revision: EvalRevision
    settings: ScenarioLaunchSettingsV2 = Field(default_factory=ScenarioLaunchSettingsV2)


class EvalScenarioApprovalRequest(ApiBaseModel):
    """Fresh operator decision CAS-bound to one live scenario checkpoint."""

    expected_progress_revision: EvalRevision
    trial_number: StrictInt = Field(ge=1, le=EVAL_CORPUS_MAX_TRIALS)
    event_id: PromotionPortableId
    decision: Literal["approve", "deny"]
    reason: StrictStr | None = Field(default=None, min_length=1, max_length=2_048)


class EvalBaselineSelectionRequest(ApiBaseModel):
    result_revision: EvalRevision
    expected_generation: StrictInt = Field(ge=0, le=9_223_372_036_854_775_807)
    operation_id: EvalRevision


class EvalBaselineSelectionResponse(ApiBaseModel):
    baseline: EvalBaselineRecord
    mutation: EvalBaselineMutationRecord


class EvalResultDetailResponse(ApiBaseModel):
    record: EvalResultRecord
    result: CapturedEvaluationResultV1 | CorpusExecutionResult
    presentation: EvalResultPresentationV2
    baseline: EvalBaselineRecord | None = None

    @model_validator(mode="after")
    def validate_presentation(self) -> EvalResultDetailResponse:
        if isinstance(self.result, CapturedEvaluationResultV1):
            actual_revision = self.result.revision
            actual_origin = "captured_session"
            actual_target = self.result.target
            actual_corpus_revision = self.result.corpus_revision
            actual_suite_id = self.result.suite_id
            actual_suite_revision = self.result.suite_revision
            actual_status = self.result.score.status
            actual_score = self.result.score.score
        else:
            actual_revision = self.result.revision
            actual_origin = "fresh_execution"
            actual_target = self.result.target
            actual_corpus_revision = self.result.run.corpus_revision
            actual_suite_id = self.result.run.suite_id
            actual_suite_revision = self.result.run.suite_revision
            actual_status = self.result.run.status
            actual_score = self.result.run.score
        if (
            self.record.revision != actual_revision
            or self.record.origin != actual_origin
            or self.record.target.target_key != actual_target.target_key
            or self.record.target.application_release_id != actual_target.application_release_id
            or self.record.target.app_manifest_schema_version
            != actual_target.app_manifest_schema_version
            or self.record.target.app_manifest_fingerprint != actual_target.app_manifest_fingerprint
            or self.record.corpus_revision != actual_corpus_revision
            or self.record.suite_id != actual_suite_id
            or self.record.suite_revision != actual_suite_revision
            or self.record.status != actual_status
            or self.record.score != actual_score
        ):
            raise ValueError("Eval result record does not match its immutable content.")
        if self.presentation != present_eval_result(self.result):
            raise ValueError("Eval result presentation does not match its immutable content.")
        return self


CAPTURED_EVALUATION_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"description": "The edited captured evaluation is invalid or unsafe."},
    404: {"description": "The requested session or evaluation resource does not exist."},
    409: {"description": "The captured evidence or compare-and-swap baseline changed."},
    413: {"description": "The bounded captured evidence or result exceeds its byte limit."},
    422: {"description": "The request is invalid or contains unsafe public data."},
}


class SessionUsageEndpointContract(ApiBaseModel):
    """Exact session token usage, maintained incrementally by the session store."""

    supported: StrictBool
    method: Literal["GET"] = "GET"
    path: str
    response_schema: Literal["SessionUsageSummary"] = "SessionUsageSummary"
    etag_header: Literal["ETag"] = "ETag"
    conditional_request_header: Literal["If-None-Match"] = "If-None-Match"
    not_modified_status: Literal[304] = 304
    session_list_include: Literal["usage"] = Field(
        default="usage",
        description="Pass as `include` on the session list to embed each session's usage.",
    )


class SessionCostEndpointContract(ApiBaseModel):
    """Estimated session cost from a caller-supplied price book."""

    supported: StrictBool
    method: Literal["POST"] = "POST"
    path: str
    request_schema: Literal["SessionCostBody"] = "SessionCostBody"
    response_schema: Literal["SessionCostSummary"] = "SessionCostSummary"


class AccountingContract(ApiBaseModel):
    """Server-owned token and cost accounting.

    Clients read these endpoints instead of folding raw `model.completed`
    events, which would skip cache, provider-attempt, and price-book semantics.
    """

    usage: SessionUsageEndpointContract
    cost: SessionCostEndpointContract


class VersioningContract(ApiBaseModel):
    contract_version: str = SERVER_CONTRACT_VERSION
    compatibility: Literal["additive-with-explicit-breaking-review"] = (
        "additive-with-explicit-breaking-review"
    )
    breaking_change_requires: tuple[
        Literal["openapi_snapshot_update", "client_regeneration", "migration_note"],
        ...,
    ] = ("openapi_snapshot_update", "client_regeneration", "migration_note")


class AppInfoResponse(ApiBaseModel):
    """Agent display identity and viewer access; never an authorization token."""

    name: StrictStr = Field(max_length=MAX_SYSTEM_DEPLOYMENT_NAME_CHARS)
    runtime_version: StrictStr = Field(max_length=128)
    role: StrictStr | None
    full_access: StrictBool
    human_review_required: StrictBool = Field(
        description=(
            "Whether a human review policy is configured, so settling an approval or a "
            "question needs the review_reference of a protected review."
        )
    )
    human_review_purpose: StrictStr | None = Field(
        max_length=128,
        description=(
            "The purpose to request protected reviews with (the policy's dashboard_purpose). "
            "Null when no policy is configured or the policy names none; then an app can't "
            "decide items that need the review."
        ),
    )


class ServerContractResponse(ApiBaseModel):
    api_prefix: str = SERVER_API_PREFIX
    contract_version: str = SERVER_CONTRACT_VERSION
    versioning: VersioningContract = Field(default_factory=VersioningContract)
    accounting: AccountingContract
    sse: SseContract = Field(default_factory=SseContract)
    client_generation: ClientGenerationContract = Field(default_factory=ClientGenerationContract)
    client: BrowserClientContract = Field(default_factory=BrowserClientContract)
    capabilities: ControlPlaneCapabilities


class ApiEventRecord(ApiBaseModel):
    sequence: StrictInt = Field(ge=0)
    id: str = Field(max_length=EVENT_ID_MAX_CHARS)
    type: str
    session_id: str
    interaction_id: str | None
    agent_name: str | None
    environment_name: str | None
    workflow_name: str | None
    tool_name: str | None
    payload: dict[str, Any]
    timestamp: str


class ApiEventHead(ApiBaseModel):
    """An event without its payload, as ``ApiEventRecord`` gives the rest of it."""

    sequence: StrictInt = Field(ge=0)
    id: str = Field(max_length=EVENT_ID_MAX_CHARS)
    type: str
    session_id: str
    interaction_id: str | None
    agent_name: str | None
    environment_name: str | None
    workflow_name: str | None
    tool_name: str | None
    timestamp: str
    payload_bytes: StrictInt = Field(
        ge=0,
        description=(
            "Size of the stored payload in bytes, before projection. For display; "
            "stores measure it as they keep it."
        ),
    )


class ApiSessionOutcome(ApiBaseModel):
    session_id: str
    status: str
    reason: str | None
    details: dict[str, Any]
    retry: dict[str, Any] | None
    terminal_event: ApiEventRecord | None
    latest_retry_event: ApiEventRecord | None


class ApiSessionBase(ApiBaseModel):
    id: str
    status: str
    agent_name: str
    provider_name: str | None
    model: str | None
    parent_session_id: str | None
    causal_budget_id: str | None
    runtime_name: str
    runtime_version: str | None
    runtime_build_provenance: RuntimeBuildProvenance
    environment_name: str | None
    created_at: str
    updated_at: str
    labels: dict[str, str]


class ApiInvocationOrigin(ApiBaseModel):
    trust: InvocationOriginTrust
    subject: str | None
    tenant: str | None


class ApiSessionInvocation(ApiBaseModel):
    schema_version: Literal[1]
    origin: ApiInvocationOrigin
    root_invocation_id: UUID4
    root_session_id: str
    source: SessionExecutionSource


class ApiSession(ApiSessionBase):
    metadata: dict[str, Any]


class ApiSessionDetail(ApiSession):
    invocation: ApiSessionInvocation


class ApiSessionCloseResult(ApiBaseModel):
    """A closed session, with what the close and its recovery did."""

    session: ApiSessionDetail
    actions: list[str]
    message: str | None = None


class SessionOverviewTokens(ApiBaseModel):
    input: AggregateCount = Field(ge=0)
    output: AggregateCount = Field(ge=0)
    cached: AggregateCount = Field(ge=0)


class SessionOverviewUses(ApiBaseModel):
    browser: StrictBool
    subagents: AggregateCount = Field(ge=0)
    artifacts: AggregateCount = Field(ge=0)


class SessionOverviewCost(ApiBaseModel):
    amount: Decimal
    currency: str
    complete: StrictBool


# Long enough for a list title or preview line; the transcript holds the full text.
MAX_SESSION_FIRST_MESSAGE_LENGTH = 256


class SessionOverviewResponse(ApiBaseModel):
    session_id: str
    run_id: str
    state: SessionOverviewStatus
    reason: str
    title: str | None = Field(max_length=MAX_SESSION_TITLE_LENGTH)
    summary: str | None = Field(max_length=MAX_SESSION_SUMMARY_LENGTH)
    summary_tone: SummaryTone | None
    started_at: datetime
    ended_at: datetime | None
    last_activity_at: datetime
    model_steps: AggregateCount = Field(ge=0)
    tool_calls: AggregateCount = Field(ge=0)
    tokens: SessionOverviewTokens
    cost: SessionOverviewCost | None
    uses: SessionOverviewUses
    eval: StrictBool
    forked: StrictBool
    first_message: str | None = Field(
        default=None,
        max_length=MAX_SESSION_FIRST_MESSAGE_LENGTH,
        description=(
            "Present only for `include=first_message`: the text parts of the session's first "
            "user message, redacted as `GET /api/sessions/{id}/transcript` redacts them, "
            f"trimmed and cut to {MAX_SESSION_FIRST_MESSAGE_LENGTH} characters with a trailing "
            "ellipsis. Null when the session has no user text or the field was not requested."
        ),
    )
    first_message_unavailable: StrictBool = Field(
        default=False,
        description=(
            "True when a requested first-message preview could not be read. "
            "The session row remains available and first_message is null."
        ),
    )


class SessionOverviewCountsResponse(ApiBaseModel):
    series: SessionStartSeries | None = None
    since: datetime
    until: datetime
    running_now: AggregateCount = Field(ge=0)
    total_count: AggregateCount = Field(ge=0)
    failed: AggregateCount = Field(ge=0)
    counts_by_state: dict[SessionOverviewStatus, AggregateCount]
    tokens: SessionOverviewTokens
    tokens_complete: bool
    cost: SessionOverviewCost | None


class SessionDisplay(ApiBaseModel):
    session_id: str
    run_id: str
    title: str | None


class SessionDisplaysResponse(ApiBaseModel):
    generation: str
    items: list[SessionDisplay]


class ListSessionsResponse(ApiBaseModel):
    overviews: list[SessionOverviewResponse] | None = None
    sessions: list[ApiSessionBase]
    next_cursor: str | None
    total_count: StrictInt | None = Field(default=None, ge=0)
    usage: list[SessionUsageSummary] | None = Field(
        default=None,
        description=(
            "Present only for `include=usage`: one exact usage summary per listed "
            "session, in the same order as `sessions`."
        ),
    )
    execution_profiles: list[SessionExecutionProfiles] | None = Field(
        default=None,
        description=(
            "Present only for `include=execution_profile`: each listed session's stored "
            "expected and active-invocation execution profiles and its next admission "
            "`boundary`, in the same order as `sessions`. A session whose records cannot "
            "be read has no profiles and an entry in `issues`."
        ),
    )


class SessionTopologyRequest(ApiBaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    expanded_parent_ids: tuple[SessionTopologyIdentifier, ...] = Field(
        default_factory=tuple,
        max_length=SESSION_TOPOLOGY_MAX_EXPANDED_PARENTS,
    )
    child_cursors: dict[SessionTopologyIdentifier, SessionTopologyCursor] = Field(
        default_factory=dict,
        max_length=SESSION_TOPOLOGY_MAX_EXPANDED_PARENTS,
    )
    ancestor_depth_limit: StrictInt = Field(
        default=SESSION_TOPOLOGY_MAX_ANCESTOR_DEPTH,
        ge=1,
        le=SESSION_TOPOLOGY_MAX_ANCESTOR_DEPTH,
    )
    child_limit: StrictInt = Field(
        default=SESSION_TOPOLOGY_DEFAULT_CHILD_LIMIT,
        ge=1,
        le=SESSION_TOPOLOGY_MAX_CHILD_LIMIT,
    )
    linked_task_session_ids: tuple[TaskTopologyIdentifier, ...] = Field(
        default_factory=tuple,
        max_length=TASK_TOPOLOGY_MAX_EXPANDED_SESSIONS,
    )
    task_session_cursors: dict[TaskTopologyIdentifier, TaskTopologyCursor] = Field(
        default_factory=dict,
        max_length=TASK_TOPOLOGY_MAX_EXPANDED_SESSIONS,
    )
    expanded_task_parent_ids: tuple[TaskTopologyIdentifier, ...] = Field(
        default_factory=tuple,
        max_length=TASK_TOPOLOGY_MAX_EXPANDED_PARENTS,
    )
    task_child_cursors: dict[TaskTopologyIdentifier, TaskTopologyCursor] = Field(
        default_factory=dict,
        max_length=TASK_TOPOLOGY_MAX_EXPANDED_PARENTS,
    )
    task_session_limit: StrictInt = Field(
        default=TASK_TOPOLOGY_DEFAULT_BRANCH_LIMIT,
        ge=1,
        le=TASK_TOPOLOGY_MAX_BRANCH_LIMIT,
    )
    task_child_limit: StrictInt = Field(
        default=TASK_TOPOLOGY_DEFAULT_BRANCH_LIMIT,
        ge=1,
        le=TASK_TOPOLOGY_MAX_BRANCH_LIMIT,
    )
    max_result_bytes: StrictInt = Field(
        default=DEFAULT_SESSION_TOPOLOGY_RESULT_BYTES,
        ge=1024,
        le=MAX_SESSION_TOPOLOGY_RESULT_BYTES,
    )

    @field_validator("expanded_parent_ids")
    @classmethod
    def validate_expanded_parent_id_bytes(
        cls,
        values: tuple[str, ...],
    ) -> tuple[str, ...]:
        for value in values:
            try:
                encoded = value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "Session topology identifiers must contain portable Unicode text."
                ) from exc
            if len(encoded) > SESSION_TOPOLOGY_MAX_IDENTIFIER_BYTES:
                raise ValueError("A session topology identifier exceeds its byte limit.")
        return values

    @field_validator("linked_task_session_ids", "expanded_task_parent_ids")
    @classmethod
    def validate_task_topology_identifier_bytes(
        cls,
        values: tuple[str, ...],
    ) -> tuple[str, ...]:
        for value in values:
            try:
                encoded = value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "Task topology identifiers must contain portable Unicode text."
                ) from exc
            if len(encoded) > TASK_TOPOLOGY_MAX_IDENTIFIER_BYTES:
                raise ValueError("A task topology identifier exceeds its byte limit.")
        return values

    @field_validator("task_session_cursors", "task_child_cursors")
    @classmethod
    def validate_task_topology_cursor_bytes(
        cls,
        values: dict[str, str],
    ) -> dict[str, str]:
        for scope_id, cursor in values.items():
            try:
                encoded_scope_id = scope_id.encode("utf-8")
                encoded_cursor = cursor.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "Task topology identifiers and cursors must contain portable Unicode text."
                ) from exc
            if len(encoded_scope_id) > TASK_TOPOLOGY_MAX_IDENTIFIER_BYTES:
                raise ValueError("A task topology identifier exceeds its byte limit.")
            if len(encoded_cursor) > TASK_TOPOLOGY_MAX_CURSOR_BYTES:
                raise ValueError("A task topology cursor exceeds its byte limit.")
        return values

    @field_validator("child_cursors")
    @classmethod
    def validate_child_cursor_bytes(cls, values: dict[str, str]) -> dict[str, str]:
        for parent_id, cursor in values.items():
            try:
                encoded_parent_id = parent_id.encode("utf-8")
                encoded_cursor = cursor.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "Session topology identifiers and cursors must contain portable Unicode text."
                ) from exc
            if len(encoded_parent_id) > SESSION_TOPOLOGY_MAX_IDENTIFIER_BYTES:
                raise ValueError("A session topology identifier exceeds its byte limit.")
            if len(encoded_cursor) > SESSION_TOPOLOGY_MAX_CURSOR_BYTES:
                raise ValueError("A session topology cursor exceeds its byte limit.")
        return values


class ApiSessionTopologyNode(ApiBaseModel):
    id: SessionTopologyIdentifier
    agent_name: str
    provider_name: str
    model: str
    parent_session_id: SessionTopologyIdentifier | None
    causal_budget_id: SessionTopologyIdentifier
    runtime_name: str
    runtime_version: str | None
    runtime_build_provenance: RuntimeBuildProvenance
    environment_name: str | None
    status: str
    created_at: str
    updated_at: str
    last_activity_at: str


class ApiSessionTopologyBranch(ApiBaseModel):
    parent_session_id: SessionTopologyIdentifier
    children: list[ApiSessionTopologyNode] = Field(max_length=SESSION_TOPOLOGY_MAX_CHILD_LIMIT)
    next_cursor: SessionTopologyCursor | None
    has_more: StrictBool


class ApiTaskTopologyNode(ApiBaseModel):
    id: TaskTopologyIdentifier
    type: str | None = Field(max_length=TASK_TOPOLOGY_MAX_DISPLAY_TEXT_BYTES)
    title: str | None = Field(max_length=TASK_TOPOLOGY_MAX_DISPLAY_TEXT_BYTES)
    status: str
    status_reason: str | None = Field(max_length=TASK_TOPOLOGY_MAX_DISPLAY_TEXT_BYTES)
    session_id: TaskTopologyIdentifier | None
    parent_task_id: TaskTopologyIdentifier | None
    assigned_agent_name: str | None = Field(max_length=TASK_TOPOLOGY_MAX_DISPLAY_TEXT_BYTES)
    created_at: str
    updated_at: str
    truncated_fields: list[TaskTopologyTruncatedField] = Field(max_length=4)


class ApiTaskTopologySessionBranch(ApiBaseModel):
    session_id: TaskTopologyIdentifier
    tasks: list[ApiTaskTopologyNode] = Field(max_length=TASK_TOPOLOGY_MAX_BRANCH_LIMIT)
    next_cursor: TaskTopologyCursor | None
    has_more: StrictBool


class ApiTaskTopologyChildBranch(ApiBaseModel):
    parent_task_id: TaskTopologyIdentifier
    children: list[ApiTaskTopologyNode] = Field(max_length=TASK_TOPOLOGY_MAX_BRANCH_LIMIT)
    next_cursor: TaskTopologyCursor | None
    has_more: StrictBool


class ApiTaskTopologyProjection(ApiBaseModel):
    status: Literal["available", "not_configured", "unsupported"]
    observed_at: datetime | None
    session_branches: list[ApiTaskTopologySessionBranch] = Field(
        max_length=TASK_TOPOLOGY_MAX_EXPANDED_SESSIONS
    )
    expanded_parents: list[ApiTaskTopologyNode] = Field(
        max_length=TASK_TOPOLOGY_MAX_EXPANDED_PARENTS
    )
    child_branches: list[ApiTaskTopologyChildBranch] = Field(
        max_length=TASK_TOPOLOGY_MAX_EXPANDED_PARENTS
    )
    unique_node_count: StrictInt = Field(ge=0, le=TASK_TOPOLOGY_MAX_NODES)

    @model_validator(mode="after")
    def validate_availability(self) -> ApiTaskTopologyProjection:
        has_projection = bool(
            self.observed_at is not None
            or self.session_branches
            or self.expanded_parents
            or self.child_branches
            or self.unique_node_count
        )
        if self.status == "available" and self.observed_at is None:
            raise ValueError("Available task topology requires an observation timestamp.")
        if self.status != "available" and has_projection:
            raise ValueError("Unavailable task topology cannot include projected task data.")
        return self


class ApiExecutionTopologyEdge(ApiBaseModel):
    kind: Literal["session_parent", "task_parent", "task_session"]
    source_id: SessionTopologyIdentifier
    target_id: SessionTopologyIdentifier
    target_loaded: StrictBool


class SessionTopologyResponse(ApiBaseModel):
    scope: Literal["session_focus"] = "session_focus"
    observed_at: datetime
    cross_store_atomic: Literal[False]
    focus: ApiSessionTopologyNode
    ancestors: list[ApiSessionTopologyNode] = Field(max_length=SESSION_TOPOLOGY_MAX_ANCESTOR_DEPTH)
    expanded_parents: list[ApiSessionTopologyNode] = Field(
        max_length=SESSION_TOPOLOGY_MAX_EXPANDED_PARENTS
    )
    branches: list[ApiSessionTopologyBranch] = Field(
        max_length=SESSION_TOPOLOGY_MAX_EXPANDED_PARENTS
    )
    unique_node_count: StrictInt = Field(ge=1, le=SESSION_TOPOLOGY_MAX_NODES)
    task_projection: ApiTaskTopologyProjection
    edges: list[ApiExecutionTopologyEdge] = Field(max_length=MAX_EXECUTION_TOPOLOGY_EDGES)


SESSION_TOPOLOGY_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {
        "description": (
            "The focus session or one requested expanded session/task parent does not exist."
        ),
        "model": ApiErrorResponse,
    },
    409: {
        "description": (
            "Durable session/task lineage is inconsistent, or continuation authority cannot "
            "cross the configured redaction boundary."
        ),
        "model": ApiErrorResponse,
    },
    413: {
        "description": (
            "The request bytes, session/task ancestry, or serialized response exceed "
            "a safety bound."
        ),
        "model": ApiErrorResponse,
    },
    501: {
        "description": "The configured session store does not implement topology reads.",
        "model": ApiErrorResponse,
    },
}


_TOOL_DISCOVERY_VIEW_NO_STORE_HEADER = {
    "Cache-Control": {
        "description": "Prevents authenticated discovery metadata from being cached.",
        "schema": {"type": "string", "enum": ["private, no-store"]},
    }
}

TOOL_DISCOVERY_VIEW_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "A bounded, content-minimized current discovery view.",
        "headers": _TOOL_DISCOVERY_VIEW_NO_STORE_HEADER,
    },
    401: {
        "description": "The request has no valid authenticated identity.",
        "model": ApiErrorResponse,
        "headers": _TOOL_DISCOVERY_VIEW_NO_STORE_HEADER,
    },
    403: {
        "description": "The authenticated identity has no verified tenant.",
        "model": ApiErrorResponse,
        "headers": _TOOL_DISCOVERY_VIEW_NO_STORE_HEADER,
    },
    404: {
        "description": (
            "The session/view does not exist or belongs to a different verified tenant."
        ),
        "model": ApiErrorResponse,
        "headers": _TOOL_DISCOVERY_VIEW_NO_STORE_HEADER,
    },
    409: {
        "description": "The durable discovery view is inconsistent with current authority.",
        "model": ApiErrorResponse,
        "headers": _TOOL_DISCOVERY_VIEW_NO_STORE_HEADER,
    },
    422: {
        "description": "The bounded tool-view inspection request is invalid.",
        "model": ApiErrorResponse,
        "headers": _TOOL_DISCOVERY_VIEW_NO_STORE_HEADER,
    },
    500: {
        "description": "Tool-view inspection failed before a safe view could be returned.",
        "model": ApiErrorResponse,
        "headers": _TOOL_DISCOVERY_VIEW_NO_STORE_HEADER,
    },
}


class ApiEventSummary(ApiBaseModel):
    total_events: StrictInt = Field(ge=0)
    counts_by_type: dict[str, StrictInt]
    latest_event: ApiEventRecord | None


class ApiSessionSummaryItem(ApiBaseModel):
    session: ApiSession
    outcome: ApiSessionOutcome
    events: ApiEventSummary


class AggregateUsageSummary(ApiBaseModel):
    session_ids: list[str]
    session_count: StrictInt = Field(ge=0)
    model_steps: StrictInt = Field(ge=0)
    unmeasured_model_attempts: StrictInt = Field(default=0, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    tool_calls: StrictInt = Field(ge=0)
    provider_names: list[str]
    models: list[str]
    usage: AggregateUsageMetrics
    session_summaries: tuple[SessionUsageSummary, ...]


class UsageBreakdownItem(ApiBaseModel):
    provider_name: str | None
    model: str | None
    session_count: StrictInt = Field(ge=0)
    model_steps: StrictInt = Field(ge=0)
    usage: AggregateUsageMetrics


class AggregateCostSummary(ApiBaseModel):
    session_ids: list[str]
    session_count: StrictInt = Field(ge=0)
    currency: str
    model_steps: StrictInt = Field(ge=0)
    priced_model_steps: StrictInt = Field(ge=0)
    unpriced_model_steps: StrictInt = Field(ge=0)
    auxiliary_attempts: StrictInt = Field(default=0, ge=0)
    unpriced_auxiliary_attempts: StrictInt = Field(default=0, ge=0)
    missing_usage_model_steps: StrictInt = Field(default=0, ge=0)
    missing_pricing_model_steps: StrictInt = Field(default=0, ge=0)
    unsupported_pricing_model_steps: StrictInt = Field(default=0, ge=0)
    total_cost: Decimal = Field(ge=0)
    line_items: tuple[CostLineItem, ...]
    session_costs: tuple[SessionCostSummary, ...]


class SessionsSummaryResponse(ApiBaseModel):
    session_count: StrictInt = Field(ge=0)
    sessions: list[ApiSessionSummaryItem]
    next_cursor: str | None
    total_count: StrictInt | None = Field(ge=0)
    usage: AggregateUsageSummary
    provider_breakdown: tuple[UsageBreakdownItem, ...] = Field(default_factory=tuple)
    model_breakdown: tuple[UsageBreakdownItem, ...] = Field(default_factory=tuple)
    cost: AggregateCostSummary | None


# Pending actions the control-plane API lists: the ones a person settles or follows.
# A session asleep in sleep_until waits on its timer, not on a person, so its
# runtime ``wake`` action is never listed here.
class PendingActionKind(StrEnum):
    TOOL_APPROVAL = "tool_approval"
    USER_INPUT = "user_input"
    MANUAL_RECOVERY = "manual_recovery"
    DELEGATED_ACTION = "delegated_action"


class ApiPendingAction(ApiBaseModel):
    attention_id: str | None = None
    id: str
    kind: Literal["tool_approval", "user_input", "manual_recovery", "delegated_action"]
    session: ApiSessionBase
    event: ApiEventRecord
    title: str
    detail: str | None = None
    tool_name: str | None = None
    approval_id: str | None = None
    input_id: str | None = None
    round_id: str | None = None
    tool_call_id: str | None = None
    policy_evidence: (
        Literal[
            "unplanned",
            "authoritative",
            "unregistered",
            "ambiguous",
        ]
        | None
    ) = None
    question: str | None = None
    options: list[str] = Field(default_factory=list)
    arguments: dict[str, Any] | None = None
    delegated_action: DelegatedActionReference | None = None
    approval_context: ApprovalContext | None = Field(
        default=None,
        description=(
            "A tool approval's declared tool effect, which policy asked, the matched taint "
            "labels and the calls whose results added them (by event_sequence); null for "
            "other kinds."
        ),
    )
    decision: PendingActionDecision | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "What was decided about a tool approval that is decided already, whose call hasn't "
            "run yet; absent otherwise."
        ),
    )
    execution_deadline: ExecutionDeadlineReport | None = Field(
        default=None,
        description=(
            "The session's stored execution deadline; null when it has none. Settling "
            "after it passes is refused unless waiting_counts is false; a settle from "
            "code can pass a new execution_deadline."
        ),
    )


class ApiPendingActionIssue(ApiBaseModel):
    code: Literal["source_too_large", "source_too_complex", "source_invalid"]
    session_id: str
    agent_name: str
    status: Literal["interrupted", "failed", "completed"]
    updated_at: datetime
    detail: str


class PendingActionsResponse(ApiBaseModel):
    actions: list[ApiPendingAction]
    issues: list[ApiPendingActionIssue]
    next_cursor: str | None
    has_more: StrictBool
    total_count: StrictInt | None = Field(ge=0)
    inspected_candidate_count: StrictInt = Field(ge=0)
    execution_profiles: list[SessionExecutionProfiles] | None = Field(
        default=None,
        description=(
            "Present only for `include=execution_profile`: each action's session "
            "execution profiles, in the same order as `actions`. Continuing the action "
            "requires exact reuse of `active_invocation.profile`. A session whose records "
            "cannot be read has no profiles and an entry in `issues`."
        ),
    )


PENDING_ACTION_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    409: {
        "description": "A checkpoint requires a different Cayu runtime version.",
        "model": CheckpointCompatibilityErrorResponse,
    },
    413: {
        "description": "The pending-action page exceeds the bounded response size.",
        "model": ApiErrorResponse,
    },
}

HUMAN_ATTENTION_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "description": (
            "Bounded state and reason only. An unknown, unresolvable, mismatched or "
            "other-tenant reference is `unavailable` with reason `session_unavailable`."
        ),
    },
    401: {
        "description": "The request has no valid authenticated identity.",
        "model": ApiErrorResponse,
    },
}


class ApiToolUsage(ApiBaseModel):
    name: str
    calls: StrictInt = Field(ge=0)
    failures: StrictInt = Field(ge=0)
    approved: StrictInt = Field(ge=0)
    rejected: StrictInt = Field(ge=0)
    last_used_at: datetime | None


class ToolUsageResponse(ApiBaseModel):
    tools: list[ApiToolUsage]
    through_sequence: StrictInt = Field(ge=0)


class ApiRecentToolCall(ApiBaseModel):
    name: str
    session_id: str
    session_instance_id: str
    event_id: str
    sequence: StrictInt = Field(ge=1)
    timestamp: datetime
    outcome: Literal["completed", "failed", "interrupted", "incomplete", "outcome_unknown"]


class ToolCallsResponse(ApiBaseModel):
    calls: list[ApiRecentToolCall]
    through_sequence: StrictInt = Field(ge=0)
    next_cursor: str | None


class ApiToolDisplay(ApiBaseModel):
    verb: str
    noun: str | None = None
    plural: str | None = None


class ApiToolSummary(ApiBaseModel):
    policy_conditions: list[str] | None = None
    policy_conditions_complete: StrictBool = False
    display: ApiToolDisplay | None = None
    source: ToolSource
    approval: ToolApproval
    name: str
    description: str
    input_schema: dict[str, Any]
    parallel_safe: StrictBool
    effect: str
    workspace_mutation: StrictBool


class ApiAgentSummary(ApiBaseModel):
    name: str
    provider_name: str | None
    model: str
    tool_count: StrictInt = Field(ge=0)
    tools: list[ApiToolSummary]
    metadata: dict[str, Any]
    provider_options: dict[str, Any]
    thinking: dict[str, Any] | None
    has_system_prompt: StrictBool


class AgentsResponse(ApiBaseModel):
    agents: list[ApiAgentSummary]
    total_count: StrictInt = Field(ge=0)


class ApiWorkspaceBranchCapabilities(ApiBaseModel):
    isolation: StrictBool
    net_changes: StrictBool
    publication: Literal["unsupported", "cooperative_atomic"]
    recovery: Literal["unsupported", "process_local", "durable"]
    retention: Literal["unsupported", "process_local", "durable"]
    lifecycle_inspection: Literal["unsupported", "attached", "recoverable_by_id"]
    detail_code: str


class ApiWorkspaceBranchLifecycle(ApiBaseModel):
    attached_count: StrictInt = Field(ge=0, le=256)
    statuses: list[
        Literal["active", "publishing", "rolling_back", "committed", "rolled_back", "fenced"]
    ] = Field(max_length=256)
    truncated: StrictBool


class ApiEnvironmentSummary(ApiBaseModel):
    mcp_server_names: list[str] = Field(default_factory=list)
    artifact_store_kind: Literal["local_disk", "s3", "unknown"] | None = None
    session_count: AggregateCount | None = None
    last_activity_at: datetime | None = None
    activity_as_of: datetime | None = None
    name: str
    metadata: dict[str, Any]
    is_factory: StrictBool
    factory_type: str | None = Field(
        default=None,
        description=(
            "Class name of the environment factory that sets this environment up for each "
            "session; null for an environment registered directly. A factory's runner, "
            "workspace, stores and MCP servers come from the environment it creates, so "
            "the registration reports them as null."
        ),
    )
    workspace_id: str | None
    workspace_branch_capabilities: ApiWorkspaceBranchCapabilities
    workspace_branch_lifecycle: ApiWorkspaceBranchLifecycle
    artifact_store_id: str | None
    runner_type: str | None
    binding_type: str | None
    vault_type: str | None
    proxy_type: str | None
    knowledge_store_type: str | None
    mcp_server_count: StrictInt = Field(ge=0)
    workspace_checkpoint_policy: dict[str, Any] | None = None
    execution_snapshot_capability: ExecutionSnapshotCapability | None = None
    lifecycle_policy: EnvironmentLifecyclePolicy | None
    workspace_instructions: str | None
    bound_workspace: dict[str, Any] | None = None


class EnvironmentsResponse(ApiBaseModel):
    environments: list[ApiEnvironmentSummary]
    total_count: StrictInt = Field(ge=0)


class ApiSharedAllocation(ApiBaseModel):
    """One shared allocation a workflow run recorded, without its reconnect or binding state."""

    allocation_id: str = Field(description="The allocation's identity, `<run id>.shared-<hex>`.")
    workflow_run_id: str
    workflow_name: str | None
    environment_name: str
    agent_name: str = Field(description="The step agent whose session created it.")
    scope: str = Field(description="`parent` or `causal_budget`.")
    scope_id: str
    state: Literal["creating", "live", "orphan", "reaping"]
    reconnectable: StrictBool = Field(
        description="Whether another process can reconnect to it without copying in again."
    )
    attempt_id: str = Field(description="The workflow attempt that holds its record.")
    claim_generation: StrictInt = Field(ge=1)
    created_at: datetime | None = Field(
        description="When its identity was first recorded; null for older records."
    )
    run_state: Literal["running", "stopped", "ended"]
    run_state_reason: str | None = None
    metadata: dict[str, Any] = Field(
        description="The factory result's non-secret metadata, redacted.",
    )


class SharedAllocationsResponse(ApiBaseModel):
    allocations: list[ApiSharedAllocation]
    next_cursor: str | None = Field(
        default=None,
        description=(
            "Cursor for the next page of workflow runs. A page reads a bounded number of "
            "runs, so it can be short or empty and still have one."
        ),
    )


class ReleaseSharedAllocationBody(ApiBaseModel):
    allocation_id: str = Field(min_length=1, max_length=4096)
    mode: Literal["copy_back", "discard"] = Field(
        description=(
            "`copy_back` reconnects, copies the work back to the source workspace and disposes "
            "of the allocation; `discard` disposes of it without copying anything back."
        )
    )
    force: StrictBool = Field(
        default=False,
        description=(
            "Release even though the run looks like it is running elsewhere. Never overrides "
            "a run this server process is running."
        ),
    )
    inactive_for_seconds: StrictInt | None = Field(
        default=None,
        ge=0,
        le=MAX_DURABLE_JSON_INTEGER,
        description=(
            "How long the run must have journaled nothing to count as stopped (default 900)."
        ),
    )


class ApiSharedAllocationRelease(ApiBaseModel):
    allocation: ApiSharedAllocation = Field(description="The allocation as it was before release.")
    mode: Literal["copy_back", "discard"]
    forced: StrictBool
    message: str


class ApiArtifactSummary(ApiBaseModel):
    id: str
    artifact_store_id: str
    filename: str
    content_type: str
    size_bytes: StrictInt = Field(ge=0)
    scope: str
    session_id: str | None
    session_title: str | None = None
    agent_name: str | None
    environment_name: str | None
    created_at: str
    metadata: dict[str, Any]


class ArtifactsResponse(ApiBaseModel):
    artifacts: list[ApiArtifactSummary]
    total_count: StrictInt | None = Field(default=None, ge=0)
    truncated: StrictBool
    limit: StrictInt = Field(ge=1)
    offset: StrictInt = Field(ge=0)
    next_offset: StrictInt | None = Field(default=None, ge=0)
    #: Keyset position of the next page, when the artifact index serves the list.
    next_cursor: str | None = None


class ArtifactReindexBody(ApiBaseModel):
    """Compare the artifact index with the artifact stores, and repair it unless ``check``."""

    check: StrictBool = False
    artifact_store_id: str | None = Field(default=None, min_length=1, max_length=512)


class ApiArtifactIndexDrift(ApiBaseModel):
    artifact_store_id: str
    store_count: StrictInt = Field(ge=0)
    index_count: StrictInt = Field(ge=0)
    missing_count: StrictInt = Field(ge=0)
    orphaned_count: StrictInt = Field(ge=0)
    changed_count: StrictInt = Field(ge=0)
    #: Up to 20 artifact IDs of each kind of drift.
    missing: list[str]
    orphaned: list[str]
    changed: list[str]
    drift: StrictBool
    repaired: StrictBool
    backfilled_at: str | None = None


class ArtifactReindexResponse(ApiBaseModel):
    stores: list[ApiArtifactIndexDrift]


class ArtifactReadResponse(ApiBaseModel):
    artifact: ApiArtifactSummary
    preview_base64: str
    text_preview: str | None
    total_bytes: StrictInt = Field(ge=0)
    truncated: StrictBool


class TranscriptSummary(ApiBaseModel):
    total_messages: StrictInt = Field(ge=0)


class SessionSummaryResponse(ApiBaseModel):
    session: ApiSession
    events: ApiEventSummary
    transcript: TranscriptSummary
    outcome: ApiSessionOutcome
    usage: SessionUsageSummary


class ApiProviderOperationInspection(ApiBaseModel):
    status: Literal[
        "synchronous",
        "provider_operation_in_progress",
        "reconnect_scheduled",
        "reconnect_in_progress",
        "provider_operation_reconciled",
        "provider_operation_unavailable",
        "ambiguous_submission",
        "fallback_retry",
    ]
    stage_id: str | None = Field(default=None, max_length=256)
    run_epoch: StrictInt | None = Field(default=None, ge=0)
    provider: str | None = Field(default=None, max_length=256)
    operation_id: str | None = Field(default=None, max_length=512)
    stream_protocol: str | None = Field(default=None, max_length=128)
    recovery_reason: (
        Literal[
            "failed",
            "expired",
            "cancelled",
            "malformed",
            "wrong_provider",
            "unavailable",
            "ambiguous_submission",
        ]
        | None
    ) = None
    duplicate_request_risk: StrictBool = False
    allowed_resolutions: list[Literal["fallback_retry", "fail"]] = Field(
        default_factory=list,
        max_length=2,
    )
    resolution_action: Literal["fallback_retry", "fail"] | None = None
    resolution_id: str | None = Field(default=None, max_length=256)
    cancellation_status: Literal[
        "not_requested",
        "requested",
        "unsupported",
        "pending",
        "cancelled",
        "completed",
        "failed",
        "unavailable",
    ]
    accounting_status: Literal["not_applicable", "reserved", "settled"]
    reservation_count: StrictInt = Field(ge=0, le=32)


class ApiActiveModelStage(ApiBaseModel):
    """The model call the session's run is making, or made and hasn't published."""

    stage_id: str = Field(max_length=256)
    purpose: Literal["assistant-turn", "context-compaction", "auxiliary-inference"]
    state: Literal["in_flight", "completed"]
    dispatched: StrictBool
    background: StrictBool
    # Private runtime identities: the API reports them as null, as it does for calls.
    model_step_id: None = None
    model_attempt_id: None = None
    dispatch_ordinal: StrictInt = Field(ge=0)
    provider_name: str | None = Field(default=None, max_length=256)
    requested_model: str | None = Field(default=None, max_length=256)
    source_run_epoch: StrictInt = Field(ge=0)
    reservation_count: StrictInt = Field(ge=0)
    prepared_at: str
    completed_at: str | None = None


class SessionStateResponse(ApiBaseModel):
    session_id: str
    status: Literal["pending", "running", "interrupting", "completed", "failed", "interrupted"]
    updated_at: str
    last_activity_at: str
    interruption_cascade: Literal["none", "pending", "failed"]
    provider_operation: ApiProviderOperationInspection
    model_stage: ApiActiveModelStage | None = None
    execution: SessionExecutionState
    execution_snapshots: list[ExecutionSnapshotInspection] = Field(
        default_factory=list, max_length=25
    )


class CausalBudgetSummaryResponse(ApiBaseModel):
    causal_budget_id: str
    session_count: StrictInt = Field(ge=0)
    sessions: list[ApiSessionSummaryItem]
    usage: CausalBudgetUsageSummary
    cost: CausalBudgetCostSummary


CAUSAL_BUDGET_SUMMARY_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    413: {
        "description": (
            "The causal-budget summary exceeds its session or serialized response safety bound."
        ),
        "model": ApiErrorResponse,
    },
    501: {
        "description": ("The configured session store cannot enforce bounded accounting reads."),
        "model": ApiErrorResponse,
    },
}


class ApiTraceTranscriptLink(ApiBaseModel):
    message_index: StrictInt = Field(ge=0)
    part_index: StrictInt = Field(ge=0)
    tool_call_id: str


class ApiTraceSpan(ApiBaseModel):
    id: str
    parent_id: str | None
    kind: Literal["session", "interaction", "model", "round", "tool", "exec", "wait", "knowledge"]
    name: str
    started_at: str | None
    ended_at: str | None
    status: Literal[
        "unknown", "running", "waiting", "completed", "failed", "interrupted", "blocked"
    ]
    event_ids: list[str]
    transcript_links: list[ApiTraceTranscriptLink]
    detail: str | None = Field(
        default=None,
        description=(
            "For a tool call, a preview of its arguments from the transcript: the first "
            "non-empty string argument, else the arguments as JSON, cut to 200 characters."
        ),
    )


class SessionTraceResponse(ApiBaseModel):
    session_id: str
    session_instance_id: str
    root_span_id: str
    through_sequence: StrictInt = Field(ge=0)
    next_sequence: StrictInt = Field(ge=0)
    has_more: StrictBool
    events: list[ApiEventRecord]
    spans: list[ApiTraceSpan]


class SessionEventChainBreak(ApiBaseModel):
    sequence: StrictInt
    reason: Literal["changed", "unchained", "unreadable", "missing", "head"]


class SessionEventChainResponse(ApiBaseModel):
    """What walking one session's event chain found; see `docs/event-chain.md`."""

    session_id: str
    holds: StrictBool
    checked: StrictInt = Field(ge=0)
    uncovered: StrictInt = Field(ge=0)
    start_hash: str | None
    starts_after_sequence: StrictInt | None
    sequence: StrictInt | None
    chain_hash: str | None
    fork_parent_session_id: str | None
    fork_parent_sequence: StrictInt | None
    broken: SessionEventChainBreak | None


class SessionEventChainHeadResponse(ApiBaseModel):
    """A session's chain start and its latest chained event and hash."""

    session_id: str
    sequence: StrictInt | None
    chain_hash: str | None
    start_hash: str
    starts_after_sequence: StrictInt | None
    fork_parent_session_id: str | None
    fork_parent_sequence: StrictInt | None


class EventChainHeadChangeView(ApiBaseModel):
    session_id: str
    sequence: StrictInt
    chain_hash: str


class EventChainHeadsResponse(ApiBaseModel):
    """Sessions whose latest chain hash changed after a cursor, oldest change first."""

    heads: list[EventChainHeadChangeView]
    next_cursor: str
    has_more: StrictBool


class SessionTraceSpanEventsResponse(ApiBaseModel):
    session_id: str
    session_instance_id: str
    span_id: str
    through_sequence: StrictInt = Field(ge=0)
    events: list[ApiEventRecord]


class ListSessionEventsResponse(ApiBaseModel):
    session_id: str
    events: list[ApiEventRecord]
    order_by: Literal["sequence_asc", "sequence_desc"] = Field(
        description="Ordering applied to the returned event page."
    )
    next_sequence: StrictInt | None = Field(
        default=None,
        ge=0,
        description=(
            "Exclusive sequence cursor for the next page in the returned order: pass it as "
            "after_sequence for ascending pages or before_sequence for descending pages."
        ),
    )
    scan_through_sequence: StrictInt | None = Field(
        ge=0,
        description=(
            "Highest durable sequence that a forward tail reader can safely pass as "
            "after_sequence. This can be newer than next_sequence when filters exclude events."
        ),
    )
    has_more: StrictBool


class ListSessionEventHeadsResponse(ApiBaseModel):
    """``ListSessionEventsResponse`` with heads in place of events."""

    session_id: str
    events: list[ApiEventHead]
    order_by: Literal["sequence_asc", "sequence_desc"]
    next_sequence: StrictInt | None = Field(default=None, ge=0)
    scan_through_sequence: StrictInt | None = Field(ge=0)
    has_more: StrictBool


class ApiInteractionSummary(InteractionSummaryEvidence):
    interaction_id: str
    session_id: str
    terminal_event_id: str | None
    terminal_event_sequence: StrictInt | None = Field(default=None, ge=1)
    updated_at: datetime


class ListSessionInteractionsResponse(ApiBaseModel):
    session_id: str
    interactions: list[ApiInteractionSummary]
    next_sequence: StrictInt | None = Field(ge=0)
    has_more: StrictBool


class ApiSessionLedgerReservation(ApiBaseModel):
    """A budget reservation no model call claims; its private id is never published."""

    reservation_id: None = None
    reserved_amount: str | None
    actual_amount: str | None
    currency: str | None
    pricing_state: Literal["priced", "unpriced", "unknown"]
    outcome: Literal["open", "reconciled", "released"]


class ApiSessionModelCall(ApiBaseModel):
    sequence: StrictInt = Field(ge=1)
    timestamp: str
    started_at: str | None = Field(
        default=None,
        description="When the call's request started (its `model.started` event).",
    )
    duration_ms: StrictInt | None = Field(
        default=None, ge=0, description="From the request's start to the call's completion."
    )
    first_output_ms: StrictInt | None = Field(
        default=None,
        ge=0,
        description=(
            "From the request's start to its first streamed text or thinking delta. Null "
            "when the call streamed none, such as a call that only returned tool calls."
        ),
    )
    provider: str | None
    requested_model: str | None
    resolved_model: str | None
    finish_reason: str | None = Field(
        default=None,
        description="Why the call ended, normalized: stop, tool_calls, length, "
        "content_filter, error or unknown.",
    )
    raw_finish_reason: str | None = Field(
        default=None, description="The provider's own finish reason, when it reported one."
    )
    input_tokens: StrictInt | None
    output_tokens: StrictInt | None
    total_tokens: StrictInt | None
    reasoning_tokens: StrictInt | None
    cache_read_tokens: StrictInt | None
    cache_write_tokens: StrictInt | None
    cached_input_tokens: StrictInt | None
    uncached_input_tokens: StrictInt | None
    transcript_cursor: StrictInt | None
    pricing_state: str
    ledger: list[ApiSessionLedgerReservation]
    cost: str | None = Field(
        default=None, description="The call's estimated cost, a decimal string, when priced."
    )
    cost_currency: str | None = None
    cost_state: Literal["priced", "unpriced"] | None = Field(
        default=None, description="Null unless the request carried a price book."
    )
    request_controls: dict[str, StrictStr | StrictInt | StrictFloat] | None = Field(
        default=None,
        description=(
            "The reasoning effort, thinking budget, sampling settings and output-token cap the "
            "call sent, from its `model.started` event. A control that is absent wasn't sent. "
            "Null when the provider adapter doesn't report its controls."
        ),
    )
    echoed_request_controls: dict[str, StrictStr | StrictInt | StrictFloat | None] | None = Field(
        default=None,
        description=(
            "The controls the provider echoed back on its response, where its API returns them. "
            "A null value means the provider echoed the control as null."
        ),
    )
    request_controls_mismatch: list[StrictStr] | None = Field(
        default=None,
        description=(
            "Controls the call sent whose echoed value differs, such as an output cap echoed "
            "as null. Null when the provider echoed nothing."
        ),
    )


class ApiSessionModelCallAggregate(ApiBaseModel):
    model_calls: StrictInt = Field(ge=0)
    model_calls_with_usage: StrictInt = Field(ge=0)
    tool_calls: StrictInt = Field(ge=0)
    usage: AggregateUsageMetrics
    estimated_cost: dict[str, str] | None = Field(
        default=None, description="Priced calls' cost summed per currency, as decimal strings."
    )
    unpriced_calls: StrictInt | None = Field(default=None, ge=0)


class ApiPriceBookIdentity(ApiBaseModel):
    version: str
    generated_at: str


class SessionModelCallsRequest(ApiBaseModel):
    pricing: PriceBook | None = None

    @field_validator("pricing")
    @classmethod
    def validate_pricing(cls, value: PriceBook | None) -> PriceBook | None:
        from cayu.sessions._call_inspection import bounded_price_book

        return bounded_price_book(value)


class SessionModelCallsResponse(ApiBaseModel):
    """`cayu session usage` for one session: pages of calls and unclaimed reservations."""

    session_id: str
    calls: list[ApiSessionModelCall]
    offset: StrictInt = Field(ge=0)
    next_offset: StrictInt | None = Field(ge=0)
    has_more: StrictBool
    total_calls: StrictInt = Field(ge=0)
    unmatched_ledger: list[ApiSessionLedgerReservation]
    unmatched_ledger_total: StrictInt = Field(ge=0)
    unmatched_ledger_next_offset: StrictInt | None = Field(ge=0)
    unmatched_ledger_has_more: StrictBool
    aggregate: ApiSessionModelCallAggregate
    price_book: ApiPriceBookIdentity | None = None


class ApiRunnerCommandSummary(ApiBaseModel):
    """What a runner command ran, without its arguments, as its `runner.exec.started`
    recorded it: program names and one effect class from a fixed table in Cayu. A
    program the table doesn't list is named only when its round's secrets were all
    known up front; otherwise `programs_withheld` is true."""

    programs: list[str]
    effect_class: EffectClass
    programs_withheld: StrictBool


class ApiSessionRunnerCommand(ApiBaseModel):
    """One runner command a tool call ran, from its `runner.exec.completed` event.

    `summary` is what the command ran, when its `runner.exec.started` recorded it.
    `runtime_ms` is how long the Runtime waited for the runner. When the
    runner's backend keeps its own record of the command, such as a sandbox
    broker, `id` is the backend's command id and the times are the backend's:
    `accepted_at` when it took the request, `started_at` when it handed the
    command to the machine that runs it, `finished_at` when the command ended,
    with `backend_ms`, `queue_ms` and `run_ms` between them."""

    id: str | None
    adapter: str | None
    completed_at: str
    runtime_ms: StrictInt | None = Field(ge=0)
    accepted_at: str | None
    started_at: str | None
    finished_at: str | None
    backend_ms: StrictInt | None = Field(ge=0)
    queue_ms: StrictInt | None = Field(ge=0)
    run_ms: StrictInt | None = Field(ge=0)
    summary: ApiRunnerCommandSummary | None = None


class ApiSessionUnfinishedRunnerCommand(ApiBaseModel):
    """A runner command whose `runner.exec.started` has no completion, as for a call
    whose process died mid-command: its runner and what it ran."""

    adapter: str | None
    summary: ApiRunnerCommandSummary | None


class ApiSessionToolCall(ApiBaseModel):
    """One paired tool call. `tool_call_id` is the call's public `tool_call_correlation_id`,
    the value its tool events carry; the private model step, attempt and round are withheld."""

    sequence: StrictInt = Field(ge=1)
    tool: str | None
    tool_call_id: str | None
    model_step_id: None = None
    model_attempt_id: None = None
    tool_round_id: None = None
    parallel_round_width: StrictInt = Field(ge=1)
    arguments_state: str | None
    argument_summary: str
    started_at: str | None
    completed_at: str | None
    duration_ms: StrictInt | None = Field(ge=0)
    status: str
    approval_state: str | None
    rendered_content_bytes: StrictInt | None = Field(ge=0)
    structured_result_bytes: StrictInt | None = Field(ge=0)
    artifact_bytes: StrictInt | None = Field(ge=0)
    returned: StrictInt | None = Field(ge=0)
    truncated: StrictBool | None
    runner_commands: list[ApiSessionRunnerCommand] = Field(default_factory=list)
    unfinished_runner_commands: list[ApiSessionUnfinishedRunnerCommand] = Field(
        default_factory=list
    )


class SessionTimingResponse(SessionTiming):
    """`cayu session show`'s time breakdown for one session; see `SessionTiming`."""

    session_id: str


class ApiEnvironmentAllocation(ApiBaseModel):
    """An `EnvironmentAllocationEvidence` without its private allocation id and what the
    provider calls the sandbox; ``resource_named`` says whether the store has the latter."""

    environment_name: str | None
    factory_type: str | None
    provider: str | None
    adapter_generation: str | None
    resource_named: StrictBool
    prepared_at: datetime | None
    acknowledged_at: datetime | None
    disposal: AllocationDisposal
    disposal_proof: AllocationDisposalProof | None
    ended_at: datetime | None


class ApiEnvironmentBinding(ApiBaseModel):
    """An `EnvironmentBindingEvidence` without its private generation id."""

    environment_name: str | None
    binding_type: str | None
    bind: Settlement
    outcome: str | None
    finalization: Settlement
    copy_back: CopyBackOutcome
    copied_files: int | None
    copied_bytes: int | None
    deleted_files: int | None
    allocation_action: str | None
    started_at: datetime | None
    finalized_at: datetime | None


class SessionEnvironmentsResponse(ApiBaseModel):
    """`cayu session environments` for one session; see `SessionEnvironmentEvidence`."""

    session_id: str
    session_start_stored: StrictBool
    allocations: list[ApiEnvironmentAllocation]
    bindings: list[ApiEnvironmentBinding]


class ApiRuntimeTimingCall(ApiBaseModel):
    """One tool call of a timed round, named by its public `tool_call_correlation_id`."""

    tool_call_id: str
    tool_name: str
    phases: list[RuntimePhaseTiming]
    tool_effect_completed_at: datetime | None = None
    tool_terminal_staged_at: datetime | None = None
    tool_terminal_publication_started_at: datetime | None = None


class ApiRuntimeTimingRecord(ApiBaseModel):
    """A `ToolRoundTiming` or `ModelStepPreparationTiming` without its private ids.

    ``kind`` says which. A preparation record has no ``calls``, ``recovered`` or
    ``calls_truncated``; ``after_tool_round`` says whether it followed a tool round.
    """

    kind: Literal["tool_round", "model_step_preparation"]
    started_at: datetime
    completed_at: datetime
    duration_seconds: float = Field(ge=0)
    incomplete: StrictBool
    phases: list[RuntimePhaseTiming]
    after_tool_round: StrictBool | None = None
    recovered: StrictBool | None = None
    calls_truncated: StrictInt | None = Field(default=None, ge=0)
    calls: list[ApiRuntimeTimingCall] | None = None


class ApiRuntimeTimingProcess(ApiBaseModel):
    """The process that answered, by the opaque id its session executions carry."""

    owner_id: str


class ApiRuntimeTimingSessionExecution(ApiBaseModel):
    """Where the session runs now, from its execution presence (`GET .../state`)."""

    state: str
    owner_id: str | None
    in_this_process: StrictBool


class ApiRuntimeTimingRecorder(ApiBaseModel):
    """This process's recorder: whether it records, how many recent records it keeps for
    all sessions together, and its delivery counters."""

    enabled: StrictBool
    recent_capacity: StrictInt = Field(ge=0)
    recent_records: StrictInt = Field(ge=0)
    queued_records: StrictInt = Field(ge=0)
    dropped_records: StrictInt = Field(ge=0)
    failed_deliveries: StrictInt = Field(ge=0)


class SessionRuntimeTimingResponse(ApiBaseModel):
    """`cayu session runtime-timing`: the recent runtime timing records one process holds.

    The records live in the memory of the process that ran the rounds and steps, so this
    covers only work that ran in the process that answered, since it started, and only
    while its bounded recent buffer still holds them.
    """

    session_id: str
    scope: Literal["process"] = "process"
    process: ApiRuntimeTimingProcess
    session_execution: ApiRuntimeTimingSessionExecution
    recorder: ApiRuntimeTimingRecorder
    limit: StrictInt = Field(ge=1)
    records: list[ApiRuntimeTimingRecord]


class SessionToolCallsResponse(ApiBaseModel):
    """`cayu session tools` for one session: a page of paired tool calls."""

    session_id: str
    calls: list[ApiSessionToolCall]
    offset: StrictInt = Field(ge=0)
    next_offset: StrictInt | None = Field(ge=0)
    has_more: StrictBool
    total_calls: StrictInt = Field(ge=0)


class ApiStructuredOutputPart(ApiBaseModel):
    # Transcript readers consume extensible records; storage's Message part
    # remains closed and is validated before this read-only response projection.
    model_config = ConfigDict(extra="allow")

    type: Literal["structured_output"] = "structured_output"
    name: str | None
    output: Any


class ApiTranscriptMessage(ApiBaseModel):
    index: StrictInt = Field(ge=0)
    interaction_id: str | None
    role: str
    content: list[ApiStructuredOutputPart | dict[str, Any]]


class SessionTranscriptResponse(ApiBaseModel):
    session_id: str
    messages: list[ApiTranscriptMessage]
    offset: StrictInt = Field(ge=0)
    next_offset: StrictInt = Field(ge=0)
    has_more: StrictBool
    total_messages: StrictInt = Field(ge=0)


class ApiTaskRetryPolicy(ApiBaseModel):
    max_attempts: StrictInt = Field(ge=1, le=100)
    max_elapsed_seconds: StrictFloat | None
    max_total_tokens: StrictStr | None
    max_estimated_cost: Decimal | None = Field(gt=0)
    cost_currency: str
    initial_backoff_seconds: StrictFloat = Field(ge=0)
    backoff_multiplier: StrictFloat = Field(ge=1)
    max_backoff_seconds: StrictFloat = Field(ge=0)


class ApiTaskRetrySeries(ApiBaseModel):
    series_id: str
    causal_budget_id: str
    attempt: StrictInt = Field(ge=1, le=100)
    policy: ApiTaskRetryPolicy
    started_at: str
    cumulative_tokens: StrictStr
    cumulative_estimated_cost: Decimal = Field(ge=0)
    attempts_remaining: StrictInt = Field(ge=0, le=99)
    tokens_remaining: StrictStr | None
    estimated_cost_remaining: Decimal | None = Field(ge=0)
    elapsed_deadline: str | None
    disposition: str
    predecessor_task_id: str | None
    successor_task_id: str | None
    next_eligible_at: str | None


class ApiTaskSchedulePolicy(ApiBaseModel):
    expires_at: str | None
    misfire_policy: Literal["fire_once", "skip"]
    misfire_grace_seconds: StrictInt


class ApiTaskScheduleState(ApiBaseModel):
    schema_version: Literal[1]
    revision: StrictInt
    policy: ApiTaskSchedulePolicy
    admitted_at: str | None


class ApiTaskScheduleReceipt(ApiBaseModel):
    task_id: str
    operation_id: str
    expected_revision: StrictInt
    schedule: ApiTaskScheduleState
    available_at: str
    committed_at: str
    type: Literal[
        "task.rescheduled", "task.schedule_cancelled", "task.schedule_cancellation_requested"
    ]


class ApiTaskScheduleEvent(ApiBaseModel):
    task_id: str
    sequence: StrictInt
    type: TaskScheduleEventType
    revision: StrictInt
    occurred_at: str
    available_at: str
    policy: ApiTaskSchedulePolicy
    invocation_id: str
    operation_id: str | None


class ApiTaskListItem(ApiBaseModel):
    graph_id: str | None
    prerequisite_task_ids: list[str]
    concurrency_key: str | None = None
    id: str
    type: str
    title: str | None
    description: str | None
    status: str
    status_reason: str | None
    status_payload: dict[str, Any] | None
    # The ``code`` of the task's error only; the error itself is in the task's detail.
    error_code: str | None = Field(default=None, min_length=1, max_length=TASK_ERROR_CODE_MAX_CHARS)
    error_summary: str | None = Field(
        default=None,
        min_length=1,
        max_length=TASK_ERROR_SUMMARY_MAX_CHARS,
        description=(
            "Why the task failed, in one line: the error's type and the first line of its "
            'message, such as "GitError: couldn\'t find remote ref refs/pull/217/head". '
            f"Redacted like the detail's error, then cut to {TASK_ERROR_SUMMARY_MAX_CHARS} "
            "characters with an ellipsis. "
            "Null when the task has no error or the error has no type or message; the full "
            "error is in the task's detail."
        ),
    )
    session_id: str | None
    parent_task_id: str | None
    assigned_agent_name: str | None
    available_at: str | None
    worker_id: str | None
    lease_expires_at: str | None
    created_at: str
    updated_at: str
    completed_at: str | None
    retry_series: ApiTaskRetrySeries | None
    schedule: ApiTaskScheduleState | None
    restarts_after_stop: bool = Field(
        default=False,
        description=(
            "Whether the task runs again, from the steps it saved, when the worker holding it "
            "is stopped: it was created restartable and allows a restart after worker loss."
        ),
    )


class ApiTaskIndex(ApiBaseModel):
    items: list[ApiTaskListItem]
    total_count: AggregateCount
    counts_by_status: TaskStatusCounts
    next_cursor: str | None
    as_of: datetime


class ApiTaskInvocation(ApiBaseModel):
    schema_version: Literal[1]
    origin: ApiInvocationOrigin
    root_invocation_id: UUID4
    root_session_id: str | None
    source: TaskExecutionSource


class ApiTaskWaitsFor(ApiBaseModel):
    id: str
    type: str
    status: str
    worker_id: str | None


class ApiTaskDetail(ApiTaskListItem):
    invocation: ApiTaskInvocation
    input: dict[str, Any]
    result: dict[str, Any] | None
    error: dict[str, Any] | None
    metadata: dict[str, Any]
    started_at: str | None
    first_started_at: str | None = Field(
        default=None,
        description=(
            "When the work first started, for a task that was restarted or put off since; "
            "`started_at` is then the latest run's start."
        ),
    )
    waits_for: ApiTaskWaitsFor | None = Field(
        default=None,
        description=(
            "The task a pending one waits for because of its concurrency key: the one a "
            "worker holds the key for, or for a queued dispatch the earliest unfinished "
            "dispatch of its session. Its `type` is its queue. Only `GET /api/tasks/{task_id}` "
            "reads it; elsewhere it is null."
        ),
    )
    task_group_id: str | None = Field(
        default=None,
        description=(
            "The task group containing this task (member, finalizer, or retry descendant), if "
            "any. Only `GET /api/tasks/{task_id}` reads it; elsewhere it is null."
        ),
    )


class ApiRequestCharge(ApiBaseModel):
    """One call under one budget limit whose charge didn't come with its answer."""

    reservation_id: str
    request_id: str
    provider: str
    model: str
    session_id: str
    agent: str
    called_at: datetime
    limit_id: str
    window: str
    currency: str
    #: What it settled at, and counts for while nobody has given an amount.
    held: Decimal
    #: What the provider or a person said it was charged.
    charged: Decimal | None
    counted: Decimal
    outcome: Literal["pending", "reported", "unavailable", "other_currency", "by_hand"]
    #: Whether a person can still say what it was charged.
    open: StrictBool
    settled_by: str | None
    reason: str | None


class ApiRequestChargePage(ApiBaseModel):
    calls: list[ApiRequestCharge]
    next_cursor: str | None


class RequestChargeRef(ApiBaseModel):
    """`POST /api/budgets/request-charges/ask`: the call to ask its provider about."""

    reservation_id: str
    request_id: str


class RequestChargeSettleRequest(RequestChargeRef):
    """`POST /api/budgets/request-charges/settle`: what one call was charged."""

    #: In the limit's currency. ``null`` leaves the call at what it holds, for good.
    amount: Decimal | None = Field(ge=0)
    reason: str


class ApiRequestChargeSettlement(ApiBaseModel):
    """The amount that stands. ``changed`` is false when it was given before."""

    model_config = ConfigDict(extra="forbid", from_attributes=True)

    changed: StrictBool
    amount: Decimal
    outcome: Literal["reported", "unavailable", "other_currency", "by_hand"]
    settled_by: str | None
    reason: str | None


class TaskFailureScrubRequest(ApiBaseModel):
    """`POST /api/tasks/{task_id}/scrub-error`: report what would change without writing."""

    dry_run: StrictBool = False


class TaskFailureSweepRequest(ApiBaseModel):
    """`POST /api/tasks/scrub-errors`: one page of the store-wide scrub."""

    dry_run: StrictBool = False
    #: Continue after this task id, the previous page's ``next_after_task_id``.
    after_task_id: Annotated[str, StringConstraints(min_length=1)] | None = None
    limit: StrictInt = Field(default=100, ge=1, le=100)


class ApiTaskFailureScrub(ApiBaseModel):
    """What scrubbing one task's failure text changed; never the text itself."""

    task_id: str
    #: Whether the store wrote the change. False on a dry run, a skip or nothing to mask.
    applied: StrictBool
    dry_run: StrictBool
    #: Fields whose text the redaction masked: ``error``, ``status_payload.error``.
    fields: list[str]
    #: Text values masked in the task.
    masked_values: StrictInt = Field(ge=0)
    #: Stored receipt copies of the task rewritten with it.
    receipts: StrictInt = Field(ge=0)
    #: Why the task was left unchanged: ``leased`` (a worker holds it), ``session_failure``
    #: (its error is a session's recorded runtime failure, bound by the session's events) or
    #: ``cancellation_reconciliation`` (a reconciliation receipt binds a digest of it).
    skipped_reason: Literal["leased", "session_failure", "cancellation_reconciliation"] | None


class ApiTaskFailureSweep(ApiBaseModel):
    """One page of the store-wide scrub: the tasks it changed, would change or skipped."""

    dry_run: StrictBool
    #: Tasks with stored failure text this page examined.
    examined: StrictInt = Field(ge=0)
    tasks: list[ApiTaskFailureScrub]
    #: Pass as ``after_task_id`` for the next page; null when the sweep is done.
    next_after_task_id: str | None


class ApiKnowledgeEntryBase(ApiBaseModel):
    entry_id: str
    revision: StrictInt = Field(ge=1, le=MAX_KNOWLEDGE_REVISION)
    namespace: str
    kind: str
    visibility: str
    status: str
    title: str | None
    labels: dict[str, str]
    aspects: list[str]
    impact_targets: list[str]
    source_type: str | None
    source_uri: str | None
    source_id: str | None
    created_by_type: str
    created_by: str | None
    created_at: str
    updated_at: str
    importance: Decimal | None
    importance_source: str | None
    confidence: Decimal | None
    confidence_asked_for: Decimal | None = Field(
        default=None,
        description=(
            "The confidence the entry's writer asked for, where the evidence lowered it to "
            "`confidence`; null when it wasn't lowered."
        ),
    )


class ApiKnowledgeListItem(ApiKnowledgeEntryBase):
    chunk_count: StrictInt = Field(ge=0)
    text_preview: str = Field(
        description=(
            "The start of the entry's text, whether or not it has a title: at most 200 "
            "characters, cut on a word boundary and ending with an ellipsis when cut. The "
            "text is redacted whole before it is cut."
        )
    )
    text: str | None = Field(
        default=None,
        description=(
            "With `text=true`: the entry's whole text, redacted, as its detail route "
            "returns it; null without it, or when `text_omitted`."
        ),
    )
    text_omitted: StrictBool = Field(
        default=False,
        description=(
            "With `text=true`: the entry's text alone exceeds the page's byte bound, so it "
            "is left out; read it from the entry's detail route."
        ),
    )
    expires_at: str | None = Field(default=None, description="With `text=true`.")
    basis: list[ApiKnowledgeBasisItem] | None = Field(
        default=None,
        description=("With `text=true`: what the revision rests on, as the detail route gives it."),
    )
    valid_until: str | None = Field(default=None, description="With `text=true`.")
    last_confirmed_at: str | None = Field(default=None, description="With `text=true`.")


class ApiReviewedKnowledgeEntry(ApiKnowledgeEntryBase):
    text_preview: str
    #: The reason the keep or drop recorded, redacted; null when none was recorded.
    reason: str | None = None
    #: Keeping a correction a knowledge check proposed: the proposal's id. The entry is
    #: then the one it corrected, at the revision the correction became; archived when the
    #: proposal asked to retire it.
    kept_correction: str | None = None


class ApiKeptKnowledgeItem(ApiKnowledgeListItem):
    specialist: str | None
    source_session_id: str | None
    kept_by: str | None
    kept_at: datetime | None
    kept_by_kind: Literal["reviewer", "policy"] | None
    attribution_unavailable_reason: Literal["not_recorded", "unsupported"] | None
    lookups: str | None
    last_used_at: datetime | None


class KeptKnowledgeListResponse(ApiBaseModel):
    entries: list[ApiKeptKnowledgeItem]
    next_cursor: str | None
    text_included: StrictBool = Field(
        default=False,
        description="Whether the rows carry their whole text (`text=true`).",
    )
    total_count: None = None
    usage_through_sequence: StrictInt | None
    usage_unavailable_reason: Literal["access_limited", "unsupported", "source_incomplete"] | None


class ApiArchivedKnowledgeItem(ApiKnowledgeListItem):
    """An archived entry: a kept entry archived, or a proposal dropped."""

    decision: Literal["archive", "drop"] | None = Field(
        description=(
            "The reviewed decision the archived revision records: `archive` for a kept "
            "entry archived with a reason or an Idempotency-Key, `drop` for a proposal "
            "dropped that way; null when it records none (archived by revision alone)."
        )
    )
    decided_by: str | None = Field(description="The reviewer the decision records.")
    #: The reason the decision records, redacted; null when none was recorded.
    reason: str | None


class ArchivedKnowledgeListResponse(ApiBaseModel):
    entries: list[ApiArchivedKnowledgeItem]
    next_cursor: str | None
    text_included: StrictBool = Field(
        default=False,
        description="Whether the rows carry their whole text (`text=true`).",
    )


#: The longest reason a knowledge review decision (keep, drop or retire) records.
KNOWLEDGE_REVIEW_REASON_MAX_CHARS = 4096


class _KnowledgeReviewReason(ApiBaseModel):
    reason: str | None = Field(default=None, max_length=KNOWLEDGE_REVIEW_REASON_MAX_CHARS)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str | None) -> str | None:
        return None if value is None else require_durable_nonblank(value, "reason")


class KnowledgeReviewDecisionRequest(_KnowledgeReviewReason):
    """An optional body for `approve` and `reject`: why the reviewer decided so, and
    optionally which revision they read."""

    expected_revision: StrictInt | None = Field(default=None, ge=1, le=MAX_KNOWLEDGE_REVISION)


class RetireKnowledgeResponse(ApiBaseModel):
    entry_id: str
    revision: StrictInt = Field(ge=1, le=MAX_KNOWLEDGE_REVISION)
    status: Literal["archived"]
    #: The reason recorded with the retirement, redacted; null when none was given.
    reason: str | None = None


class RetireKnowledgeRequest(_KnowledgeReviewReason):
    """Which kept revision to retire, and optionally why.

    ``expected_revision`` fences the retirement to the revision the caller saw. It may
    be left out only together with a ``reason`` or an ``Idempotency-Key``: that retirement
    is recorded with its reviewer, and a retry under the same key replays it.
    """

    expected_revision: StrictInt | None = Field(default=None, ge=1, le=MAX_KNOWLEDGE_REVISION)


class PruneExpiredKnowledgeRequest(ApiBaseModel):
    """Remove knowledge entries past their ``expires_at``, or with ``dry_run`` count them."""

    dry_run: StrictBool


class PruneExpiredKnowledgeResponse(ApiBaseModel):
    dry_run: bool
    #: Entries removed, or with ``dry_run`` the entries a prune now would remove.
    expired_entries: StrictInt = Field(ge=0)


#: The most text one added knowledge entry may hold, in UTF-8 bytes.
ADD_KNOWLEDGE_TEXT_MAX_BYTES = 512 * 1024


#: Why each knowledge date refuses a number; the server answers these messages as they are.
KNOWLEDGE_DATE_ERRORS = {
    name: f"{name} must be an ISO 8601 time with a timezone."
    for name in ("valid_until", "observed_at")
}


def _written_time(
    value: object, read: ValidatorFunctionWrapHandler, field_name: str
) -> datetime | None:
    """``value`` as Pydantic reads it, unless it read a number as seconds since 1970."""

    parsed = read(value)
    # Pydantic reads text as a date only when it starts like one, and else as a number.
    if isinstance(value, int | float) or (
        isinstance(value, str) and re.match(r"[0-9]{4}-[0-9]{2}-", value) is None
    ):
        raise ValueError(KNOWLEDGE_DATE_ERRORS[field_name])
    return parsed


class ApiKnowledgeBasisItem(ApiBaseModel):
    """One thing a knowledge entry rests on, as it was when observed."""

    kind: StrictStr = Field(
        description="The application's word for the source, such as file, symbol or reference_row."
    )
    reference: StrictStr = Field(description="Which one: a path, name, key or URL.")
    fingerprint: StrictStr | None = Field(
        default=None,
        description=(
            "The version observed (a commit, content hash, ETag or updated-at value); null "
            "when the source has none."
        ),
    )
    observed_at: datetime | None = Field(
        default=None,
        description=(
            "When it was observed, not in the future; on an added entry, defaults to when "
            "it is added."
        ),
    )

    @field_validator("observed_at", mode="wrap")
    @classmethod
    def refuse_number_as_observed_at(
        cls, value: object, read: ValidatorFunctionWrapHandler
    ) -> datetime | None:
        return _written_time(value, read, "observed_at")

    @field_validator("observed_at")
    @classmethod
    def validate_observed_at(cls, value: datetime | None) -> datetime | None:
        # A future time would outrank every real recheck of the source until it passed.
        if value is not None and value.tzinfo is not None:
            _require_not_future(value, "observed_at")
        return value


class AddKnowledgeRequest(ApiBaseModel):
    """One knowledge entry an operator adds (`POST /api/knowledge`).

    The entry goes through the same store rules as the library's own writes: the
    application's knowledge scope decides the namespaces and labels it may have, and a
    scope with ``session_label_keys`` refuses an entry without each of those labels.
    ``status`` is ``active`` (kept, so knowledge search finds it now) or ``pending`` (a
    proposal that waits for someone else to keep or drop it).
    """

    text: StrictStr = Field(min_length=1)
    kind: StrictStr | None = None
    title: StrictStr | None = None
    namespace: StrictStr | None = None
    labels: dict[StrictStr, StrictStr] = Field(default_factory=dict)
    source_uri: StrictStr | None = None
    status: Literal["active", "pending"] = "active"
    basis: list[ApiKnowledgeBasisItem] = Field(
        default_factory=list,
        max_length=MAX_KNOWLEDGE_BASIS_ITEMS,
        description="What the entry rests on, so it can be rechecked when those change.",
    )
    valid_until: datetime | None = Field(
        default=None,
        description=(
            "Until when the entry is expected to hold. Unlike an expiry it isn't hidden "
            "after it; it is only rechecked."
        ),
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = require_durable_nonblank(value, "text")
        if len(value.encode("utf-8")) > ADD_KNOWLEDGE_TEXT_MAX_BYTES:
            raise ValueError(f"text must be at most {ADD_KNOWLEDGE_TEXT_MAX_BYTES} UTF-8 bytes")
        return value

    @field_validator("valid_until", mode="wrap")
    @classmethod
    def refuse_number_as_valid_until(
        cls, value: object, read: ValidatorFunctionWrapHandler
    ) -> datetime | None:
        return _written_time(value, read, "valid_until")


class AddKnowledgeResponse(ApiKnowledgeEntryBase):
    chunk_count: StrictInt = Field(ge=1)
    text_preview: str
    #: False when the same entry (text, kind, namespace, labels and fields) already
    #: existed, so the request changed nothing.
    created: StrictBool


class PendingKnowledgeListResponse(ApiBaseModel):
    entries: list[ApiKnowledgeListItem]
    next_cursor: str | None
    text_included: StrictBool = Field(
        default=False,
        description="Whether the rows carry their whole text (`text=true`).",
    )
    truncated: StrictBool
    limit: StrictInt = Field(ge=1)
    max_bytes: StrictInt = Field(ge=1)
    total_entries_known: StrictInt = Field(ge=0)


class ApiKnowledgeClusterEntry(ApiKnowledgeEntryBase):
    text_preview: str = Field(
        description="The start of the entry's text, redacted, as in the pending list."
    )
    sources: StrictInt = Field(
        ge=1, description="How many sessions the entry records as its sources."
    )


class ApiKnowledgeProposalCluster(ApiBaseModel):
    sources: StrictInt = Field(ge=1, description="The members' sources, together.")
    members: list[ApiKnowledgeClusterEntry] = Field(
        description="Similar pending proposals, most sources first."
    )
    similar_kept: list[ApiKnowledgeClusterEntry] = Field(
        description="Kept entries the proposals resemble, most similar first."
    )


class PendingKnowledgeClustersResponse(ApiBaseModel):
    clusters: list[ApiKnowledgeProposalCluster] = Field(
        description="Every pending proposal read, in exactly one cluster, most sources first."
    )
    pending_compared: StrictInt = Field(ge=0)
    kept_compared: StrictInt = Field(ge=0)
    truncated: StrictBool = Field(
        description="More pending proposals exist than were read; narrow the filters."
    )


class ApiKnowledgeChunk(ApiBaseModel):
    chunk_id: str
    entry_id: str
    entry_revision: StrictInt = Field(ge=1, le=MAX_KNOWLEDGE_REVISION)
    chunk_index: StrictInt = Field(ge=0)
    text: str
    content_hash: str | None
    source_uri: str | None
    metadata: dict[str, Any]


class ApiKnowledgeConfirmer(ApiBaseModel):
    """Who or what confirmed a knowledge revision still holds."""

    type: Literal["app", "user", "model", "system"] = Field(
        description=(
            "user for a person, system for the registered knowledge checks, model when an "
            "agent's recheck was one of them, app for the application's own code."
        )
    )
    identity: StrictStr = Field(
        description=(
            "The person's identity as recorded for them, knowledge-checks for the "
            "registered checks, or whatever name the application gave."
        )
    )
    checks: list[StrictStr] = Field(
        default_factory=list,
        description="The ids of the checks that ran and found the revision still correct.",
    )


class ApiKnowledgeEvidence(ApiBaseModel):
    """One record of what speaks for or against a knowledge revision."""

    role: Literal["contradicting", "supporting", "origin"]
    source_type: StrictStr
    source_id: StrictStr | None = Field(
        description="Null, with source_uri and source_revision, when the source is a session."
    )
    source_uri: StrictStr | None
    source_revision: StrictStr | None
    source_kept: StrictBool | None = Field(
        default=None,
        description=(
            "Whether the knowledge entry it names is a kept one now, so that "
            "`GET /knowledge/kept/{entry_id}` has it: false for an archived or pending entry "
            "and for one created since under the same id. Null for any other source."
        ),
    )
    disposition: Literal["live", "detached", "retained"]
    created_at: StrictStr


class ApiChangedKnowledge(ApiBaseModel):
    """The entry a proposal would revise or retire, at the revision it was proposed for."""

    entry_id: StrictStr
    revision: StrictInt = Field(ge=1)
    kept: StrictBool = Field(description="Whether the entry is still kept, and not archived since.")
    confidence: Decimal | None
    confidence_asked_for: Decimal | None = Field(
        description="Where the evidence lowered `confidence`; null when it wasn't lowered."
    )
    evidence: list[ApiKnowledgeEvidence] | None = Field(
        description=(
            "That revision's evidence the caller may see, what contradicts it first; null when "
            "the store can't say."
        )
    )


class ApiKnowledgeEarlierDrop(ApiBaseModel):
    """The reviewed drop of an entry that was proposed again since."""

    revision: StrictInt = Field(ge=1, description="The archived revision that records it.")
    decided_by: str | None = Field(
        description="Null where only that reviewer or a full-access caller may know."
    )
    decided_at: str
    reason: str | None = Field(
        description="The reviewer's reason, redacted; null for none or where it's withheld."
    )


class PendingKnowledgeDetailResponse(ApiKnowledgeEntryBase):
    content_redacted: Literal[True]
    text: str
    metadata: dict[str, Any]
    expires_at: str | None
    basis: list[ApiKnowledgeBasisItem] = Field(
        default_factory=list,
        description=(
            "What the revision rests on, with the fingerprints its latest confirmation "
            "refreshed; empty when it doesn't say."
        ),
    )
    valid_until: str | None = None
    last_confirmed_at: str | None = Field(
        default=None,
        description="When the revision was last confirmed to hold, written or since.",
    )
    last_confirmed_by: ApiKnowledgeConfirmer | None = Field(
        default=None,
        description=(
            "Who or what made the confirmation last_confirmed_at comes from; null when that "
            "time was written with the revision or the confirmation names no one."
        ),
    )
    evidence: list[ApiKnowledgeEvidence] | None = Field(
        default=None,
        description=(
            "The revision's evidence the caller may see, what contradicts it first; null when "
            "the store can't say."
        ),
    )
    changes: ApiChangedKnowledge | None = Field(
        default=None,
        description=(
            "For a pending proposal to revise or retire an entry: that entry. Null for every "
            "other entry, and when that one was deleted or the caller may not read it."
        ),
    )
    merges: list[MergedKnowledgeNote] | None = Field(
        default=None,
        description=(
            "For a merge a maintenance pass proposed: the notes it was made from. Null for "
            "every other entry."
        ),
    )
    dropped_before: ApiKnowledgeEarlierDrop | None = Field(
        default=None,
        description=(
            "For a pending entry: set when a reviewer dropped the same entry and it was "
            "proposed again."
        ),
    )
    chunks: list[ApiKnowledgeChunk]
    chunk_limit: StrictInt = Field(ge=1)
    chunk_max_bytes: StrictInt = Field(ge=1)


class ApiKnowledgeCheckRef(ApiBaseModel):
    """A registered knowledge check, and the triggers it takes a revision on."""

    id: StrictStr
    title: StrictStr | None = None
    version: StrictStr
    # `cayu.knowledge.checks.KnowledgeCheckTrigger`'s values, spelled out to keep this
    # module light; a test holds the two equal.
    triggers: list[Literal["at_use", "scheduled", "on_change"]] = Field(default_factory=list)


class ApiKnowledgeCheckStanding(ApiBaseModel):
    """Which of the application's registered checks judge a kept entry's current revision,
    and whether the registry exempts it (on every trigger, or only at use)."""

    registered: StrictInt = Field(ge=0)
    exempt: StrictBool
    exempt_at_use: StrictBool
    applying: list[ApiKnowledgeCheckRef]
    undecided: list[ApiKnowledgeCheckRef] = Field(
        description="Checks whose `applies` failed, which the runner treats as applying."
    )


class KeptKnowledgeDetailResponse(PendingKnowledgeDetailResponse):
    """One kept entry (`GET /api/knowledge/{entry_id}`), shaped like a pending one, with
    where it stands with the application's registered checks."""

    checks: ApiKnowledgeCheckStanding | None = None


class ArchivedKnowledgeDetailResponse(PendingKnowledgeDetailResponse):
    """One archived entry (`GET /api/knowledge/archived/{entry_id}`), shaped like a pending
    one; its ``metadata`` holds the reviewed decision that archived it, if any."""


STREAMING_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "description": (
            "Server-Sent Events stream. Each runtime event is emitted as an SSE frame "
            "whose `data:` value is a JSON SseEventEnvelope. A classified terminal "
            "runtime or observer condition is emitted as `event: error` with a "
            "SseErrorEnvelope payload."
        ),
        "content": {
            SSE_CONTENT_TYPE: {
                "schema": {
                    "type": "string",
                    "description": (
                        "SSE stream. Runtime `data:` frames contain SseEventEnvelope JSON; "
                        "`event: error` frames contain SseErrorEnvelope JSON."
                    ),
                }
            }
        },
    },
    404: {
        "description": "The replay session or mutation target does not exist.",
        "model": ApiErrorResponse,
    },
    409: {
        "description": (
            "The replay event marker is unknown or the mutation conflicts with "
            "the current session state."
        ),
        "model": ApiErrorResponse,
    },
    500: {
        "description": "The mutation could not open an accepted durable stream.",
        "model": ApiErrorResponse,
    },
}

BOUNDED_STREAMING_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    **STREAMING_ENDPOINT_RESPONSES,
    403: {
        "description": "The authenticated role or application policy forbids this operation.",
        "model": ApiErrorResponse | RoleForbiddenResponse,
    },
    413: {
        "description": "The control-plane request exceeds its encoded byte limit.",
        "model": ApiErrorResponse,
    },
}

SESSION_FOLLOW_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "description": (
            "Read-only Server-Sent Events stream of one session's durable events. "
            "Each event is an SSE frame with an `id:` marker and a JSON "
            "SseEventEnvelope `data:` value. Heartbeats are SSE comment lines. "
            "After the session's terminal event the stream sends `event: end` "
            "with a SseSessionFollowEndEnvelope and closes. A classified observer "
            "condition is emitted as `event: error` with a SseErrorEnvelope payload."
        ),
        "content": {
            SSE_CONTENT_TYPE: {
                "schema": {
                    "type": "string",
                    "description": (
                        "SSE stream. Event `data:` frames contain SseEventEnvelope JSON; "
                        "`event: end` frames contain SseSessionFollowEndEnvelope JSON; "
                        "`event: error` frames contain SseErrorEnvelope JSON."
                    ),
                }
            }
        },
    },
    404: {
        "description": "The session does not exist.",
        "model": ApiErrorResponse,
    },
    409: {
        "description": "The Last-Event-ID event marker is unknown in this session.",
        "model": ApiErrorResponse,
    },
    429: {
        "description": (
            "The caller or session already holds the configured maximum number of "
            "follow streams. Retry after the `Retry-After` header."
        ),
        "model": ApiErrorResponse,
    },
}

SESSION_STATE_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    304: {
        "description": ("The session state is unchanged from the `If-None-Match` entity tag."),
    },
}

RUN_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    **BOUNDED_STREAMING_ENDPOINT_RESPONSES,
    400: {
        "description": (
            "The authenticated caller identity cannot be represented as durable "
            "invocation provenance."
        ),
        "model": ApiErrorResponse,
    },
}


ARTIFACT_ENDPOINT_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {
        "description": "The requested artifact store or artifact does not exist.",
        "model": ApiErrorResponse,
    },
    409: {
        "description": "Registered artifact-store identifiers are not unique.",
        "model": ApiErrorResponse,
    },
    500: {
        "description": "An artifact store is misconfigured or returned invalid data.",
        "model": ApiErrorResponse,
    },
    503: {
        "description": "An artifact store is unavailable.",
        "model": ApiErrorResponse,
    },
}


ARTIFACT_CONTENT_ENDPOINT_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "description": (
            "Complete artifact bytes. The response Content-Type reflects validated stored "
            "artifact metadata."
        ),
        "content": {
            "application/octet-stream": {
                "schema": {
                    "type": "string",
                    "format": "binary",
                }
            }
        },
        "headers": {
            "Content-Disposition": {
                "description": "Sanitized inline or attachment disposition and filename.",
                "schema": {"type": "string"},
            },
            "X-Content-Type-Options": {
                "description": "Always nosniff.",
                "schema": {"type": "string", "enum": ["nosniff"]},
            },
            "X-Cayu-Artifact-Id": {
                "description": "Sanitized artifact identifier.",
                "schema": {"type": "string"},
            },
            "X-Cayu-Artifact-Store-Id": {
                "description": "Sanitized artifact-store identifier.",
                "schema": {"type": "string"},
            },
            "Cache-Control": {
                "description": "Prevents authenticated artifact bytes from being cached.",
                "schema": {"type": "string", "enum": ["private, no-store"]},
            },
        },
    },
    413: {
        "description": "Artifact exceeds the direct content response limit.",
        "model": ApiErrorResponse,
    },
    **ARTIFACT_ENDPOINT_ERROR_RESPONSES,
}
