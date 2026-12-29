from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import math
import re
import traceback
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from threading import Lock
from typing import TYPE_CHECKING, Any, Final, Protocol, cast, get_args
from uuid import uuid4
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from cayu._exception_groups import exception_tree_contains
from cayu._owner_cancellation import SignedTimeout
from cayu._task_wait import capture_awaitable_outcome
from cayu._validation import (
    MAX_PORTABLE_JSON_INTEGER,
    copy_durable_metadata,
    require_durable_clean_nonblank,
    require_durable_text,
)
from cayu._workspace_mutation import WorkspaceMutationSettlementError
from cayu.applications import CayuApp
from cayu.artifacts.base import (
    ArtifactListResult,
    ArtifactMetadata,
    ArtifactScope,
    copy_artifact_read_result,
)
from cayu.budgets.pricing import PriceBook
from cayu.budgets.usage import (
    SessionUsageSummary,
    session_usage_summary_payload,
)
from cayu.deadlines import ExecutionDeadline, execution_deadline_scope
from cayu.evals._admission import admission_scope, current_launch_admission
from cayu.evals._exception_diagnostics import workflow_exception_diagnostic
from cayu.evals._execution_profile_errors import EvalExecutionProfileChangedError
from cayu.evals._memory_attribution import (
    eval_memory_attribution_evidence_from_trajectory,
)
from cayu.evals._process_progress import (
    observe_eval_session,
    observe_eval_trial,
    observe_eval_trial_result,
)
from cayu.evals._workflow_child_lifecycle import (
    _check_workflow_child_lifecycle,
    _WorkflowChildLifecycle,
)
from cayu.evals._workspace_fixture_trials import (
    prepared_workspace_fixture,
    require_workspace_fixtures_ready,
)
from cayu.evals.assertions import EvalAssertion
from cayu.evals.capacity import EVAL_MAX_CONCURRENCY, EvalExecutionCapacity
from cayu.evals.capture_policy import (
    WorkflowAttemptAnchor,
    WorkflowCaptureDiagnostic,
    WorkflowCaptureStage,
    WorkflowFailureCapture,
)
from cayu.evals.corpus import EVAL_ARTIFACT_EVIDENCE_MAX_ARTIFACTS
from cayu.evals.eval_reviewer import ApproveAsProposedReviewer, _TrialReviewer
from cayu.evals.memory_attribution import (
    EVAL_MEMORY_ATTRIBUTION_MAX_BYTES,
    EVAL_MEMORY_ATTRIBUTION_MAX_SOURCES,
    EvalMemoryAttributionEvidenceV1,
    EvalMemoryEvidenceLimitation,
    eval_memory_attribution_bounds_for_trial_count,
    eval_memory_attribution_max_bytes_for_trial_count,
    eval_memory_attribution_source_limit_for_trial_count,
    standard_eval_memory_attribution_bounds,
)
from cayu.evals.models import (
    ARTIFACT_PROBE_MAX_BYTES,
    ARTIFACT_PUBLIC_TEXT_MAX_BYTES,
    EVAL_PROVIDER_ERROR_CODE_MAX_CHARS,
    EVAL_PROVIDER_ERROR_CODE_PATTERN,
    WORKSPACE_PROBE_MAX_BYTES,
    ArtifactContentProbe,
    ArtifactProbeRequirement,
    EvalAssertionResult,
    EvalCaseResult,
    EvalContext,
    EvalExecutionFailureCategory,
    EvalExecutionLimit,
    EvalOutcome,
    EvalProviderError,
    EvalRun,
    EvalStatus,
    EvalTrialResult,
    ProbeRequirements,
    Trajectory,
    TrajectoryProbes,
    WorkspaceFileProbe,
    WorkspaceStructuralProbe,
    _artifact_text_media_type_supported,
    _last_validated_output_event,
    _model_instance_python_input,
    _trajectory_nodes,
    _validate_trajectory_record_contract,
    aggregate_eval_score,
    aggregate_eval_status,
)
from cayu.evals.operation_outcomes import trajectory_operation_outcomes
from cayu.evals.result_contract import (
    EVAL_TRIAL_OUTPUT_MAX_PREVIEW_BYTES,
    EvalTrialDiagnosticCode,
    EvalTrialOutputPreviewV1,
    _EvalTrialPublicData,
)
from cayu.evals.run_cost import EvalTrialCost, eval_trial_cost
from cayu.evals.testing import (
    ScriptedModelProvider,
    _claim_positional_provider,
    _scripted_eval_invocation,
    _scripted_eval_trial,
)
from cayu.evals.trajectory import (
    SessionTrajectoryBounds,
    SessionTrajectoryError,
    SessionTrajectoryErrorCode,
    _build_child_trajectories,
    _CaptureState,
    _IncompleteFlag,
    _load_terminal_evidence,
    _memory_attribution_snapshot,
    _project_terminal_evidence,
    _promote_memory_attribution,
    _revalidate_fresh_capture,
    _trajectory_from_terminal_evidence,
    _validated_terminal_session_evidence,
    _workflow_trajectory_from_session,
    final_output_text,
)
from cayu.evals.trial_policy import EvalSuiteTrialPolicyV1
from cayu.evals.workflow_failure import capture_failed_workflow
from cayu.evals.workflow_target import (
    RetainedWorkflowEvalOutput,
    WorkflowEvalExecution,
    WorkflowEvalFailure,
    WorkflowEvalFailureCode,
    WorkflowEvalInvocation,
    WorkflowEvalOutputEvidenceV1,
    WorkflowEvalResult,
    WorkflowEvalTerminalEvidence,
    workflow_eval_input_messages_sha256,
    workflow_eval_output_sha256,
    workflow_eval_trial_session_id,
)
from cayu.evals.workspace_fixtures import WorkspaceFixtureSpec
from cayu.events import Event, EventType, event_durable_sequence
from cayu.failure_evidence import (
    FAILURE_EVIDENCE_MESSAGE_MAX_CHARS,
    FailureEvidence,
    exception_evidence,
)
from cayu.memory.attribution import (
    MemoryAttribution,
    MemoryAttributionBounds,
    MemoryAttributionStatus,
    MemoryAttributionUnavailableReason,
)
from cayu.messages import Message
from cayu.observability.event_loop_lag import EventLoopLagMonitor
from cayu.runtime._exception_detail import failure_evidence_message
from cayu.runtime._memory_evidence import memory_evidence_key
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions._run_identity import eval_trial_scope
from cayu.sessions._terminal_evidence import (
    _INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED,
    TERMINAL_EVENT_TYPES,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.outcomes import RunOutcome
from cayu.sessions.records import EventRecord, RunnerObservedEventIdentity, Session, SessionStatus
from cayu.sessions.requests import RunRequest, copy_run_request
from cayu.sessions.terminal_evidence import (
    TERMINAL_SESSION_EVIDENCE_DEFAULT_MAX_EVENTS,
    TerminalSessionEvidence,
    TerminalSessionEvidenceError,
    TerminalSessionEvidenceErrorCode,
    TerminalSessionEvidenceLimits,
)
from cayu.tools._operation_boundary import (
    BoundedInvocationOperationRegistry,
    InvocationOperationCapacityError,
    _RetainedInvocationOperationProbe,
    await_invocation_operation,
    retained_invocation_operation_outcome_if_done,
)
from cayu.tools._terminal_controls import _redacted_failure_evidence
from cayu.vaults.redaction import SecretRedactor
from cayu.workflows.journal import WORKFLOW_ATTEMPT_EVENT_TYPE, WORKFLOW_JOURNAL_PROVIDER
from cayu.workflows.workflow import WorkflowSupersededError
from cayu.workspaces.base import Workspace, WorkspaceReadResult

TrialRequestTransform = Callable[[str, str, int, RunRequest], RunRequest]
TrialCompletionCallback = Callable[
    [str, EvalTrialResult, _EvalTrialPublicData],
    Awaitable[None],
]
TrialExecution = tuple[EvalTrialResult, _EvalTrialPublicData | None]


class _ClaimedTrial(Protocol):
    """One trial this process claimed from a run that several workers share."""

    @property
    def case_id(self) -> str: ...

    @property
    def trial_number(self) -> int: ...

    async def settle(self, execute: Callable[[], Awaitable[TrialExecution]]) -> None:
        """Run the trial while the claim holds and retain its terminal result.

        A trial whose claim is lost is stopped and left to whichever worker
        claims it next; its partial result is never retained.
        """
        ...


class _TrialClaims(Protocol):
    """Where a process that shares a run with other workers gets its next trial."""

    async def claim(self) -> _ClaimedTrial | None:
        """The next trial for this process, or None when none is open now."""
        ...

    async def wait(self) -> bool:
        """After ``claim`` found nothing, wait for more; False once there is nothing left."""
        ...


@dataclass(frozen=True)
class _ClaimedTrialSchedule:
    """Process-local dispatch limits and the slots already retained by the store."""

    claims: _TrialClaims
    local_concurrency: int
    completed_slots: frozenset[tuple[str, int]]
    open_trials: Callable[[], Awaitable[None]] | None


@dataclass(frozen=True)
class _SuiteExecution:
    # The detached suite the trials ran, not the caller's mutable one.
    suite: EvalSuite
    run_id: str
    started_at: datetime
    results: list[EvalCaseResult]
    public_data_by_case: dict[str, tuple[_EvalTrialPublicData, ...]] | None


# A trial keeps a run's traceback once, on its error, bounded to this many characters.
_TRIAL_TRACEBACK_MAX_CHARS = 4096
_TRACEBACK_TRUNCATION_MARKER = "[earlier traceback lines omitted]\n"

# Why the assertions of a trial whose candidate run failed were not evaluated.
_CANDIDATE_DID_NOT_RUN = "candidate_did_not_run"
_CANDIDATE_RUN_FAILED = "candidate_run_failed"
_NOT_EVALUATED_MESSAGES = {
    _CANDIDATE_DID_NOT_RUN: (
        f"Not evaluated ({_CANDIDATE_DID_NOT_RUN}): the candidate's run failed before it started."
    ),
    _CANDIDATE_RUN_FAILED: f"Not evaluated ({_CANDIDATE_RUN_FAILED}): the candidate's run failed.",
}
# The category of a run that stopped on a pending tool approval, and why its assertions were
# not evaluated: the run never reached its answer, and that is not the candidate's failure.
_AWAITING_APPROVAL: Final = "awaiting_approval"
# Fields an approval interruption carries when a failure or a recovery, rather than the
# candidate's own call, left the session waiting for approval.
_APPROVAL_STOP_FAILURE_FIELDS = frozenset({"error", "error_type", "failure_evidence", "recovered"})
# The candidate-run failures whose reason a trial records, and a corpus result publishes,
# in failure_evidence. Their message describes the trial's environment or setup. A
# provider's or the candidate's own failure can quote what the candidate was sent or did,
# so those stay a category without text, unless the evidence policy opts into a
# provider's text.
_FAILURE_CATEGORIES_WITH_PUBLISHED_REASON: frozenset[EvalExecutionFailureCategory] = frozenset(
    {"environment_failure", "setup_failure"}
)
_ENVIRONMENT_FAILURE_EVENT_TYPES = frozenset(
    {
        EventType.ENVIRONMENT_BINDING_FAILED,
        EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,
        EventType.ENVIRONMENT_FACTORY_FAILED,
    }
)
_EXECUTION_LIMITS = frozenset(get_args(EvalExecutionLimit))

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from cayu.evals.corpus import EvalCorpusDocument
    from cayu.evals.evidence import AssertionEvidenceView, _ValidatedPricingSnapshot
    from cayu.evals.execution import CorpusExecutionResult, CorpusTarget, WorkflowEvalTarget
    from cayu.evals.execution_profiles import EvalExecutionProfilePolicyV1


class _FreshInterruptedEvidenceUnavailable(RuntimeError):
    """The runner-owned interrupted session could not be reconciled exactly."""


class _WorkflowInstanceTracker:
    """Enforce a target's declared shared/per-trial application ownership."""

    def __init__(self, scope: str) -> None:
        self._scope = scope
        self._lock = Lock()
        self._executions: list[WorkflowEvalExecution] = []

    def observe(self, execution: WorkflowEvalExecution) -> None:
        with self._lock:
            if self._executions:
                first = self._executions[0]
                reuses_instance = any(
                    execution.app is prior.app or execution.workflow is prior.workflow
                    for prior in self._executions
                )
                if self._scope == "per_trial" and reuses_instance:
                    raise WorkflowEvalFailure(
                        WorkflowEvalFailureCode.TARGET_FAILED,
                        "Per-trial workflow target reused application or workflow state.",
                    )
                if self._scope == "shared" and (
                    execution.app is not first.app or execution.workflow is not first.workflow
                ):
                    raise WorkflowEvalFailure(
                        WorkflowEvalFailureCode.TARGET_FAILED,
                        "Shared workflow target changed application or workflow state.",
                    )
            self._executions.append(execution)


class _FreshMemoryAttributionReadFailed(RuntimeError):
    """One fresh-eval attribution projection could not be read authoritatively."""


class _FreshMemoryAttributionReadStopped(BaseException):
    """A retained composite read reached its first post-abandonment dispatch seam."""


class _FreshEvalDeadlineExpired(BaseException):
    """The fresh-eval deadline expired before another evidence read was admitted."""


class _FreshMemoryAttributionReadStop:
    """Per-operation cooperative authority that forbids reads after abandonment."""

    __slots__ = ("_stopped",)

    def __init__(self) -> None:
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def require_read_allowed(self) -> None:
        if self._stopped:
            raise _FreshMemoryAttributionReadStopped


_CONTRADICTORY_FRESH_CAPTURE_CODES = frozenset(
    {
        SessionTrajectoryErrorCode.ORIGIN_EVIDENCE_REJECTED,
        SessionTrajectoryErrorCode.PARENT_CONTRADICTION,
        SessionTrajectoryErrorCode.CYCLE_DETECTED,
        SessionTrajectoryErrorCode.EVIDENCE_INCONSISTENT,
    }
)
_INCOMPLETE_FRESH_CAPTURE_CODES = frozenset(
    {
        SessionTrajectoryErrorCode.SESSION_LIMIT_EXCEEDED,
        SessionTrajectoryErrorCode.DEPTH_LIMIT_EXCEEDED,
    }
)


def _fresh_capture_revalidation_limitation(
    error: SessionTrajectoryError,
) -> EvalMemoryEvidenceLimitation:
    """Map exact-capture failures onto the portable memory-evidence vocabulary."""

    if error.code is SessionTrajectoryErrorCode.CLOSURE_CHANGED:
        return EvalMemoryEvidenceLimitation.CLOSURE_CHANGED
    if error.code is SessionTrajectoryErrorCode.STORE_UNSUPPORTED:
        return EvalMemoryEvidenceLimitation.STORE_UNSUPPORTED
    if error.code in _CONTRADICTORY_FRESH_CAPTURE_CODES:
        return EvalMemoryEvidenceLimitation.CONTRADICTORY_LINEAGE
    if error.code in _INCOMPLETE_FRESH_CAPTURE_CODES:
        return EvalMemoryEvidenceLimitation.SOURCE_TREE_INCOMPLETE
    return EvalMemoryEvidenceLimitation.EVIDENCE_READ_FAILED


_MAX_RETAINED_FRESH_MEMORY_ATTRIBUTION_READS = 1_024


class _FreshMemoryAttributionReadSupervisor:
    """Retain bounded abandoned reads and deliver exact late control once."""

    def __init__(
        self,
        *,
        max_operations: int = _MAX_RETAINED_FRESH_MEMORY_ATTRIBUTION_READS,
    ) -> None:
        self.operation_registry = BoundedInvocationOperationRegistry(max_operations=max_operations)
        self._retained: list[_RetainedInvocationOperationProbe] = []

    def retain(self, retained: _RetainedInvocationOperationProbe) -> None:
        if type(retained) is not _RetainedInvocationOperationProbe:
            raise TypeError("retained must be a runtime-owned invocation-operation probe.")
        self._retained.append(retained)

    def claim_terminal_controls(self) -> tuple[BaseException, ...]:
        pending: list[_RetainedInvocationOperationProbe] = []
        controls: list[BaseException] = []
        for retained in self._retained:
            outcome = retained_invocation_operation_outcome_if_done(retained)
            if outcome is None:
                pending.append(retained)
                continue
            error = outcome.error
            if error is not None and exception_tree_contains(
                error,
                (GeneratorExit, KeyboardInterrupt, SystemExit),
            ):
                controls.append(error)
        self._retained = pending
        return tuple(_ordered_unique_failures(controls))


_FRESH_MEMORY_READ_SUPERVISORS: WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    _FreshMemoryAttributionReadSupervisor,
] = WeakKeyDictionary()
_FRESH_MEMORY_READ_SUPERVISORS_LOCK = Lock()


def _shared_fresh_memory_attribution_read_supervisor() -> _FreshMemoryAttributionReadSupervisor:
    """Return one loop-owned supervisor shared by sequential and overlapping runs."""

    loop = asyncio.get_running_loop()
    with _FRESH_MEMORY_READ_SUPERVISORS_LOCK:
        supervisor = _FRESH_MEMORY_READ_SUPERVISORS.get(loop)
        if supervisor is None:
            supervisor = _FreshMemoryAttributionReadSupervisor()
            _FRESH_MEMORY_READ_SUPERVISORS[loop] = supervisor
        return supervisor


class _FreshMemoryAttributionOperationRegistry:
    """Compose one eval-run limit with the loop-wide retained-read bound."""

    def __init__(
        self,
        *,
        max_operations: int,
        supervisor: _FreshMemoryAttributionReadSupervisor,
    ) -> None:
        self._local = BoundedInvocationOperationRegistry(max_operations=max_operations)
        self._shared = supervisor.operation_registry

    def reserve(self) -> bool:
        if not self._local.reserve():
            return False
        if self._shared.reserve():
            return True
        self._local.release_reservation()
        return False

    def track(self, operation: asyncio.Future[Any]) -> None:
        self._local.track(operation)
        self._shared.track(operation)

    def release_reservation(self) -> None:
        self._local.release_reservation()
        self._shared.release_reservation()

    def release(self, operation: asyncio.Future[Any]) -> None:
        self._local.release(operation)
        self._shared.release(operation)

    async def aclose(self, *, timeout_s: float) -> bool:
        del timeout_s
        self._local.seal()
        # The same wrapper task remains owned by the shared registry. Cancelling
        # it here can let a store such as SQLite detach physical off-thread work
        # and make the shared capacity slot appear settled too early.
        return len(self._local) == 0


def _ordered_unique_failures(failures: Iterable[BaseException]) -> list[BaseException]:
    ordered: list[BaseException] = []
    for failure in failures:
        if all(failure is not retained for retained in ordered):
            ordered.append(failure)
    return ordered


class _FreshMemoryAttributionReadLifecycle:
    """Own fresh-read capacity, bounded stop, and exact terminal control outcomes."""

    def __init__(self, *, max_operations: int) -> None:
        self._supervisor = _shared_fresh_memory_attribution_read_supervisor()
        self.operation_registry = _FreshMemoryAttributionOperationRegistry(
            max_operations=max_operations,
            supervisor=self._supervisor,
        )

    def retain_abandoned(self, retained: _RetainedInvocationOperationProbe) -> None:
        self._supervisor.retain(retained)

    async def _close(self) -> tuple[BaseException, ...]:
        await self.operation_registry.aclose(timeout_s=0.0)
        return self._supervisor.claim_terminal_controls()

    async def __aenter__(self) -> _FreshMemoryAttributionReadLifecycle:
        controls = self._supervisor.claim_terminal_controls()
        if len(controls) == 1:
            raise controls[0]
        if controls:
            raise BaseExceptionGroup(
                "Fresh eval memory attribution retained process control.",
                list(controls),
            ) from None
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        primary: BaseException | None,
        _traceback: object,
    ) -> bool:
        close_task = asyncio.create_task(capture_awaitable_outcome(self._close))
        concurrent: list[BaseException] = []
        while not close_task.done():
            try:
                await asyncio.shield(close_task)
            except BaseException as error:
                concurrent.append(error)
        try:
            await asyncio.sleep(0)
        except BaseException as error:
            concurrent.append(error)
        captured = close_task.result()
        if captured.error is not None:
            concurrent.append(captured.error)
        elif type(captured.result) is tuple:
            concurrent.extend(captured.result)
        else:
            concurrent.append(
                RuntimeError("Fresh eval memory-read cleanup returned invalid state.")
            )
        failures = _ordered_unique_failures(([primary] if primary is not None else []) + concurrent)
        if not concurrent:
            return False
        if len(failures) == 1:
            raise failures[0]
        raise BaseExceptionGroup(
            "Fresh eval memory attribution cleanup received concurrent control.",
            failures,
        ) from None


async def _owned_fresh_memory_attribution_projection(
    app: CayuApp,
    trajectory: Trajectory,
    *,
    bounds: MemoryAttributionBounds,
    lifecycle: _FreshMemoryAttributionReadLifecycle,
) -> Trajectory:
    """Read one projection without letting an opaque store defeat caller cancellation."""

    stop = _FreshMemoryAttributionReadStop()

    def retain_abandoned(retained: _RetainedInvocationOperationProbe) -> None:
        stop.stop()
        lifecycle.retain_abandoned(retained)

    outcome = await await_invocation_operation(
        lambda: _promote_memory_attribution(
            app,
            trajectory,
            bounds=bounds,
            before_store_read=stop.require_read_allowed,
        ),
        request_child_cancellation=False,
        abandon_on_caller_cancellation=True,
        operation_registry=lifecycle.operation_registry,
        on_abandoned_caller_operation=retain_abandoned,
        on_unsettled_supervisory_exit=retain_abandoned,
    )
    error = outcome.error
    if outcome.cancellation is not None:
        if error is not None and exception_tree_contains(
            error,
            (GeneratorExit, KeyboardInterrupt, SystemExit),
        ):
            raise BaseExceptionGroup(
                "Fresh eval memory attribution received concurrent process control and "
                "caller cancellation.",
                [outcome.cancellation, error],
            ) from None
        raise outcome.cancellation from None
    if error is not None and exception_tree_contains(
        error,
        (GeneratorExit, KeyboardInterrupt, SystemExit),
    ):
        raise error
    if (
        isinstance(error, (asyncio.CancelledError, BaseExceptionGroup))
        or type(error) is InvocationOperationCapacityError
    ):
        raise _FreshMemoryAttributionReadFailed(
            "Fresh eval memory attribution could not be read."
        ) from None
    if error is not None:
        raise error
    if type(outcome.result) is not Trajectory:
        raise _FreshMemoryAttributionReadFailed(
            "Fresh eval memory attribution returned an invalid projection."
        )
    return outcome.result


async def _owned_fresh_capture_revalidation(
    app: CayuApp,
    capture_state: _CaptureState,
    *,
    root_session_id: str,
    root_interrupted_observed_events: tuple[RunnerObservedEventIdentity, ...],
    lifecycle: _FreshMemoryAttributionReadLifecycle,
    partial_workflow_lifecycle: _WorkflowChildLifecycle | None = None,
) -> None:
    """Revalidate one closure without letting opaque store reads defeat cancellation."""

    stop = _FreshMemoryAttributionReadStop()

    def retain_abandoned(retained: _RetainedInvocationOperationProbe) -> None:
        stop.stop()
        lifecycle.retain_abandoned(retained)

    outcome = await await_invocation_operation(
        lambda: (
            _check_workflow_child_lifecycle(
                app,
                partial_workflow_lifecycle,
                before_store_read=stop.require_read_allowed,
            )
            if partial_workflow_lifecycle is not None
            else _revalidate_fresh_capture(
                app,
                capture_state,
                root_session_id=root_session_id,
                root_interrupted_observed_events=root_interrupted_observed_events,
                before_store_read=stop.require_read_allowed,
            )
        ),
        request_child_cancellation=False,
        abandon_on_caller_cancellation=True,
        operation_registry=lifecycle.operation_registry,
        on_abandoned_caller_operation=retain_abandoned,
        on_unsettled_supervisory_exit=retain_abandoned,
    )
    error = outcome.error
    if outcome.cancellation is not None:
        if error is not None and exception_tree_contains(
            error,
            (GeneratorExit, KeyboardInterrupt, SystemExit),
        ):
            raise BaseExceptionGroup(
                "Fresh eval closure revalidation received concurrent process control and "
                "caller cancellation.",
                [outcome.cancellation, error],
            ) from None
        raise outcome.cancellation from None
    if error is not None and exception_tree_contains(
        error,
        (GeneratorExit, KeyboardInterrupt, SystemExit),
    ):
        raise error
    if (
        isinstance(error, (asyncio.CancelledError, BaseExceptionGroup))
        or type(error) is InvocationOperationCapacityError
    ):
        raise _FreshMemoryAttributionReadFailed(
            "Fresh eval closure revalidation could not be read."
        ) from None
    if error is not None:
        raise error
    if outcome.result is not None:
        raise _FreshMemoryAttributionReadFailed(
            "Fresh eval closure revalidation returned an invalid result."
        )


def _memory_attribution_read_failed_trajectory(trajectory: Trajectory) -> Trajectory:
    """Fail closed for the complete retained tree after an untrusted read outcome."""

    attribution = (
        None
        if trajectory.session is None
        else MemoryAttribution(
            status=MemoryAttributionStatus.UNAVAILABLE,
            truncated=False,
            reason=MemoryAttributionUnavailableReason.EVIDENCE_READ_FAILED,
            observed_receipt_count=0,
            observed_exposure_count=0,
            observed_item_count=0,
            omitted_receipt_count_at_least=0,
            omitted_exposure_count_at_least=0,
            omitted_item_count_at_least=0,
        )
    )
    return trajectory.model_copy(
        update={
            "memory_attribution": attribution,
            "children": tuple(
                _memory_attribution_read_failed_trajectory(child) for child in trajectory.children
            ),
        }
    )


def _format_exception_summary(exc: BaseException) -> str:
    """Render an exception without trusting extension-owned ``__str__`` methods."""

    try:
        detail = str(exc)
    except Exception:
        detail = "<exception str() failed>"
    exception_type = type(exc).__name__
    return f"{exception_type}: {detail}" if detail else exception_type


def _format_exception(exc: BaseException) -> str:
    # Record the exception type name + traceback, not a bare str(exc): an empty-message error
    # (e.g. KeyError() or a re-raised cancellation) otherwise collapsed to a blank, untraceable
    # eval error string. format_exception's final line already carries "TypeName: message".
    try:
        formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).strip()
    except Exception:
        return _format_exception_summary(exc)
    if not formatted:
        return _format_exception_summary(exc)
    if len(formatted) > _TRIAL_TRACEBACK_MAX_CHARS:
        # The innermost frames and the exception line come last.
        return _TRACEBACK_TRUNCATION_MARKER + formatted[-_TRIAL_TRACEBACK_MAX_CHARS:]
    return formatted


class EvalCase(BaseModel):
    model_config = ConfigDict(
        extra="forbid", arbitrary_types_allowed=True, hide_input_in_errors=True
    )

    id: str
    request: RunRequest
    assertions: list[EvalAssertion] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Each trial's workspace is prepared from this fixture, in the case's own environment.
    workspace: WorkspaceFixtureSpec | None = None

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("request")
    @classmethod
    def copy_request(cls, value: RunRequest) -> RunRequest:
        request = copy_run_request(value)
        if request.task_id is not None:
            raise ValueError(
                "EvalCase request cannot set task_id or task_worker_id; eval trials "
                "create independent sessions and cannot share durable task identity."
            )
        return request

    @field_validator("assertions", mode="before")
    @classmethod
    def validate_assertions(cls, value) -> list[EvalAssertion]:
        if value is None:
            return []
        if isinstance(value, EvalAssertion):
            return [value]
        if isinstance(value, str | bytes):
            raise TypeError("EvalCase assertions must be EvalAssertion instances.")
        try:
            assertions = list(value)
        except TypeError as exc:
            raise TypeError("EvalCase assertions must be an iterable.") from exc
        for assertion in assertions:
            if not isinstance(assertion, EvalAssertion):
                raise TypeError("EvalCase assertions must contain EvalAssertion instances.")
        return assertions

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value, "metadata")


def _detach_eval_case(case: EvalCase) -> EvalCase:
    """Rebuild one case while preserving request-private runtime provenance."""

    return EvalCase(
        id=case.id,
        request=case.request,
        assertions=case.assertions,
        metadata=case.metadata,
        workspace=case.workspace,
    )


class EvalSuite(BaseModel):
    model_config = ConfigDict(
        extra="forbid", arbitrary_types_allowed=True, hide_input_in_errors=True
    )

    id: str
    cases: list[EvalCase]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("cases", mode="before")
    @classmethod
    def validate_cases(cls, value) -> list[EvalCase]:
        if isinstance(value, EvalCase):
            return [_detach_eval_case(value)]
        if isinstance(value, str | bytes):
            raise TypeError("EvalSuite cases must be EvalCase instances.")
        try:
            cases = list(value)
        except TypeError as exc:
            raise TypeError("EvalSuite cases must be an iterable.") from exc
        if not cases:
            raise ValueError("EvalSuite requires at least one case.")
        normalized = [
            _detach_eval_case(case) if isinstance(case, EvalCase) else EvalCase.model_validate(case)
            for case in cases
        ]
        # Reject duplicate IDs at the root: compare_eval_runs indexes cases by id, so a
        # duplicate would run but be silently dropped from every baseline comparison.
        counts = Counter(case.id for case in normalized)
        duplicates = sorted(cid for cid, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(
                f"EvalSuite case IDs must be unique; duplicated: {', '.join(duplicates)}."
            )
        return normalized

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value, "metadata")


def _detach_eval_suite(suite: EvalSuite) -> EvalSuite:
    return EvalSuite(id=suite.id, cases=suite.cases, metadata=suite.metadata)


@dataclass(frozen=True)
class EvalPlan:
    """Trusted project eval entry point in exactly one execution mode.

    `trial_policy` says how many trials each case of the plan's own `suite` runs,
    how many must pass, and how many may run at once. A corpus or a benchmark
    package declares its own trials, so a plan without a suite can't set one.
    """

    app: CayuApp | None = None
    suite: EvalSuite | None = None
    corpus_target: CorpusTarget | None = None
    workflow_target: WorkflowEvalTarget | None = None
    execution_profile_policy: EvalExecutionProfilePolicyV1 | None = None
    trial_policy: EvalSuiteTrialPolicyV1 | None = None

    def __post_init__(self) -> None:
        from cayu.evals.execution import CorpusTarget, WorkflowEvalTarget
        from cayu.evals.execution_profiles import EvalExecutionProfilePolicyV1

        if self.execution_profile_policy is not None:
            if type(self.execution_profile_policy) is not EvalExecutionProfilePolicyV1:
                raise TypeError("execution_profile_policy must be an exact Evals profile policy.")
            if self.app is not None:
                raise ValueError("Durable execution profiles require a corpus or workflow target.")
        if self.trial_policy is not None:
            if type(self.trial_policy) is not EvalSuiteTrialPolicyV1:
                raise TypeError("EvalPlan trial_policy must be an exact EvalSuiteTrialPolicyV1.")
            if self.suite is None:
                raise ValueError(
                    "EvalPlan trial_policy requires the plan's own suite; a corpus or package "
                    "declares its own trials."
                )

        direct_configured = self.app is not None
        corpus_configured = self.corpus_target is not None
        workflow_configured = self.workflow_target is not None
        if sum((direct_configured, corpus_configured, workflow_configured)) != 1:
            raise ValueError(
                "EvalPlan requires exactly one mode: app with suite, corpus_target, "
                "or workflow_target."
            )
        if direct_configured:
            if not isinstance(self.app, CayuApp):
                raise TypeError("EvalPlan app must be a CayuApp.")
            if type(self.suite) is not EvalSuite:
                raise TypeError("EvalPlan suite must be an exact EvalSuite.")
            object.__setattr__(
                self,
                "suite",
                _detach_eval_suite(self.suite),
            )
            return
        if type(self.corpus_target) is not CorpusTarget:
            if not workflow_configured:
                raise TypeError("EvalPlan corpus_target must be an exact CorpusTarget.")
        elif self.suite is not None:
            raise ValueError("Corpus EvalPlan execution does not accept a direct suite.")
        if workflow_configured:
            if type(self.workflow_target) is not WorkflowEvalTarget:
                raise TypeError("EvalPlan workflow_target must be an exact WorkflowEvalTarget.")
            if self.app is not None or self.corpus_target is not None:
                raise ValueError(
                    "Workflow EvalPlan execution cannot also configure another target."
                )
            if self.suite is not None:
                if type(self.suite) is not EvalSuite:
                    raise TypeError("EvalPlan suite must be an exact EvalSuite.")
                object.__setattr__(self, "suite", _detach_eval_suite(self.suite))


async def run_workflow_eval_suite(
    target: WorkflowEvalTarget,
    suite: EvalSuite,
    *,
    retain_trajectory: bool = False,
    retain_final_output: bool = True,
    max_concurrency: int | None = None,
    case_timeout_seconds: float | None = None,
    trials: int = 1,
    execution_capacity: EvalExecutionCapacity | None = None,
    trial_policy: EvalSuiteTrialPolicyV1 | None = None,
) -> EvalRun:
    """Run a typed application-owned workflow as the root eval target."""

    return await _run_workflow_eval_suite(
        target,
        suite,
        retain_trajectory=retain_trajectory,
        retain_final_output=retain_final_output,
        max_concurrency=max_concurrency,
        case_timeout_seconds=case_timeout_seconds,
        trials=trials,
        execution_capacity=execution_capacity,
        trial_policy=trial_policy,
    )


async def _run_workflow_eval_suite(
    target: WorkflowEvalTarget,
    suite: EvalSuite,
    *,
    retain_trajectory: bool = False,
    retain_final_output: bool = True,
    max_concurrency: int | None = None,
    case_timeout_seconds: float | None = None,
    trials: int = 1,
    execution_capacity: EvalExecutionCapacity | None = None,
    trial_policy: EvalSuiteTrialPolicyV1 | None = None,
    workflow_instance_tracker: _WorkflowInstanceTracker | None = None,
) -> EvalRun:
    """Run workflow cases, optionally sharing ownership across a worker's claims."""

    from cayu.evals.execution import WorkflowEvalTarget

    if type(target) is not WorkflowEvalTarget:
        raise TypeError("run_workflow_eval_suite requires an exact WorkflowEvalTarget.")
    if trial_policy is not None and type(trial_policy) is not EvalSuiteTrialPolicyV1:
        raise TypeError("trial_policy must be an exact policy or None.")
    target_identity = target.identity()
    app_manifest_fingerprint = target.app.describe().fingerprint
    try:
        execution_profile_fingerprint = await target.app.inspect_run_execution_profile(
            copy_run_request(target.request_base)
        )
    except Exception as exc:
        raise EvalExecutionProfileChangedError(
            f"WorkflowEvalTarget execution profile could not be established ({type(exc).__name__})."
        ) from None
    run, _ = await _run_eval_suite(
        target.app,
        suite,
        price_book=target.price_book,
        retain_trajectory=retain_trajectory,
        retain_final_output=retain_final_output,
        max_concurrency=max_concurrency,
        case_timeout_seconds=case_timeout_seconds,
        trials=trials,
        trial_policy=trial_policy,
        public_output_preview_bytes=None,
        execution_capacity=execution_capacity,
        workflow_target=target,
        workflow_instance_tracker=workflow_instance_tracker,
        workflow_execution_profile_fingerprint=execution_profile_fingerprint,
    )
    try:
        final_execution_profile_fingerprint = await target.app.inspect_run_execution_profile(
            copy_run_request(target.request_base)
        )
    except Exception as exc:
        raise EvalExecutionProfileChangedError(
            f"WorkflowEvalTarget execution profile could not be revalidated ({type(exc).__name__})."
        ) from None
    if (
        target.identity() != target_identity
        or target.app.describe().fingerprint != app_manifest_fingerprint
        or final_execution_profile_fingerprint != execution_profile_fingerprint
    ):
        raise EvalExecutionProfileChangedError(
            "WorkflowEvalTarget identity, application manifest, or execution profile changed "
            "during eval execution."
        )
    return run


async def run_eval_suite(
    app: CayuApp,
    suite: EvalSuite,
    *,
    retain_trajectory: bool = False,
    retain_final_output: bool = True,
    max_concurrency: int | None = None,
    case_timeout_seconds: float | None = None,
    trials: int = 1,
    execution_capacity: EvalExecutionCapacity | None = None,
    trial_policy: EvalSuiteTrialPolicyV1 | None = None,
    price_book: PriceBook | None = None,
) -> EvalRun:
    """Run every case in the suite and aggregate the results.

    `max_concurrency` runs up to that many concrete case trials at once. When
    omitted, an explicit trial policy wins, then `app.config.evals.max_concurrency`
    (default 1 = sequential). Results always keep suite and trial order.
    Concurrent suites reject positional `ScriptedModelProvider` instances shared
    by multiple trials. Unused registrations and isolated per-case providers are
    allowed. Overlapping invocations reserve participating positional providers
    even at concurrency 1. Request-aware factories support shared providers.

    `case_timeout_seconds` bounds each case's run; a case that exceeds it is
    cancelled and recorded as `EvalStatus.ERROR` instead of stalling the suite.

    `trials` runs each case N times and retains every outcome. When supplied,
    `trial_policy` fixes the minimum-pass decision and concurrency ceiling before
    execution; otherwise an all-pass policy records the requested concurrency.

    `retain_final_output=False` discards raw trial output after assertions have
    evaluated. It cannot be combined with trajectory retention because a retained
    trajectory must remain lossless.

    `price_book` prices each trial's recorded model usage in USD, and the run's
    `cost` adds the trials up. Without one, the run's cost is unavailable with
    the reason `no_price_book`.
    """
    run, _ = await _run_eval_suite(
        app,
        suite,
        price_book=price_book,
        retain_trajectory=retain_trajectory,
        retain_final_output=retain_final_output,
        max_concurrency=max_concurrency,
        case_timeout_seconds=case_timeout_seconds,
        trials=trials,
        trial_policy=trial_policy,
        public_output_preview_bytes=None,
        execution_capacity=execution_capacity,
    )
    return run


async def _run_eval_suite_with_public_projection(
    app: CayuApp,
    suite: EvalSuite,
    *,
    max_concurrency: int,
    case_timeout_seconds: float | None,
    trials: int,
    trial_policy: EvalSuiteTrialPolicyV1,
    output_preview_bytes: int,
    run_stream: Callable[[RunRequest], AsyncIterator[Event]] | None = None,
    run_id: str | None = None,
    trial_request_transform: TrialRequestTransform | None = None,
    execution_capacity: EvalExecutionCapacity | None = None,
    completed_trials: Mapping[tuple[str, int], tuple[EvalTrialResult, _EvalTrialPublicData]]
    | None = None,
    trial_completed: TrialCompletionCallback | None = None,
    workflow_target: WorkflowEvalTarget | None = None,
    workflow_execution_profile_fingerprint: str | None = None,
    eval_reviewer: ApproveAsProposedReviewer | None = None,
    include_provider_error_text: bool = False,
) -> tuple[EvalRun, dict[str, tuple[_EvalTrialPublicData, ...]]]:
    """Run a corpus suite and return its separate runner-owned public sidecar."""

    run, public_data = await _run_eval_suite(
        app,
        suite,
        retain_trajectory=False,
        retain_final_output=False,
        max_concurrency=max_concurrency,
        case_timeout_seconds=case_timeout_seconds,
        trials=trials,
        trial_policy=trial_policy,
        public_output_preview_bytes=output_preview_bytes,
        run_stream=run_stream,
        run_id=run_id,
        trial_request_transform=trial_request_transform,
        execution_capacity=execution_capacity,
        completed_trials=completed_trials,
        trial_completed=trial_completed,
        workflow_target=workflow_target,
        workflow_execution_profile_fingerprint=workflow_execution_profile_fingerprint,
        eval_reviewer=eval_reviewer,
        include_provider_error_text=include_provider_error_text,
    )
    if public_data is None:
        raise RuntimeError("Corpus execution lost its runner-owned public projection.")
    return run, public_data


async def _run_claimed_suite_trials_with_public_projection(
    app: CayuApp,
    suite: EvalSuite,
    *,
    trial_schedule: _ClaimedTrialSchedule,
    max_concurrency: int,
    case_timeout_seconds: float | None,
    trials: int,
    trial_policy: EvalSuiteTrialPolicyV1,
    output_preview_bytes: int,
    run_stream: Callable[[RunRequest], AsyncIterator[Event]] | None = None,
    run_id: str | None = None,
    trial_request_transform: TrialRequestTransform | None = None,
    execution_capacity: EvalExecutionCapacity | None = None,
    eval_reviewer: ApproveAsProposedReviewer | None = None,
    include_provider_error_text: bool = False,
) -> None:
    """Run the corpus trials claimed by this process.

    Every trial runs exactly as in ``_run_eval_suite_with_public_projection``;
    the claims retain each result, and the run's owner aggregates them later.
    """

    await _execute_eval_suite(
        app,
        suite,
        retain_trajectory=False,
        retain_final_output=False,
        max_concurrency=max_concurrency,
        case_timeout_seconds=case_timeout_seconds,
        trials=trials,
        trial_policy=trial_policy,
        public_output_preview_bytes=output_preview_bytes,
        run_stream=run_stream,
        run_id=run_id,
        trial_request_transform=trial_request_transform,
        execution_capacity=execution_capacity,
        trial_schedule=trial_schedule,
        eval_reviewer=eval_reviewer,
        include_provider_error_text=include_provider_error_text,
    )


async def _run_eval_suite(
    app: CayuApp,
    suite: EvalSuite,
    *,
    retain_trajectory: bool,
    retain_final_output: bool,
    max_concurrency: int | None,
    case_timeout_seconds: float | None,
    trials: int,
    trial_policy: EvalSuiteTrialPolicyV1 | None,
    public_output_preview_bytes: int | None,
    run_stream: Callable[[RunRequest], AsyncIterator[Event]] | None = None,
    run_id: str | None = None,
    trial_request_transform: TrialRequestTransform | None = None,
    execution_capacity: EvalExecutionCapacity | None = None,
    completed_trials: Mapping[tuple[str, int], tuple[EvalTrialResult, _EvalTrialPublicData]]
    | None = None,
    trial_completed: TrialCompletionCallback | None = None,
    workflow_target: WorkflowEvalTarget | None = None,
    workflow_execution_profile_fingerprint: str | None = None,
    workflow_instance_tracker: _WorkflowInstanceTracker | None = None,
    price_book: PriceBook | None = None,
    eval_reviewer: ApproveAsProposedReviewer | None = None,
    include_provider_error_text: bool = False,
) -> tuple[EvalRun, dict[str, tuple[_EvalTrialPublicData, ...]] | None]:
    execution = await _execute_eval_suite(
        app,
        suite,
        retain_trajectory=retain_trajectory,
        retain_final_output=retain_final_output,
        max_concurrency=max_concurrency,
        case_timeout_seconds=case_timeout_seconds,
        trials=trials,
        trial_policy=trial_policy,
        public_output_preview_bytes=public_output_preview_bytes,
        run_stream=run_stream,
        run_id=run_id,
        trial_request_transform=trial_request_transform,
        execution_capacity=execution_capacity,
        completed_trials=completed_trials,
        trial_completed=trial_completed,
        workflow_target=workflow_target,
        workflow_execution_profile_fingerprint=workflow_execution_profile_fingerprint,
        workflow_instance_tracker=workflow_instance_tracker,
        price_book=price_book,
        eval_reviewer=eval_reviewer,
        include_provider_error_text=include_provider_error_text,
    )
    started_at = execution.started_at
    results = execution.results
    observed_started_at = min(result.started_at for result in results)
    observed_completed_at = max(result.completed_at for result in results)
    status = aggregate_eval_status(result.status for result in results)
    score = aggregate_eval_score(result.score for result in results)
    return (
        EvalRun(
            run_id=execution.run_id,
            suite_id=execution.suite.id,
            status=status,
            score=score,
            cases=tuple(results),
            started_at=min(started_at, observed_started_at),
            completed_at=observed_completed_at,
            duration_ms=_duration_ms(min(started_at, observed_started_at), observed_completed_at),
            metadata=execution.suite.metadata,
            run_contract=None,
        ),
        execution.public_data_by_case,
    )


async def _execute_eval_suite(
    app: CayuApp,
    suite: EvalSuite,
    *,
    retain_trajectory: bool,
    retain_final_output: bool,
    max_concurrency: int | None,
    case_timeout_seconds: float | None,
    trials: int,
    trial_policy: EvalSuiteTrialPolicyV1 | None,
    public_output_preview_bytes: int | None,
    run_stream: Callable[[RunRequest], AsyncIterator[Event]] | None = None,
    run_id: str | None = None,
    trial_request_transform: TrialRequestTransform | None = None,
    execution_capacity: EvalExecutionCapacity | None = None,
    completed_trials: Mapping[tuple[str, int], tuple[EvalTrialResult, _EvalTrialPublicData]]
    | None = None,
    trial_completed: TrialCompletionCallback | None = None,
    workflow_target: WorkflowEvalTarget | None = None,
    workflow_execution_profile_fingerprint: str | None = None,
    workflow_instance_tracker: _WorkflowInstanceTracker | None = None,
    trial_schedule: _ClaimedTrialSchedule | None = None,
    price_book: PriceBook | None = None,
    eval_reviewer: ApproveAsProposedReviewer | None = None,
    include_provider_error_text: bool = False,
) -> _SuiteExecution:
    if not isinstance(app, CayuApp):
        raise TypeError("run_eval_suite requires a CayuApp.")
    if eval_reviewer is not None and type(eval_reviewer) is not ApproveAsProposedReviewer:
        raise TypeError("eval_reviewer must be an exact ApproveAsProposedReviewer or None.")
    if type(include_provider_error_text) is not bool:
        raise TypeError("include_provider_error_text must be a bool.")
    if price_book is not None and type(price_book) is not PriceBook:
        raise TypeError("run_eval_suite price_book must be an exact PriceBook or None.")
    if type(suite) is not EvalSuite:
        raise TypeError("run_eval_suite requires an EvalSuite.")
    suite = _detach_eval_suite(suite)
    if trial_policy is not None and type(trial_policy) is not EvalSuiteTrialPolicyV1:
        raise TypeError("run_eval_suite trial_policy must be an exact policy or None.")
    if max_concurrency is None:
        max_concurrency = (
            trial_policy.max_concurrency
            if trial_policy is not None
            else app.config.evals.max_concurrency
        )
    if type(max_concurrency) is not int:
        raise TypeError("run_eval_suite max_concurrency must be an int.")
    if max_concurrency < 1:
        raise ValueError("run_eval_suite max_concurrency must be >= 1.")
    if max_concurrency > EVAL_MAX_CONCURRENCY:
        raise ValueError(f"run_eval_suite max_concurrency must be <= {EVAL_MAX_CONCURRENCY}.")
    if type(retain_final_output) is not bool:
        raise TypeError("run_eval_suite retain_final_output must be a bool.")
    if not retain_final_output and retain_trajectory:
        raise ValueError("run_eval_suite cannot discard final output while retaining trajectories.")
    if public_output_preview_bytes is not None and retain_final_output:
        raise ValueError("run_eval_suite public output projection requires final-output disposal.")
    _validate_public_output_preview_bytes(
        public_output_preview_bytes,
        "run_eval_suite public_output_preview_bytes",
    )
    _validate_trials(trials, "run_eval_suite trials")
    if trial_policy is None:
        validated_trial_policy = EvalSuiteTrialPolicyV1.create(
            trial_count=trials,
            max_concurrency=max_concurrency,
        )
    else:
        validated_trial_policy = EvalSuiteTrialPolicyV1.model_validate(
            trial_policy.model_dump(mode="json")
        )
    if validated_trial_policy.trial_count != trials:
        raise ValueError("run_eval_suite trial_policy must match trials.")
    if max_concurrency > validated_trial_policy.max_concurrency:
        raise ValueError("run_eval_suite max_concurrency exceeds its trial policy.")
    _validate_timeout_seconds(case_timeout_seconds, "run_eval_suite case_timeout_seconds")
    run_id = str(uuid4()) if run_id is None else require_durable_clean_nonblank(run_id, "run_id")
    if trial_request_transform is not None and not callable(trial_request_transform):
        raise TypeError("trial_request_transform must be callable or None.")
    if execution_capacity is not None and type(execution_capacity) is not EvalExecutionCapacity:
        raise TypeError("execution_capacity must be an exact EvalExecutionCapacity or None.")
    if completed_trials is None:
        completed_trials = {}
    elif not isinstance(completed_trials, Mapping):
        raise TypeError("completed_trials must be a mapping.")
    if trial_completed is not None and not callable(trial_completed):
        raise TypeError("trial_completed must be callable or None.")
    if (completed_trials or trial_completed is not None) and public_output_preview_bytes is None:
        raise ValueError("Durable trial recovery requires the public trial projection.")
    if workflow_target is not None:
        from cayu.evals.execution import WorkflowEvalTarget

        if type(workflow_target) is not WorkflowEvalTarget:
            raise TypeError("workflow_target must be an exact WorkflowEvalTarget or None.")
        if workflow_target.app is not app:
            raise ValueError("workflow_target app must match the eval runner application.")
        if workflow_target.instance_scope.value == "shared" and max_concurrency > 1:
            raise ValueError(
                "A shared workflow target requires max_concurrency=1; use per_trial "
                "for concurrent trials."
            )
        if run_stream is not None or trial_request_transform is not None:
            raise ValueError("Workflow eval targets own their execution and request identity.")
        if eval_reviewer is not None:
            raise ValueError("Workflow eval targets settle their own sessions' approvals.")
        if (
            type(workflow_execution_profile_fingerprint) is not str
            or len(workflow_execution_profile_fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in workflow_execution_profile_fingerprint
            )
        ):
            raise ValueError(
                "Workflow eval execution requires an exact execution-profile fingerprint."
            )
    elif workflow_execution_profile_fingerprint is not None:
        raise ValueError("workflow_execution_profile_fingerprint requires a workflow eval target.")
    if workflow_target is None:
        completed_slots = (
            trial_schedule.completed_slots if trial_schedule is not None else frozenset()
        )
        if completed_slots:
            case_ids = {case.id for case in suite.cases}
            for key in completed_slots:
                _validate_completed_slot(key, case_ids, trials)
        _require_scripted_provider_concurrency(
            app,
            suite.cases,
            trials=trials,
            max_concurrency=max_concurrency,
            completed_trials=completed_trials,
            completed_slots=completed_slots,
        )
        restored = completed_trials.keys() | completed_slots
        require_workspace_fixtures_ready(
            app,
            suite.cases,
            pending_trials={
                case.id: sum((case.id, number) not in restored for number in range(1, trials + 1))
                for case in suite.cases
            },
            # A shared capacity of one serializes this run's trials as well.
            max_concurrency=(
                max_concurrency
                if execution_capacity is None
                else min(max_concurrency, execution_capacity.max_active_trials)
            ),
        )
    elif any(case.workspace is not None for case in suite.cases):
        raise ValueError(
            "Workspace fixtures prepare the case's session environment; a workflow target "
            "builds its own runtime for each trial."
        )
    started_at = datetime.now(UTC)
    trial_count = len(suite.cases) * trials
    memory_attribution_bounds = eval_memory_attribution_bounds_for_trial_count(trial_count)
    memory_attribution_source_limit = eval_memory_attribution_source_limit_for_trial_count(
        trial_count
    )
    memory_attribution_max_bytes = eval_memory_attribution_max_bytes_for_trial_count(trial_count)
    memory_attribution_read_lifecycle = _FreshMemoryAttributionReadLifecycle(
        max_operations=max_concurrency
    )
    if workflow_target is not None and workflow_instance_tracker is None:
        workflow_instance_tracker = _WorkflowInstanceTracker(workflow_target.instance_scope.value)
    from cayu.evals.evidence import _validated_pricing

    pricing = _validated_pricing(price_book)
    async with memory_attribution_read_lifecycle:
        results, public_data_by_case = await _run_suite_cases(
            app,
            suite,
            pricing=pricing,
            retain_trajectory=retain_trajectory,
            retain_final_output=retain_final_output,
            max_concurrency=max_concurrency,
            case_timeout_seconds=case_timeout_seconds,
            trials=trials,
            trial_policy=validated_trial_policy,
            public_output_preview_bytes=public_output_preview_bytes,
            memory_attribution_bounds=memory_attribution_bounds,
            memory_attribution_source_limit=memory_attribution_source_limit,
            memory_attribution_max_bytes=memory_attribution_max_bytes,
            memory_attribution_read_lifecycle=memory_attribution_read_lifecycle,
            run_stream=run_stream,
            trial_request_transform=trial_request_transform,
            execution_capacity=execution_capacity,
            completed_trials=completed_trials,
            trial_completed=trial_completed,
            run_id=run_id,
            workflow_target=workflow_target,
            workflow_instance_tracker=workflow_instance_tracker,
            workflow_execution_profile_fingerprint=(workflow_execution_profile_fingerprint),
            trial_schedule=trial_schedule,
            eval_reviewer=eval_reviewer,
            include_provider_error_text=include_provider_error_text,
        )
    return _SuiteExecution(
        suite=suite,
        run_id=run_id,
        started_at=started_at,
        results=results,
        public_data_by_case=public_data_by_case,
    )


def _direct_plan_trials(
    plan: EvalPlan,
    *,
    trials: int | None,
    minimum_passed_trials: int | None,
    max_concurrency: int | None,
) -> tuple[int, EvalSuiteTrialPolicyV1 | None]:
    """Resolve a direct plan's trials and policy; each argument wins over the plan."""

    declared = plan.trial_policy
    if declared is None and minimum_passed_trials is None:
        return (1 if trials is None else trials), None
    count = trials
    if count is None:
        count = 1 if declared is None else declared.trial_count
    _validate_trials(count, "run_eval_plan trials")
    # The plan chose its minimum for its own count. Under another count it would
    # silently mean a weaker or an impossible rule, so there every trial must pass.
    if minimum_passed_trials is None and declared is not None and count == declared.trial_count:
        minimum_passed_trials = declared.minimum_passed_trials
    if minimum_passed_trials is not None:
        _validate_trials(minimum_passed_trials, "run_eval_plan minimum_passed_trials")
        if minimum_passed_trials > count:
            raise ValueError(
                f"minimum_passed_trials {minimum_passed_trials} cannot be reached: "
                f"trials is {count}."
            )
    if max_concurrency is None:
        if declared is not None:
            max_concurrency = declared.max_concurrency
        else:
            app = plan.app if plan.workflow_target is None else plan.workflow_target.app
            assert app is not None
            max_concurrency = app.config.evals.max_concurrency
    policy = EvalSuiteTrialPolicyV1.create(
        trial_count=count,
        minimum_passed_trials=minimum_passed_trials,
        max_concurrency=max_concurrency,
    )
    return count, policy


async def run_eval_plan(
    plan: EvalPlan,
    *,
    corpus: EvalCorpusDocument | None = None,
    suite_id: str | None = None,
    retain_trajectory: bool = False,
    max_concurrency: int | None = None,
    case_timeout_seconds: float | None = None,
    trials: int | None = None,
    execution_capacity: EvalExecutionCapacity | None = None,
    price_book: PriceBook | None = None,
    minimum_passed_trials: int | None = None,
) -> EvalRun | CorpusExecutionResult:
    """Run a plan in its configured mode.

    `trials`, `minimum_passed_trials` and `max_concurrency` each win over the
    same setting in the plan's `trial_policy`. The plan's minimum holds only for
    the plan's own trial count: with another `trials` and no
    `minimum_passed_trials`, every trial must pass. A minimum above the trial
    count is refused before any trial starts.

    `price_book` prices a direct app plan's run, as in `run_eval_suite`. A
    workflow or corpus target prices with its own `price_book`.
    """

    if type(plan) is not EvalPlan:
        raise TypeError("run_eval_plan requires an EvalPlan.")
    if execution_capacity is not None and type(execution_capacity) is not EvalExecutionCapacity:
        raise TypeError("execution_capacity must be an exact EvalExecutionCapacity or None.")
    if price_book is not None and plan.app is None:
        raise ValueError("A workflow or corpus EvalPlan prices with its target's price_book.")
    portable_target = plan.corpus_target or (
        plan.workflow_target if plan.workflow_target is not None and plan.suite is None else None
    )
    if portable_target is not None:
        from cayu.evals.corpus import EvalCorpusDocument
        from cayu.evals.execution import run_corpus_suite

        if type(corpus) is not EvalCorpusDocument:
            raise TypeError("Corpus EvalPlan execution requires an exact EvalCorpusDocument.")
        if suite_id is None:
            raise ValueError("Corpus EvalPlan execution requires suite_id.")
        if retain_trajectory:
            raise ValueError("Corpus EvalPlan execution never publishes raw trajectories.")
        if (
            case_timeout_seconds is not None
            or trials is not None
            or minimum_passed_trials is not None
        ):
            raise ValueError("Corpus trial count and timeout come only from the corpus contract.")
        return await run_corpus_suite(
            portable_target,
            corpus,
            suite_id,
            max_concurrency=max_concurrency,
            execution_capacity=execution_capacity,
        )
    if corpus is not None or suite_id is not None:
        raise ValueError("Direct EvalPlan execution does not accept corpus or suite_id.")
    trial_count, trial_policy = _direct_plan_trials(
        plan,
        trials=trials,
        minimum_passed_trials=minimum_passed_trials,
        max_concurrency=max_concurrency,
    )
    if plan.workflow_target is not None:
        if type(plan.suite) is not EvalSuite:
            raise TypeError("Workflow EvalPlan requires an exact EvalSuite or a corpus.")
        return await run_workflow_eval_suite(
            plan.workflow_target,
            plan.suite,
            retain_trajectory=retain_trajectory,
            max_concurrency=max_concurrency,
            case_timeout_seconds=case_timeout_seconds,
            trials=trial_count,
            execution_capacity=execution_capacity,
            trial_policy=trial_policy,
        )
    if not isinstance(plan.app, CayuApp) or type(plan.suite) is not EvalSuite:
        raise TypeError("Direct EvalPlan requires a CayuApp and exact EvalSuite.")
    return await run_eval_suite(
        plan.app,
        plan.suite,
        retain_trajectory=retain_trajectory,
        max_concurrency=max_concurrency,
        case_timeout_seconds=case_timeout_seconds,
        trials=trial_count,
        execution_capacity=execution_capacity,
        trial_policy=trial_policy,
        price_book=price_book,
    )


async def _run_suite_cases(
    app: CayuApp,
    suite: EvalSuite,
    *,
    pricing: _ValidatedPricingSnapshot | None,
    retain_trajectory: bool,
    retain_final_output: bool,
    max_concurrency: int,
    case_timeout_seconds: float | None,
    trials: int,
    trial_policy: EvalSuiteTrialPolicyV1,
    public_output_preview_bytes: int | None,
    memory_attribution_bounds: MemoryAttributionBounds,
    memory_attribution_source_limit: int,
    memory_attribution_max_bytes: int,
    memory_attribution_read_lifecycle: _FreshMemoryAttributionReadLifecycle,
    run_stream: Callable[[RunRequest], AsyncIterator[Event]] | None,
    trial_request_transform: TrialRequestTransform | None,
    execution_capacity: EvalExecutionCapacity | None,
    completed_trials: Mapping[tuple[str, int], tuple[EvalTrialResult, _EvalTrialPublicData]],
    trial_completed: TrialCompletionCallback | None,
    run_id: str,
    workflow_target: WorkflowEvalTarget | None,
    workflow_instance_tracker: _WorkflowInstanceTracker | None,
    workflow_execution_profile_fingerprint: str | None,
    trial_schedule: _ClaimedTrialSchedule | None = None,
    eval_reviewer: ApproveAsProposedReviewer | None = None,
    include_provider_error_text: bool = False,
) -> tuple[
    list[EvalCaseResult],
    dict[str, tuple[_EvalTrialPublicData, ...]] | None,
]:
    async def execute_trial(case: EvalCase, trial_number: int):
        result = await _run_case_once_with_public_projection(
            app,
            case,
            trial_number=trial_number,
            suite_id=suite.id,
            retain_trajectory=retain_trajectory,
            retain_final_output=retain_final_output,
            timeout_seconds=case_timeout_seconds,
            public_output_preview_bytes=public_output_preview_bytes,
            memory_attribution_bounds=memory_attribution_bounds,
            memory_attribution_source_limit=memory_attribution_source_limit,
            memory_attribution_max_bytes=memory_attribution_max_bytes,
            memory_attribution_read_lifecycle=memory_attribution_read_lifecycle,
            run_stream=run_stream,
            trial_request_transform=trial_request_transform,
            run_id=run_id,
            workflow_target=workflow_target,
            workflow_instance_tracker=workflow_instance_tracker,
            workflow_execution_profile_fingerprint=(workflow_execution_profile_fingerprint),
            pricing=pricing,
            eval_reviewer=eval_reviewer,
            include_provider_error_text=include_provider_error_text,
        )
        return result

    scripted_providers = _require_scripted_provider_concurrency(
        app,
        suite.cases,
        trials=trials,
        max_concurrency=max_concurrency,
        completed_trials=completed_trials,
        completed_slots=trial_schedule.completed_slots
        if trial_schedule is not None
        else frozenset(),
        workflow_target=workflow_target,
    )
    return await _schedule_suite_trials(
        suite,
        scripted_providers_by_case=scripted_providers,
        require_owned_scripted_providers=workflow_target is not None,
        trials=trials,
        max_concurrency=max_concurrency,
        trial_policy=trial_policy,
        public_output_preview_bytes=public_output_preview_bytes,
        execution_capacity=execution_capacity,
        completed_trials=completed_trials,
        trial_completed=trial_completed,
        execute_trial=execute_trial,
        trial_schedule=trial_schedule,
    )


def _validate_completed_slot(key: tuple[str, int], case_ids: set[str], trials: int) -> None:
    if type(key) is not tuple or len(key) != 2:
        raise ValueError("Completed trial keys must be (case_id, trial_number) pairs.")
    case_id, trial_number = key
    if (
        type(case_id) is not str
        or case_id not in case_ids
        or type(trial_number) is not int
        or not 1 <= trial_number <= trials
    ):
        raise ValueError("Completed trial slot does not belong to the eval suite.")


def _validated_completed_trials(
    cases: Sequence[EvalCase],
    trials: int,
    completed_trials: Mapping[tuple[str, int], tuple[EvalTrialResult, _EvalTrialPublicData]],
) -> dict[tuple[str, int], tuple[EvalTrialResult, _EvalTrialPublicData]]:
    case_ids = {case.id for case in cases}
    restored = {}
    for key, execution in completed_trials.items():
        _validate_completed_slot(key, case_ids, trials)
        _, trial_number = key
        result, public_data = execution
        if type(result) is not EvalTrialResult or type(public_data) is not _EvalTrialPublicData:
            raise TypeError("Completed trials require exact result and public-data values.")
        if result.trial_number != trial_number:
            raise ValueError("Completed trial result does not match its slot.")
        restored[key] = (
            EvalTrialResult.model_validate(result.model_dump(mode="python", warnings=False)),
            _EvalTrialPublicData.model_validate(public_data.model_dump(mode="python")),
        )
    return restored


def _case_positional_providers(
    app: CayuApp, request: RunRequest
) -> tuple[ScriptedModelProvider, ...]:
    from cayu.tools.subagents import SubagentExecutionMode, SubagentTool

    pending = [(app, request)]
    visited: set[tuple[int, str, str, str]] = set()
    providers: dict[int, ScriptedModelProvider] = {}
    while pending:
        runtime, routed_request = pending.pop()
        try:
            target = runtime.resolve_run_model_target(routed_request)
        except (KeyError, ValueError, RuntimeError):
            # Ordinary routing errors belong to the case/child execution handler.
            continue
        key = (id(runtime), routed_request.agent_name, target.provider_name, target.model)
        if key in visited:
            continue
        visited.add(key)
        provider = runtime.get_provider(target.provider_name)
        if isinstance(provider, ScriptedModelProvider) and provider._response_factory is None:
            providers[id(provider)] = provider
        for registered in runtime.get_agent(routed_request.agent_name).tools.values():
            tool = registered.tool
            # Only the exact built-in implementation proves these routes. An
            # opaque wrapper/subclass may dispatch elsewhere; it remains subject
            # to the consumption guard, not an inferred declaration.
            if type(tool) is not SubagentTool or not isinstance(tool._runtime, CayuApp):
                continue
            for spec in tool._agents.values():
                if spec.mode in (
                    SubagentExecutionMode.FOREGROUND,
                    SubagentExecutionMode.BACKGROUND,
                ):
                    pending.append(
                        (tool._runtime, RunRequest(agent_name=spec.agent_name, messages=[]))
                    )
    return tuple(providers.values())


def _assertion_positional_providers(
    assertions: Sequence[EvalAssertion],
) -> tuple[ScriptedModelProvider, ...]:
    from cayu.evals.judges import LLMJudge, StructuredLLMJudge
    from cayu.evals.portable_assertions import (
        _CompiledModelJudgeAssertion,
        _CompiledStructuredModelJudgeAssertion,
    )

    providers: dict[int, ScriptedModelProvider] = {}
    for assertion in assertions:
        if (
            type(assertion) is _CompiledModelJudgeAssertion
            or type(assertion) is _CompiledStructuredModelJudgeAssertion
        ):
            judge = assertion._judge
        elif type(assertion) is LLMJudge or type(assertion) is StructuredLLMJudge:
            judge = assertion
        else:
            continue
        # Judges run with a zero-application-tool ceiling. Their own model is
        # attributable, but registered subagent tools are not execution routes.
        try:
            target = judge._app.resolve_run_model_target(
                RunRequest(agent_name=judge._agent_name, messages=[])
            )
        except (KeyError, ValueError, RuntimeError):
            continue  # Preserve ordinary judge configuration error reporting.
        provider = judge._app.get_provider(target.provider_name)
        if isinstance(provider, ScriptedModelProvider) and provider._response_factory is None:
            providers[id(provider)] = provider
    return tuple(providers.values())


def _require_scripted_provider_concurrency(
    app: CayuApp,
    cases: Sequence[EvalCase],
    *,
    trials: int,
    max_concurrency: int,
    completed_trials: Mapping[tuple[str, int], tuple[EvalTrialResult, _EvalTrialPublicData]]
    | None = None,
    completed_slots: frozenset[tuple[str, int]] = frozenset(),
    workflow_target: WorkflowEvalTarget | None = None,
) -> dict[str, tuple[ScriptedModelProvider, ...]]:
    validated = _validated_completed_trials(cases, trials, completed_trials or {})
    restored = validated.keys() | completed_slots
    participating: dict[str, tuple[ScriptedModelProvider, ...]] = {}
    seen: set[int] = set()
    for case in cases:
        pending = sum((case.id, number) not in restored for number in range(1, trials + 1))
        if not pending:
            continue
        if workflow_target is None:
            candidates = _case_positional_providers(app, case.request)
        elif workflow_target.instance_scope.value == "shared":
            # Reserve declared resources before an asynchronous workflow factory
            # runs. Per-trial factories instead prove creation ownership.
            candidates = tuple(
                provider
                for name in app.list_providers()
                if isinstance(provider := app.get_provider(name), ScriptedModelProvider)
                and provider._response_factory is None
            )
        else:
            candidates = ()
        providers = tuple(
            {
                id(provider): provider
                for provider in (*candidates, *_assertion_positional_providers(case.assertions))
            }.values()
        )
        for provider in providers:
            if max_concurrency > 1 and (id(provider) in seen or pending > 1):
                raise ValueError(
                    "Concurrent eval suites cannot share positional ScriptedModelProvider "
                    "instances across trials; use response_factory or isolated providers."
                )
            seen.add(id(provider))
        if providers:
            participating[case.id] = providers
    return participating


async def _schedule_suite_trials(
    suite: EvalSuite,
    *,
    trials: int,
    max_concurrency: int,
    trial_policy: EvalSuiteTrialPolicyV1,
    public_output_preview_bytes: int | None,
    execution_capacity: EvalExecutionCapacity | None,
    completed_trials: Mapping[tuple[str, int], tuple[EvalTrialResult, _EvalTrialPublicData]],
    trial_completed: TrialCompletionCallback | None,
    execute_trial: Callable[
        [EvalCase, int], Awaitable[tuple[EvalTrialResult, _EvalTrialPublicData | None]]
    ],
    group_serial_trials: bool = False,
    scripted_providers_by_case: Mapping[str, tuple[ScriptedModelProvider, ...]] | None = None,
    require_owned_scripted_providers: bool = False,
    trial_schedule: _ClaimedTrialSchedule | None = None,
) -> tuple[list[EvalCaseResult], dict[str, tuple[_EvalTrialPublicData, ...]] | None]:
    """Own capacity through reconciliation/publication and preserve ordered recovered slots.

    With ``trial_schedule``, only the claim loops are limited to this worker's
    share. Trial ownership still follows the whole run's ``max_concurrency``.
    The run's owner aggregates every worker's retained trials in trial order.
    """
    # Schedule concrete trials, not whole cases, so one repeated case can consume
    # the configured concurrency. Positional slots preserve authored case order
    # and numeric trial order regardless of completion order.
    slots: list[list[tuple[EvalTrialResult, _EvalTrialPublicData | None] | None]] = [
        [None] * trials for _ in suite.cases
    ]
    case_by_id = {case.id: index for index, case in enumerate(suite.cases)}
    restored = _validated_completed_trials(suite.cases, trials, completed_trials)
    for key, execution in restored.items():
        case_id, trial_number = key
        slots[case_by_id[case_id]][trial_number - 1] = execution
    # Reservations must follow restored, validated slots, including shared
    # workflow declarations. Completed-only recovery acquires no providers.
    completed_slots = (
        trial_schedule.completed_slots if trial_schedule is not None else restored.keys()
    )
    scripted_providers_by_case = {
        case.id: (scripted_providers_by_case or {}).get(case.id, ())
        for case in suite.cases
        if any((case.id, number) not in completed_slots for number in range(1, trials + 1))
    }
    semaphore = asyncio.Semaphore(max_concurrency)
    admission = current_launch_admission()
    running_trials = 0

    def count_running_trials() -> int:
        return running_trials

    async def _execute(case: EvalCase, trial_number: int) -> TrialExecution:
        nonlocal running_trials
        running_trials += 1
        try:
            # Nested evaluations are not additional cases of this CLI launch.
            with (
                admission_scope(None),
                observe_eval_trial(case.id, trial_number),
                _scripted_eval_trial(
                    concurrent=max_concurrency > 1,
                    providers=scripted_providers_by_case.get(case.id, ()),
                    require_owned=require_owned_scripted_providers,
                ),
            ):
                execution = await execute_trial(case, trial_number)
                observe_eval_trial_result(execution[0])
        finally:
            running_trials -= 1
        return execution

    async def _run_slot(index: int, case: EvalCase, trial_number: int) -> None:
        async with semaphore:
            capacity_slot = (
                nullcontext() if execution_capacity is None else execution_capacity.slot()
            )
            async with capacity_slot:
                if admission is not None:
                    await admission.admit(case.id, trial_number)
                execution = await _execute(case, trial_number)
                result, public_data = execution
                if trial_completed is not None:
                    if public_data is None:
                        raise RuntimeError("Durable trial execution lost its public projection.")
                    await trial_completed(case.id, result, public_data)
                slots[index][trial_number - 1] = execution

    if trial_schedule is not None:
        pending = len(suite.cases) * trials - len(completed_slots)
        if not pending:
            return [], None
        claims = trial_schedule.claims

        async def run_claimed_trials() -> None:
            while True:
                capacity_slot = (
                    nullcontext() if execution_capacity is None else execution_capacity.slot()
                )
                # Claim only with capacity in hand, so a busy process leaves the
                # trial to another worker instead of holding it while it waits.
                async with capacity_slot:
                    claimed = await claims.claim()
                    if claimed is not None:
                        await _run_claimed_trial(claimed)
                        continue
                if not await claims.wait():
                    return

        async def _run_claimed_trial(claimed: _ClaimedTrial) -> None:
            async def execute() -> TrialExecution:
                index = case_by_id.get(claimed.case_id)
                if index is None or not 1 <= claimed.trial_number <= trials:
                    raise RuntimeError("A claimed eval trial is not a trial of this suite.")
                if (claimed.case_id, claimed.trial_number) in completed_slots:
                    raise RuntimeError("A claimed eval trial already has a checkpoint.")
                case = suite.cases[index]
                if admission is not None:
                    await admission.admit(case.id, claimed.trial_number)
                return await _execute(case, claimed.trial_number)

            await claimed.settle(execute)

        with _scripted_eval_invocation(
            provider for providers in scripted_providers_by_case.values() for provider in providers
        ):
            # Only the owner opens slots, after validation and reservation so
            # no helper can dispatch a trial of a rejected suite.
            if trial_schedule.open_trials is not None:
                await trial_schedule.open_trials()
            async with asyncio.TaskGroup() as group:
                for _ in range(min(trial_schedule.local_concurrency, pending)):
                    group.create_task(run_claimed_trials())
        return [], None

    pending_slots = (
        (index, case, trial_number)
        for index, case in enumerate(suite.cases)
        for trial_number in range(1, trials + 1)
        if slots[index][trial_number - 1] is None
    )
    # Trials in one process share its one CPU core; warn when they saturate it.
    lag_monitor = EventLoopLagMonitor(active_sessions=count_running_trials)
    lag_monitor.start()
    try:
        with _scripted_eval_invocation(
            provider
            for providers in (scripted_providers_by_case or {}).values()
            for provider in providers
        ):
            if max_concurrency == 1 and not group_serial_trials:
                # Preserve direct cancellation identity for the sequential policy.
                for index, case, trial_number in pending_slots:
                    await _run_slot(index, case, trial_number)
            else:
                async with asyncio.TaskGroup() as group:
                    for index, case, trial_number in pending_slots:
                        group.create_task(_run_slot(index, case, trial_number))
    finally:
        lag_monitor.stop()

    results: list[EvalCaseResult] = []
    public_data_by_case: dict[str, tuple[_EvalTrialPublicData, ...]] = {}
    for index, case in enumerate(suite.cases):
        executions = [execution for execution in slots[index] if execution is not None]
        if len(executions) != trials:
            raise RuntimeError("Concurrent eval execution lost a trial result.")
        started_at = min(result.started_at for result, _public_data in executions)
        completed_at = max(result.completed_at for result, _public_data in executions)
        results.append(
            _aggregate_trials(
                case,
                [result for result, _ in executions],
                started_at=started_at,
                completed_at=completed_at,
                trial_policy=trial_policy,
            )
        )
        if public_output_preview_bytes is not None:
            retained_public_data: list[_EvalTrialPublicData] = []
            for _, public_data in executions:
                if public_data is None:
                    raise RuntimeError("Corpus trial execution lost its public projection.")
                retained_public_data.append(public_data)
            public_data_by_case[case.id] = tuple(retained_public_data)
    return results, None if public_output_preview_bytes is None else public_data_by_case


async def run_eval_case(
    app: CayuApp,
    case: EvalCase,
    *,
    suite_id: str,
    retain_trajectory: bool = False,
    retain_final_output: bool = True,
    timeout_seconds: float | None = None,
    trials: int = 1,
    trial_policy: EvalSuiteTrialPolicyV1 | None = None,
) -> EvalCaseResult:
    """Run one case one or more times and retain every concrete trial.

    Every trial receives a fresh concrete session ID; an authored request session ID is never
    reused as concrete state, but remains result provenance and the causal-accounting fallback.
    Aggregate fields are deterministic projections of the ordered ``result.trials`` tuple.
    No trial is selected as a representative and no trial evidence is overwritten.
    """
    if type(case) is not EvalCase:
        raise TypeError("run_eval_case requires an EvalCase.")
    case = _detach_eval_case(case)
    _validate_trials(trials, "run_eval_case trials")
    if trial_policy is None:
        validated_trial_policy = EvalSuiteTrialPolicyV1.create(trial_count=trials)
    elif type(trial_policy) is EvalSuiteTrialPolicyV1:
        validated_trial_policy = EvalSuiteTrialPolicyV1.model_validate(
            trial_policy.model_dump(mode="json")
        )
    else:
        raise TypeError("run_eval_case trial_policy must be an exact policy or None.")
    if validated_trial_policy.trial_count != trials:
        raise ValueError("run_eval_case trial_policy must match trials.")
    memory_attribution_read_lifecycle = _FreshMemoryAttributionReadLifecycle(max_operations=1)
    async with memory_attribution_read_lifecycle:
        result, _ = await _run_eval_case(
            app,
            case,
            suite_id=suite_id,
            retain_trajectory=retain_trajectory,
            retain_final_output=retain_final_output,
            timeout_seconds=timeout_seconds,
            trials=trials,
            trial_policy=validated_trial_policy,
            public_output_preview_bytes=None,
            memory_attribution_bounds=eval_memory_attribution_bounds_for_trial_count(trials),
            memory_attribution_source_limit=eval_memory_attribution_source_limit_for_trial_count(
                trials
            ),
            memory_attribution_max_bytes=eval_memory_attribution_max_bytes_for_trial_count(trials),
            memory_attribution_read_lifecycle=memory_attribution_read_lifecycle,
        )
    return result


async def _run_eval_case(
    app: CayuApp,
    case: EvalCase,
    *,
    suite_id: str,
    retain_trajectory: bool,
    retain_final_output: bool,
    timeout_seconds: float | None,
    trials: int,
    trial_policy: EvalSuiteTrialPolicyV1,
    public_output_preview_bytes: int | None,
    memory_attribution_bounds: MemoryAttributionBounds,
    memory_attribution_source_limit: int,
    memory_attribution_max_bytes: int,
    memory_attribution_read_lifecycle: _FreshMemoryAttributionReadLifecycle,
    run_stream: Callable[[RunRequest], AsyncIterator[Event]] | None = None,
    trial_request_transform: TrialRequestTransform | None = None,
) -> tuple[EvalCaseResult, tuple[_EvalTrialPublicData, ...] | None]:
    if type(retain_final_output) is not bool:
        raise TypeError("run_eval_case retain_final_output must be a bool.")
    if not retain_final_output and retain_trajectory:
        raise ValueError("run_eval_case cannot discard final output while retaining trajectories.")
    if public_output_preview_bytes is not None and retain_final_output:
        raise ValueError("run_eval_case public output projection requires final-output disposal.")
    _validate_public_output_preview_bytes(
        public_output_preview_bytes,
        "run_eval_case public_output_preview_bytes",
    )
    _validate_trials(trials, "run_eval_case trials")
    if type(trial_policy) is not EvalSuiteTrialPolicyV1:
        raise TypeError("run_eval_case trial_policy must be an exact EvalSuiteTrialPolicyV1.")
    if trial_policy.trial_count != trials:
        raise ValueError("run_eval_case trial_policy must match trials.")
    _validate_timeout_seconds(timeout_seconds, "run_eval_case timeout_seconds")
    started_at = datetime.now(UTC)
    providers = _require_scripted_provider_concurrency(
        app, (case,), trials=trials, max_concurrency=1
    ).get(case.id, ())
    require_workspace_fixtures_ready(
        app, (case,), pending_trials={case.id: trials}, max_concurrency=1
    )
    trial_executions = []
    with _scripted_eval_invocation(providers):
        for trial_number in range(1, trials + 1):
            with _scripted_eval_trial(concurrent=False, providers=providers):
                execution = await _run_case_once_with_public_projection(
                    app,
                    case,
                    trial_number=trial_number,
                    suite_id=suite_id,
                    retain_trajectory=retain_trajectory,
                    retain_final_output=retain_final_output,
                    timeout_seconds=timeout_seconds,
                    public_output_preview_bytes=public_output_preview_bytes,
                    memory_attribution_bounds=memory_attribution_bounds,
                    memory_attribution_source_limit=memory_attribution_source_limit,
                    memory_attribution_max_bytes=memory_attribution_max_bytes,
                    memory_attribution_read_lifecycle=memory_attribution_read_lifecycle,
                    run_stream=run_stream,
                    trial_request_transform=trial_request_transform,
                )
                trial_executions.append(execution)
    trial_results = [result for result, _ in trial_executions]
    trial_public_data: tuple[_EvalTrialPublicData, ...] | None = None
    if public_output_preview_bytes is not None:
        retained_public_data: list[_EvalTrialPublicData] = []
        for _, public_data in trial_executions:
            if public_data is None:
                raise RuntimeError("Corpus trial execution lost its public projection.")
            retained_public_data.append(public_data)
        trial_public_data = tuple(retained_public_data)
    completed_at = datetime.now(UTC)
    return (
        _aggregate_trials(
            case,
            trial_results,
            started_at=started_at,
            completed_at=completed_at,
            trial_policy=trial_policy,
        ),
        trial_public_data,
    )


async def _run_case_once(
    app: CayuApp,
    case: EvalCase,
    *,
    trial_number: int,
    suite_id: str,
    retain_trajectory: bool = False,
    retain_final_output: bool = True,
    timeout_seconds: float | None = None,
    memory_attribution_bounds: MemoryAttributionBounds | None = None,
    memory_attribution_source_limit: int | None = None,
    memory_attribution_max_bytes: int | None = None,
) -> EvalTrialResult:
    memory_attribution_read_lifecycle = _FreshMemoryAttributionReadLifecycle(max_operations=1)
    async with memory_attribution_read_lifecycle:
        result, _ = await _run_case_once_with_public_projection(
            app,
            case,
            trial_number=trial_number,
            suite_id=suite_id,
            retain_trajectory=retain_trajectory,
            retain_final_output=retain_final_output,
            timeout_seconds=timeout_seconds,
            public_output_preview_bytes=None,
            memory_attribution_bounds=(
                memory_attribution_bounds or standard_eval_memory_attribution_bounds()
            ),
            memory_attribution_source_limit=(
                EVAL_MEMORY_ATTRIBUTION_MAX_SOURCES
                if memory_attribution_source_limit is None
                else memory_attribution_source_limit
            ),
            memory_attribution_max_bytes=(
                EVAL_MEMORY_ATTRIBUTION_MAX_BYTES
                if memory_attribution_max_bytes is None
                else memory_attribution_max_bytes
            ),
            memory_attribution_read_lifecycle=memory_attribution_read_lifecycle,
        )
    return result


_WORKFLOW_EVAL_EVENT_PAGE_SIZE = 5_000
_WORKFLOW_EVAL_MAX_EVENTS = 10_000


async def _load_workflow_eval_records(
    app: CayuApp,
    *,
    session_id: str,
    workflow_name: str | None,
    max_bytes: int | None = None,
    max_record_bytes: int | None = None,
    max_events: int = _WORKFLOW_EVAL_MAX_EVENTS,
) -> tuple[EventRecord, ...]:
    from cayu._validation import compact_json_utf8_size

    records: list[EventRecord] = []
    consumed_bytes = 0
    page_size = _WORKFLOW_EVAL_EVENT_PAGE_SIZE if max_bytes is None else 1
    after_sequence = 0
    while True:
        query = EventQuery(
            session_id=session_id,
            workflow_name=workflow_name,
            after_sequence=after_sequence,
            limit=page_size,
        )
        if max_bytes is None:
            page = await app.session_store.query_events(query)
        else:
            remaining = max_bytes - consumed_bytes
            page = await app.session_store.query_events_bounded(
                query,
                max_bytes=max(
                    1, (3 * min(remaining, max_record_bytes or remaining) + 1) // 2 + 256
                ),
            )
            for record in page:
                size = compact_json_utf8_size(record.model_dump(mode="json"))
                consumed_bytes += size
                if consumed_bytes > max_bytes or (
                    max_record_bytes is not None and size > max_record_bytes
                ):
                    raise WorkflowEvalFailure(
                        WorkflowEvalFailureCode.COMPLETION_CONFLICT,
                        "Workflow root evidence exceeds its byte budget.",
                        terminal_code=TerminalSessionEvidenceErrorCode.RECORD_BYTES_EXCEEDED
                        if max_record_bytes is not None and size > max_record_bytes
                        else TerminalSessionEvidenceErrorCode.TOTAL_BYTES_EXCEEDED,
                        limit=max_record_bytes
                        if max_record_bytes is not None and size > max_record_bytes
                        else max_bytes,
                        observed=size
                        if max_record_bytes is not None and size > max_record_bytes
                        else consumed_bytes,
                    )
        if not page:
            break
        if any(type(record) is not EventRecord for record in page):
            raise WorkflowEvalFailure(
                WorkflowEvalFailureCode.TARGET_FAILED,
                "Workflow evidence store returned an invalid event record.",
            )
        if any(record.sequence <= after_sequence for record in page):
            raise WorkflowEvalFailure(
                WorkflowEvalFailureCode.COMPLETION_CONFLICT,
                "Workflow evidence contains a non-monotonic event sequence.",
            )
        if any(
            record.event.session_id != session_id
            or (workflow_name is not None and record.event.workflow_name != workflow_name)
            for record in page
        ) or any(later.sequence <= earlier.sequence for earlier, later in pairwise(page)):
            raise WorkflowEvalFailure(
                WorkflowEvalFailureCode.COMPLETION_CONFLICT,
                "Workflow evidence contains conflicting record identity or order.",
            )
        records.extend(page)
        if len(records) > max_events:
            raise WorkflowEvalFailure(
                WorkflowEvalFailureCode.COMPLETION_CONFLICT,
                "Workflow evidence exceeds the bounded event limit.",
                terminal_code=TerminalSessionEvidenceErrorCode.EVENT_LIMIT_EXCEEDED,
                limit=max_events,
                observed=len(records),
            )
        after_sequence = page[-1].sequence
        if len(page) < page_size:
            break
    if len({record.event.id for record in records}) != len(records):
        raise WorkflowEvalFailure(
            WorkflowEvalFailureCode.COMPLETION_CONFLICT,
            "Workflow evidence contains duplicate event identities.",
        )
    return tuple(records)


def _current_workflow_completion(
    records: tuple[EventRecord, ...],
    *,
    workflow_name: str,
) -> tuple[str, EventRecord]:
    attempts = tuple(
        record
        for record in records
        if record.event.type == WORKFLOW_ATTEMPT_EVENT_TYPE
        and isinstance(record.event.payload.get("attempt_id"), str)
        and record.event.payload.get("attempt_id")
    )
    if not attempts:
        raise WorkflowEvalFailure(
            WorkflowEvalFailureCode.COMPLETION_MISSING,
            "Workflow current-attempt evidence is missing.",
        )
    attempt_id = str(attempts[-1].event.payload["attempt_id"])
    current = tuple(
        record for record in records if record.event.payload.get("attempt_id") == attempt_id
    )
    markers = tuple(
        record for record in current if record.event.type == WORKFLOW_ATTEMPT_EVENT_TYPE
    )
    starts = tuple(record for record in current if record.event.type == EventType.WORKFLOW_STARTED)
    completions = tuple(
        record for record in current if record.event.type == EventType.WORKFLOW_COMPLETED
    )
    if not completions:
        raise WorkflowEvalFailure(
            WorkflowEvalFailureCode.COMPLETION_MISSING,
            "Workflow current-attempt completion evidence is missing.",
        )
    if len(markers) != 1 or len(starts) != 1 or len(completions) != 1:
        raise WorkflowEvalFailure(
            WorkflowEvalFailureCode.COMPLETION_CONFLICT,
            "Workflow current-attempt boundary evidence is conflicting.",
        )
    completion = completions[0]
    if (
        completion.event.workflow_name != workflow_name
        or markers[0].sequence >= starts[0].sequence
        or starts[0].sequence >= completion.sequence
    ):
        raise WorkflowEvalFailure(
            WorkflowEvalFailureCode.COMPLETION_CONFLICT,
            "Workflow current-attempt completion evidence is invalid.",
        )
    if completion.sequence != current[-1].sequence:
        raise WorkflowEvalFailure(
            WorkflowEvalFailureCode.COMPLETION_CONFLICT,
            "Workflow current-attempt evidence continues after completion.",
        )
    return attempt_id, completion


def _workflow_root_sha256(
    session: Session,
    records: tuple[EventRecord, ...],
    *,
    version: str = "framed-v2",
) -> str:
    from cayu._validation import canonical_durable_json_bytes

    if version == "document-v1":
        # Saved anchors without a version used this exact bounded document.
        return hashlib.sha256(
            canonical_durable_json_bytes(
                {
                    "session": session.model_dump(mode="json"),
                    "records": [record.model_dump(mode="json") for record in records],
                },
                "workflow attempt root",
            )
        ).hexdigest()
    if version != "framed-v2":
        raise ValueError("Unsupported workflow root hash version.")

    from cayu.events import validate_event_envelope

    # Domain separation, followed by one session frame and ordered record frames.
    # Each frame is an unsigned 8-byte big-endian byte length and canonical JSON.
    # Only one record's encoding is materialized; durable limits still apply to
    # each document, never to the accumulated history.
    digest = hashlib.sha256(b"cayu.workflow-attempt-root.framed-v2\0")
    encoded = canonical_durable_json_bytes(session.model_dump(mode="json"), "workflow session")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)
    del encoded
    for record in records:
        # Validate before JSON-mode serialization can normalize invalid values.
        validate_event_envelope(record.event)
        encoded = canonical_durable_json_bytes(
            record.model_dump(mode="json"), "workflow event record"
        )
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        del encoded
    return digest.hexdigest()


def _workflow_structured_sha256(value: dict[str, Any] | None) -> str:
    from cayu._validation import canonical_durable_json_bytes

    return hashlib.sha256(canonical_durable_json_bytes(value, "workflow output")).hexdigest()


async def _capture_workflow_child_probes(
    app: CayuApp,
    children: tuple[Trajectory, ...],
    requirements: ProbeRequirements,
) -> tuple[Trajectory, ...]:
    captured: list[Trajectory] = []
    for child in children:
        descendants = await _capture_workflow_child_probes(app, child.children, requirements)
        probes = await _capture_probes(app, child.session, requirements)
        captured.append(child.model_copy(update={"children": descendants, "probes": probes}))
    return tuple(captured)


def _workflow_event_count(trajectory: Trajectory) -> int:
    return len(trajectory.events) + sum(
        _workflow_event_count(child) for child in trajectory.children
    )


_PROFILE_REVALIDATION_SETTLEMENT_INITIAL_DELAY_SECONDS = 0.01
_PROFILE_REVALIDATION_SETTLEMENT_MAX_DELAY_SECONDS = 0.25


class _ProfileRevalidationSettlementUnproven(Exception):
    """Post-quiescence profile inspection stayed blocked by mutation settlement."""


async def _inspect_settled_execution_profile(
    runtime_app: CayuApp,
    request_base: RunRequest,
    *,
    deadline: float,
) -> str:
    """Inspect the target profile once workspace mutation settlement is proven.

    ``WorkspaceMutationSettlementError`` means the environment fence could not yet
    prove that an earlier mutation stopped; it says nothing about the profile. The
    inspection is retried with bounded backoff until ``deadline`` (the remaining
    target close budget). Every other failure propagates unchanged, and a
    successful inspection returns the exact fingerprint for strict comparison.
    """

    loop = asyncio.get_running_loop()
    delay = _PROFILE_REVALIDATION_SETTLEMENT_INITIAL_DELAY_SECONDS
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise _ProfileRevalidationSettlementUnproven
        attempt_deadline = asyncio.timeout_at(deadline)
        try:
            async with attempt_deadline:
                return await runtime_app.inspect_run_execution_profile(
                    copy_run_request(request_base)
                )
        except WorkspaceMutationSettlementError:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise _ProfileRevalidationSettlementUnproven from None
            await asyncio.sleep(min(delay, remaining))
            delay = min(delay * 2, _PROFILE_REVALIDATION_SETTLEMENT_MAX_DELAY_SECONDS)
        except TimeoutError:
            if not attempt_deadline.expired():
                raise
            raise _ProfileRevalidationSettlementUnproven from None


_WORKFLOW_FAILURE_DIAGNOSTICS = {
    WorkflowEvalFailureCode.TARGET_FAILED: EvalTrialDiagnosticCode.WORKFLOW_TARGET_FAILED,
    WorkflowEvalFailureCode.EXECUTION_FAILED: (EvalTrialDiagnosticCode.WORKFLOW_EXECUTION_FAILED),
    WorkflowEvalFailureCode.COMPLETION_MISSING: (
        EvalTrialDiagnosticCode.WORKFLOW_COMPLETION_MISSING
    ),
    WorkflowEvalFailureCode.COMPLETION_CONFLICT: (
        EvalTrialDiagnosticCode.WORKFLOW_COMPLETION_CONFLICT
    ),
    WorkflowEvalFailureCode.ATTEMPT_SUPERSEDED: (
        EvalTrialDiagnosticCode.WORKFLOW_ATTEMPT_SUPERSEDED
    ),
    WorkflowEvalFailureCode.PROJECTOR_FAILED: EvalTrialDiagnosticCode.WORKFLOW_PROJECTOR_FAILED,
    WorkflowEvalFailureCode.OUTPUT_INVALID: EvalTrialDiagnosticCode.WORKFLOW_OUTPUT_INVALID,
    WorkflowEvalFailureCode.QUIESCENCE_FAILED: (EvalTrialDiagnosticCode.WORKFLOW_QUIESCENCE_FAILED),
}


async def _release_workflow_trial(
    release: Callable[[], Awaitable[None]], timeout_seconds: float
) -> None:
    """Let go of what a trial's factory built. The trial is decided, so a failure is logged."""

    try:
        async with asyncio.timeout(timeout_seconds):
            await release()
    except Exception:
        logger.warning("Releasing a workflow trial's application failed.", exc_info=True)


async def _run_workflow_case_once_with_public_projection(
    target: WorkflowEvalTarget,
    case: EvalCase,
    *,
    trial_number: int,
    suite_id: str,
    run_id: str,
    retain_trajectory: bool,
    retain_final_output: bool,
    timeout_seconds: float | None,
    public_output_preview_bytes: int | None,
    memory_attribution_bounds: MemoryAttributionBounds | None,
    memory_attribution_source_limit: int | None,
    memory_attribution_max_bytes: int | None,
    memory_attribution_read_lifecycle: _FreshMemoryAttributionReadLifecycle,
    workflow_instance_tracker: _WorkflowInstanceTracker,
    workflow_execution_profile_fingerprint: str,
    pricing: _ValidatedPricingSnapshot | None,
    trial_scope: AsyncExitStack,
) -> tuple[EvalTrialResult, _EvalTrialPublicData | None]:
    """Execute one workflow trial and bind output to durable current-attempt evidence."""

    from cayu.evals.execution import WorkflowEvalTarget

    if type(target) is not WorkflowEvalTarget:
        raise TypeError("workflow target execution requires an exact WorkflowEvalTarget.")
    started_at = datetime.now(UTC)
    workflow_identity = target.identity()
    app_manifest = target.app.describe()
    root_session_id = workflow_eval_trial_session_id(
        target_revision=workflow_identity.revision,
        run_id=run_id,
        suite_id=suite_id,
        case_id=case.id,
        trial_number=trial_number,
    )
    request = _isolated_trial_request(case.request).model_copy(
        update={"session_id": root_session_id, "causal_budget_id": root_session_id}
    )
    execution: WorkflowEvalExecution | None = None
    runtime_app = target.app
    trajectory: Trajectory | None = None
    final_output = ""
    structured_output: dict[str, Any] | None = None
    assertion_results: list[EvalAssertionResult] = []
    run_error: str | None = None
    diagnostic_code: EvalTrialDiagnosticCode | None = None
    public_output = EvalTrialOutputPreviewV1.unavailable()
    capture_state: _CaptureState | None = None
    capture_stage: WorkflowCaptureStage = "execution"
    partial_workflow_lifecycle: _WorkflowChildLifecycle | None = None
    capture_diagnostic: WorkflowCaptureDiagnostic | None = None
    workflow_attempt: WorkflowAttemptAnchor | None = None
    retained_workflow_output: RetainedWorkflowEvalOutput | None = None
    anchored_output: WorkflowEvalResult | None = None
    workflow_output_retention = None
    execution_status = None
    case_timed_out = False
    failure_started: Event | None = None
    failure_evidence: FailureEvidence | None = None
    failure_capture: WorkflowFailureCapture | None = None
    failure_usage: SessionUsageSummary | None = None
    publication_attempt_id: str | None = None
    publication_completion_event_id: str | None = None
    publication_record_identity: tuple[tuple[int, str], ...] | None = None
    selected_memory_bounds = MemoryAttributionBounds.model_validate(
        (memory_attribution_bounds or standard_eval_memory_attribution_bounds()).model_dump(
            mode="python"
        )
    )
    selected_memory_source_limit = (
        EVAL_MEMORY_ATTRIBUTION_MAX_SOURCES
        if memory_attribution_source_limit is None
        else memory_attribution_source_limit
    )
    selected_memory_max_bytes = (
        EVAL_MEMORY_ATTRIBUTION_MAX_BYTES
        if memory_attribution_max_bytes is None
        else memory_attribution_max_bytes
    )
    memory_attribution = EvalMemoryAttributionEvidenceV1.unavailable(
        EvalMemoryEvidenceLimitation.MISSING,
        effective_bounds=selected_memory_bounds,
        effective_source_limit=selected_memory_source_limit,
        effective_max_bytes=selected_memory_max_bytes,
    )

    async def observe_failure() -> None:
        nonlocal failure_capture, failure_usage
        try:
            async with asyncio.timeout(target.close_timeout_seconds):
                failure_capture, failure_usage = await capture_failed_workflow(
                    runtime_app,
                    session_id=root_session_id,
                    workflow_name=target.workflow_spec.name,
                    started=failure_started,
                    bounds=target.capture_bounds,
                    load_records=_load_workflow_eval_records,
                )
        except Exception as error:
            failure_capture = WorkflowFailureCapture(
                session_id=root_session_id,
                diagnostics=(
                    WorkflowCaptureDiagnostic(
                        stage="execution",
                        code=SessionTrajectoryErrorCode.DEADLINE_EXCEEDED
                        if isinstance(error, TimeoutError)
                        else SessionTrajectoryErrorCode.EVIDENCE_READ_FAILED,
                        session_id=root_session_id,
                        bounds=target.capture_bounds,
                    ),
                ),
            )
            failure_usage = None

    try:
        # A trial can run inside the deployed application. The scope marks every session
        # the trial creates, and every session under them, as an eval trial, which keeps
        # them out of the human-attention handoff and out of Cayu Cloud's measures.
        async with (
            eval_trial_scope(),
            execution_deadline_scope(
                ExecutionDeadline.after(timeout_seconds, source="evaluator", scope="case")
            ),
        ):
            invocation = WorkflowEvalInvocation(
                run_id=run_id,
                suite_id=suite_id,
                case_id=case.id,
                trial_number=trial_number,
                workflow_run_id=root_session_id,
                idempotency_key=f"cayu-eval:{root_session_id}",
                messages=tuple(request.messages),
                application_context=target.application_context,
            )
            try:
                built = target.workflow_factory(invocation)
                if inspect.isawaitable(built):
                    built = await built
            except WorkflowEvalFailure as exc:
                # The target's own public-safe words for why the trial could not start.
                raise WorkflowEvalFailure(WorkflowEvalFailureCode.TARGET_FAILED, str(exc)) from None
            except Exception as exc:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.TARGET_FAILED,
                    f"Workflow target factory failed ({type(exc).__name__}).",
                ) from None
            if type(built) is not WorkflowEvalExecution:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.TARGET_FAILED,
                    "Workflow target factory returned an invalid execution.",
                )
            execution = built
            if execution.release is not None:
                trial_scope.push_async_callback(
                    _release_workflow_trial, execution.release, target.close_timeout_seconds
                )
            workflow_instance_tracker.observe(execution)
            runtime_app = execution.app
            # Shared providers were reserved before the factory ran. Other
            # positional providers must have been constructed by this trial.
            # Validate all possible child-step providers before further awaits.
            for provider_name in runtime_app.list_providers():
                provider = runtime_app.get_provider(provider_name)
                if (
                    isinstance(provider, ScriptedModelProvider)
                    and provider._response_factory is None
                ):
                    try:
                        _claim_positional_provider(provider)
                    except ValueError as exc:
                        raise WorkflowEvalFailure(
                            WorkflowEvalFailureCode.TARGET_FAILED, str(exc)
                        ) from None
            observe_eval_session(runtime_app.session_store, root_session_id)
            if runtime_app.describe().fingerprint != app_manifest.fingerprint:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.TARGET_FAILED,
                    "Workflow target application manifest does not match its declared identity.",
                )
            try:
                # Read a factory app's bindings before each trial unless its own
                # background task already refreshes them. A shared app can retain
                # a snapshot from an earlier trial with a different binding.
                reference = target.app._model_slots_reader
                reader = runtime_app._model_slots_reader
                if (
                    reference is not None
                    and reference.snapshot is not None
                    and reader is not None
                    and reader is not reference
                    and reader._task is None
                    and runtime_app.model_slots()
                ):
                    await reader.poll_once()
                runtime_execution_profile_fingerprint = (
                    await runtime_app.inspect_run_execution_profile(
                        copy_run_request(target.request_base)
                    )
                )
            except Exception as exc:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.TARGET_FAILED,
                    "Workflow target execution profile could not be established "
                    f"({type(exc).__name__}).",
                ) from None
            if runtime_execution_profile_fingerprint != workflow_execution_profile_fingerprint:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.TARGET_FAILED,
                    "Workflow target execution profile does not match its declared identity.",
                )
            if execution.workflow.spec != target.workflow_spec:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.TARGET_FAILED,
                    "Workflow target factory returned a different workflow specification.",
                )
            try:
                async for emitted in execution.workflow.run(root_session_id):
                    if type(emitted) is not Event:
                        raise TypeError("workflow run yielded a non-Event value")
                    if emitted.type == EventType.WORKFLOW_STARTED and failure_started is None:
                        failure_started = emitted
            except Exception as exc:
                summary, failure_evidence = workflow_exception_diagnostic(
                    exc, phase="execution", stage=capture_stage
                )
                if exception_tree_contains(exc, (WorkflowSupersededError,)):
                    raise WorkflowEvalFailure(
                        WorkflowEvalFailureCode.ATTEMPT_SUPERSEDED,
                        "Workflow attempt was superseded during execution.",
                    ) from None
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.EXECUTION_FAILED,
                    summary,
                ) from None

            capture_stage = "terminal_load"
            workflow_session = await runtime_app.session_store.load(root_session_id)
            if (
                workflow_session is None
                or workflow_session.status is not SessionStatus.COMPLETED
                or workflow_session.provider_name != WORKFLOW_JOURNAL_PROVIDER
                or workflow_session.agent_name != target.workflow_spec.name
            ):
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.COMPLETION_MISSING,
                    "Workflow journal anchor is missing or invalid.",
                )
            records = await _load_workflow_eval_records(
                runtime_app,
                session_id=root_session_id,
                workflow_name=target.workflow_spec.name,
            )
            attempt_id, completion = _current_workflow_completion(
                records,
                workflow_name=target.workflow_spec.name,
            )
            execution_status = "completed"
            capture_stage = "result_projection"
            terminal = WorkflowEvalTerminalEvidence(
                workflow_run_id=root_session_id,
                workflow_name=target.workflow_spec.name,
                attempt_id=attempt_id,
                completion_event=completion.event,
            )
            try:
                projected = target.result_projector(terminal)
                if inspect.isawaitable(projected):
                    projected = await projected
            except Exception as exc:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.PROJECTOR_FAILED,
                    f"Workflow result projector failed ({type(exc).__name__}).",
                ) from None
            if type(projected) is not WorkflowEvalResult:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.OUTPUT_INVALID,
                    "Workflow result projector returned an invalid result.",
                )
            try:
                projected = WorkflowEvalResult.model_validate(
                    projected.model_dump(mode="python", round_trip=True, warnings="none")
                )
            except (TypeError, ValueError):
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.OUTPUT_INVALID,
                    "Workflow result projector returned an invalid result.",
                ) from None

            latest_records = await _load_workflow_eval_records(
                runtime_app,
                session_id=root_session_id,
                workflow_name=target.workflow_spec.name,
            )
            latest_attempt_id, latest_completion = _current_workflow_completion(
                latest_records,
                workflow_name=target.workflow_spec.name,
            )
            if latest_attempt_id != attempt_id or latest_completion.event.id != completion.event.id:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.ATTEMPT_SUPERSEDED,
                    "Workflow attempt changed while its result was being projected.",
                )

            final_output = projected.final_output
            structured_output = projected.structured_output
            output_evidence = WorkflowEvalOutputEvidenceV1(
                target_revision=workflow_identity.revision,
                projector_revision=workflow_identity.result_projector_revision,
                workflow_name=target.workflow_spec.name,
                attempt_id=attempt_id,
                completion_event_id=completion.event.id,
                input_message_count=len(request.messages),
                input_messages_sha256=workflow_eval_input_messages_sha256(tuple(request.messages)),
                final_output_sha256=workflow_eval_output_sha256(final_output),
                structured_output=structured_output,
            )
            workflow_attempt = WorkflowAttemptAnchor(
                run_id=run_id,
                suite_id=suite_id,
                case_id=case.id,
                trial_number=trial_number,
                session_id=root_session_id,
                target_revision=workflow_identity.revision,
                projector_revision=workflow_identity.result_projector_revision,
                input_messages_sha256=output_evidence.input_messages_sha256,
                attempt_id=attempt_id,
                completion_event_id=completion.event.id,
                completion_sequence=completion.sequence,
                root_sha256=_workflow_root_sha256(workflow_session, latest_records),
                root_hash_version="framed-v2",
                final_output_sha256=output_evidence.final_output_sha256,
                structured_output_sha256=_workflow_structured_sha256(structured_output),
            )
            anchored_output = projected
            # Seal a detached private value before any descendant read can fail.
            # This record has no storage lifecycle beyond its owning saved report.
            workflow_output_retention = "disabled"
            if retain_final_output:
                try:
                    retained_workflow_output = RetainedWorkflowEvalOutput(
                        anchor=workflow_attempt, output=projected
                    )
                    workflow_output_retention = "retained"
                except ValueError:
                    workflow_output_retention = "limit_exceeded"
            capture_stage = "child_capture"
            capture_state = _CaptureState(
                bounds=target.capture_bounds, strict=False, fail_closed=True
            )
            children_incomplete = _IncompleteFlag()
            if not runtime_app.session_store.supports_session_lineage:
                raise SessionTrajectoryError(
                    SessionTrajectoryErrorCode.STORE_UNSUPPORTED, session_id=root_session_id
                )
            try:
                children = await _build_child_trajectories(
                    runtime_app,
                    root_session_id,
                    visited={root_session_id},
                    incomplete=children_incomplete,
                    parent_terminal_sequence=completion.sequence,
                    state=capture_state,
                )
            except SessionTrajectoryError as exc:
                # The scored output is the projector result already bound to the
                # root journal above, not child evidence. A bounded or ineligible
                # child tree therefore leaves that output scorable, while every
                # assertion that needs the tree becomes unavailable below.
                if not _child_rejection_admits_partial_evidence(exc):
                    raise
                capture_diagnostic = _workflow_capture_diagnostic(
                    capture_stage, exc, capture_state, target.capture_bounds
                )
                children = ()
                children_incomplete.value = True
                partial_workflow_lifecycle = _WorkflowChildLifecycle(
                    root_session_id, completion.sequence
                )
            capture_stage = "probe_capture"
            if capture_diagnostic is None:
                requirements = _collect_probe_requirements(case.assertions)
                children = await _capture_workflow_child_probes(
                    runtime_app,
                    children,
                    requirements,
                )
            trajectory = _workflow_trajectory_from_session(
                workflow_session,
                workflow_events=tuple(record.event for record in latest_records),
                input_messages=tuple(request.messages),
                output_evidence=output_evidence,
                final_output=final_output,
                children=children,
                children_incomplete=children_incomplete.value,
                metadata=case.metadata,
            )
            if children_incomplete.value and capture_diagnostic is None:
                raise SessionTrajectoryError(
                    SessionTrajectoryErrorCode.EVIDENCE_INCONSISTENT,
                    session_id=root_session_id,
                )
            capture_stage = "capture_revalidation"
            memory_alias_key = memory_evidence_key(runtime_app._request_footprint)
            first_memory_projection = await _owned_fresh_memory_attribution_projection(
                runtime_app,
                trajectory,
                bounds=selected_memory_bounds,
                lifecycle=memory_attribution_read_lifecycle,
            )
            # Omitted payloads still require a settled, stable child lifecycle.
            if runtime_app.session_store.supports_session_lineage:
                await _owned_fresh_capture_revalidation(
                    runtime_app,
                    capture_state,
                    root_session_id=root_session_id,
                    root_interrupted_observed_events=(),
                    lifecycle=memory_attribution_read_lifecycle,
                    partial_workflow_lifecycle=partial_workflow_lifecycle,
                )
            revalidated_memory_projection = await _owned_fresh_memory_attribution_projection(
                runtime_app,
                trajectory,
                bounds=selected_memory_bounds,
                lifecycle=memory_attribution_read_lifecycle,
            )
            if _memory_attribution_snapshot(
                first_memory_projection
            ) != _memory_attribution_snapshot(revalidated_memory_projection):
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.COMPLETION_CONFLICT,
                    "Workflow memory evidence changed before evaluation publication.",
                )
            trajectory = revalidated_memory_projection
            memory_attribution = eval_memory_attribution_evidence_from_trajectory(
                trajectory,
                effective_bounds=selected_memory_bounds,
                effective_source_limit=selected_memory_source_limit,
                effective_max_bytes=selected_memory_max_bytes,
                source_alias_key_id=(None if memory_alias_key is None else memory_alias_key.key_id),
                source_alias_key=None if memory_alias_key is None else memory_alias_key.key,
            )
            context = EvalContext(
                trajectory=trajectory,
                suite_id=suite_id,
                case_id=case.id,
                metadata=case.metadata,
                root_evidence_available=True,
            )
            scored_assertions = (
                tuple(case.assertions)
                if capture_diagnostic is None
                else tuple(
                    assertion
                    for assertion in case.assertions
                    if _assertion_reads_only_workflow_output(assertion)
                )
            )
            prepared, prepared_error = _prepare_portable_evidence(
                scored_assertions,
                context,
                runtime_app=runtime_app,
                memory_attribution_evidence=memory_attribution,
            )
            if public_output_preview_bytes is not None and prepared is not None:
                public_output = EvalTrialOutputPreviewV1.from_retained_evidence(
                    prepared.final_output,
                    prepared.final_output_state,
                    max_preview_bytes=public_output_preview_bytes,
                )
            capture_stage = "assertion"
            assertion_results = list(
                await _evaluate_assertions_with_prepared_evidence(
                    scored_assertions,
                    context,
                    portable_evidence=prepared,
                    portable_evidence_error=prepared_error,
                    runtime_app=runtime_app,
                )
            )
            if capture_diagnostic is not None:
                assertion_results = _merge_partial_evidence_results(
                    case.assertions,
                    assertion_results,
                    capture_diagnostic=capture_diagnostic,
                    memory_attribution_evidence=memory_attribution,
                )
            capture_stage = "post_scoring_revalidation"
            assertion_error = _assertion_diagnostic(
                assertion_results,
                EvalOutcome.ERROR,
                "Assertion evaluation failed",
            )
            if assertion_error is not None:
                run_error = assertion_error
                diagnostic_code = EvalTrialDiagnosticCode.ASSERTION_EVALUATION_FAILED
            if runtime_app.session_store.supports_session_lineage:
                await _owned_fresh_capture_revalidation(
                    runtime_app,
                    capture_state,
                    root_session_id=root_session_id,
                    root_interrupted_observed_events=(),
                    lifecycle=memory_attribution_read_lifecycle,
                    partial_workflow_lifecycle=partial_workflow_lifecycle,
                )
            final_records = await _load_workflow_eval_records(
                runtime_app,
                session_id=root_session_id,
                workflow_name=target.workflow_spec.name,
            )
            final_attempt_id, final_completion = _current_workflow_completion(
                final_records,
                workflow_name=target.workflow_spec.name,
            )
            if final_attempt_id != attempt_id:
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.ATTEMPT_SUPERSEDED,
                    "Workflow attempt changed before evaluation publication.",
                )
            if final_completion.event.id != completion.event.id or tuple(
                (record.sequence, record.event.id) for record in final_records
            ) != tuple((record.sequence, record.event.id) for record in latest_records):
                raise WorkflowEvalFailure(
                    WorkflowEvalFailureCode.COMPLETION_CONFLICT,
                    "Workflow evidence changed before evaluation publication.",
                )
            publication_attempt_id = final_attempt_id
            publication_completion_event_id = final_completion.event.id
            publication_record_identity = tuple(
                (record.sequence, record.event.id) for record in final_records
            )
    except TimeoutError as exc:
        case_timed_out = True
        if execution_status != "completed" and execution is not None:
            execution_status = "failed"
            _, failure_evidence = workflow_exception_diagnostic(
                exc, phase="execution", stage=capture_stage
            )
            await observe_failure()
        run_error = f"Eval case timed out after {timeout_seconds} seconds (phase={capture_stage})."
        if execution_status == "completed":
            capture_diagnostic = WorkflowCaptureDiagnostic(
                stage=capture_stage,
                code=SessionTrajectoryErrorCode.DEADLINE_EXCEEDED,
                session_id=root_session_id,
                bounds=target.capture_bounds,
                consumed_events=0 if capture_state is None else capture_state.event_count,
                consumed_transcript_records=0
                if capture_state is None
                else capture_state.transcript_count,
                consumed_bytes=0 if capture_state is None else capture_state.total_bytes,
            )
        diagnostic_code = EvalTrialDiagnosticCode.CASE_TIMEOUT
        public_output = EvalTrialOutputPreviewV1.unavailable()
        trajectory = None
        final_output = ""
        structured_output = None
    except SessionTrajectoryError as exc:
        capture_diagnostic = _workflow_capture_diagnostic(
            capture_stage, exc, capture_state, target.capture_bounds
        )
        run_error = "Workflow capture failed: " + capture_diagnostic.model_dump_json()
        diagnostic_code = EvalTrialDiagnosticCode.WORKFLOW_CAPTURE_FAILED
        public_output = EvalTrialOutputPreviewV1.unavailable()
        trajectory = None
        final_output = ""
        structured_output = None
    except WorkflowEvalFailure as exc:
        if exc.code is WorkflowEvalFailureCode.EXECUTION_FAILED:
            execution_status = "failed"
            await observe_failure()
        run_error = str(exc)
        diagnostic_code = _WORKFLOW_FAILURE_DIAGNOSTICS[exc.code]
        public_output = EvalTrialOutputPreviewV1.unavailable()
        trajectory = None
        final_output = ""
        structured_output = None
    except Exception as exc:
        run_error, _ = workflow_exception_diagnostic(
            exc, phase="evidence_preparation", stage=capture_stage
        )
        diagnostic_code = EvalTrialDiagnosticCode.EVIDENCE_PREPARATION_FAILED
        public_output = EvalTrialOutputPreviewV1.unavailable()
        trajectory = None
        final_output = ""
        structured_output = None
    finally:
        quiescence_deadline = asyncio.get_running_loop().time() + target.close_timeout_seconds
        quiescence_succeeded = True
        if execution is not None and execution.close is not None:
            try:
                async with asyncio.timeout(target.close_timeout_seconds):
                    await execution.close()
            except Exception as exc:
                quiescence_succeeded = False
                run_error = f"Workflow target quiescence failed ({type(exc).__name__})."
                diagnostic_code = EvalTrialDiagnosticCode.WORKFLOW_QUIESCENCE_FAILED
                public_output = EvalTrialOutputPreviewV1.unavailable()
                trajectory = None
                final_output = ""
                structured_output = None
        if (
            quiescence_succeeded
            and not case_timed_out
            and capture_state is not None
            and publication_attempt_id is not None
            and publication_completion_event_id is not None
            and publication_record_identity is not None
        ):
            try:
                if runtime_app.describe().fingerprint != app_manifest.fingerprint:
                    raise WorkflowEvalFailure(
                        WorkflowEvalFailureCode.TARGET_FAILED,
                        "Workflow target application manifest changed during quiescence.",
                    )
                try:
                    settled_execution_profile_fingerprint = (
                        await _inspect_settled_execution_profile(
                            runtime_app,
                            target.request_base,
                            deadline=quiescence_deadline,
                        )
                    )
                except _ProfileRevalidationSettlementUnproven:
                    raise WorkflowEvalFailure(
                        WorkflowEvalFailureCode.QUIESCENCE_FAILED,
                        "Workflow target execution profile could not be revalidated: "
                        "workspace mutation settlement was not proven within the "
                        "target close budget (WorkspaceMutationSettlementError).",
                    ) from None
                except Exception as exc:
                    raise WorkflowEvalFailure(
                        WorkflowEvalFailureCode.TARGET_FAILED,
                        "Workflow target execution profile could not be revalidated "
                        f"({type(exc).__name__}).",
                    ) from None
                if settled_execution_profile_fingerprint != workflow_execution_profile_fingerprint:
                    raise WorkflowEvalFailure(
                        WorkflowEvalFailureCode.TARGET_FAILED,
                        "Workflow target execution profile changed during quiescence.",
                    )
                settled_records = await _load_workflow_eval_records(
                    runtime_app,
                    session_id=root_session_id,
                    workflow_name=target.workflow_spec.name,
                )
                settled_attempt_id, settled_completion = _current_workflow_completion(
                    settled_records,
                    workflow_name=target.workflow_spec.name,
                )
                if (
                    settled_attempt_id != publication_attempt_id
                    or settled_completion.event.id != publication_completion_event_id
                    or tuple((record.sequence, record.event.id) for record in settled_records)
                    != publication_record_identity
                ):
                    raise WorkflowEvalFailure(
                        WorkflowEvalFailureCode.COMPLETION_CONFLICT,
                        "Workflow evidence changed during target quiescence.",
                    )
                if runtime_app.session_store.supports_session_lineage:
                    await _owned_fresh_capture_revalidation(
                        runtime_app,
                        capture_state,
                        root_session_id=root_session_id,
                        root_interrupted_observed_events=(),
                        lifecycle=memory_attribution_read_lifecycle,
                        partial_workflow_lifecycle=partial_workflow_lifecycle,
                    )
            except WorkflowEvalFailure as exc:
                run_error = str(exc)
                diagnostic_code = _WORKFLOW_FAILURE_DIAGNOSTICS[exc.code]
                public_output = EvalTrialOutputPreviewV1.unavailable()
                trajectory = None
                final_output = ""
                structured_output = None
            except SessionTrajectoryError as exc:
                if exc.code is SessionTrajectoryErrorCode.CLOSURE_CHANGED:
                    run_error = "Workflow evidence changed during target quiescence."
                    diagnostic_code = EvalTrialDiagnosticCode.WORKFLOW_COMPLETION_CONFLICT
                else:
                    run_error = (
                        "Workflow evidence could not be revalidated after target quiescence "
                        f"({exc.code.value})."
                    )
                    diagnostic_code = EvalTrialDiagnosticCode.WORKFLOW_QUIESCENCE_FAILED
                public_output = EvalTrialOutputPreviewV1.unavailable()
                trajectory = None
                final_output = ""
                structured_output = None
            except Exception as exc:
                run_error = (
                    "Workflow evidence could not be revalidated after target quiescence "
                    f"({type(exc).__name__})."
                )
                diagnostic_code = EvalTrialDiagnosticCode.WORKFLOW_QUIESCENCE_FAILED
                public_output = EvalTrialOutputPreviewV1.unavailable()
                trajectory = None
                final_output = ""
                structured_output = None

    if workflow_attempt is not None and anchored_output is not None:
        # The anchor, retained record, and trial must describe one projection. Once an
        # attempt is anchored, later capture, quiescence, or revalidation failures
        # block scoring through status and assertions; they do not rewrite the output.
        final_output = anchored_output.final_output
        structured_output = anchored_output.structured_output
    if run_error is not None:
        assertion_results = list(
            _blocked_assertion_results(
                case.assertions,
                EvalOutcome.UNAVAILABLE
                if diagnostic_code is EvalTrialDiagnosticCode.WORKFLOW_CAPTURE_FAILED
                or failure_capture is not None
                else EvalOutcome.ERROR,
                run_error,
                memory_attribution_evidence=memory_attribution,
            )
        )
    completed_at = datetime.now(UTC)
    unavailable_reason = (
        _assertion_diagnostic(
            assertion_results, EvalOutcome.UNAVAILABLE, "Assertion evidence was unavailable"
        )
        if run_error is None
        else None
    )
    if run_error is None and capture_diagnostic is not None and not case.assertions:
        unavailable_reason = "Workflow child evidence was only partially captured."
    if diagnostic_code is EvalTrialDiagnosticCode.WORKFLOW_CAPTURE_FAILED:
        unavailable_reason = run_error
        run_error = None
    status = _trial_status(run_error, unavailable_reason, assertion_results)
    if (
        unavailable_reason is not None
        and diagnostic_code is None
        and capture_diagnostic is not None
    ):
        diagnostic_code = EvalTrialDiagnosticCode.WORKFLOW_CAPTURE_FAILED
    if (
        unavailable_reason is not None
        and diagnostic_code is not EvalTrialDiagnosticCode.WORKFLOW_CAPTURE_FAILED
    ):
        diagnostic_code = EvalTrialDiagnosticCode.ASSERTION_EVIDENCE_UNAVAILABLE
    if diagnostic_code is None:
        diagnostic_code = (
            EvalTrialDiagnosticCode.PASSED
            if status is EvalStatus.PASSED
            else EvalTrialDiagnosticCode.ASSERTION_FAILED
        )
    if capture_diagnostic is not None and status not in (EvalStatus.PASSED, EvalStatus.FAILED):
        # Only a scored partial capture publishes a preview and root-only trajectory.
        # final_output stays the anchored projection, matching the retained record.
        public_output = EvalTrialOutputPreviewV1.unavailable()
        trajectory = None
    public_data = (
        None
        if public_output_preview_bytes is None
        else _EvalTrialPublicData(diagnostic_code=diagnostic_code, output=public_output)
    )
    return (
        EvalTrialResult(
            execution_status=execution_status,
            capture_bounds=target.capture_bounds,
            capture_diagnostic=capture_diagnostic,
            failure_evidence=failure_evidence,
            failure_capture=failure_capture,
            workflow_attempt=workflow_attempt,
            retained_workflow_output=retained_workflow_output,
            workflow_output_retention=workflow_output_retention,
            trial_number=trial_number,
            status=status,
            session_id=root_session_id,
            score=_trial_score(status, assertion_results),
            final_output=final_output if retain_final_output else "",
            structured_output=structured_output if retain_final_output else None,
            assertions=tuple(assertion_results),
            error=run_error,
            unavailable_reason=unavailable_reason,
            evidence_complete=trajectory is not None and not trajectory.children_incomplete,
            events_count=failure_capture.events_count
            if failure_capture is not None
            else 0
            if trajectory is None
            else _workflow_event_count(trajectory),
            # A partial capture read no descendant usage; its root-only sum is not a total.
            usage_summary=(
                session_usage_summary_payload(failure_usage)
                if failure_usage is not None
                else None
                if failure_capture is not None
                else None
                if trajectory is None
                or trajectory.usage_summary is None
                or trajectory.children_incomplete
                else session_usage_summary_payload(trajectory.usage_summary)
            ),
            usage_evidence_state="unavailable"
            if trajectory is not None and trajectory.children_incomplete
            else None,
            cost=_workflow_trial_cost(
                pricing,
                session_id=root_session_id,
                trajectory=None if failure_capture is not None else trajectory,
            ),
            operation_outcomes=trajectory_operation_outcomes(trajectory),
            memory_attribution=memory_attribution,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=_duration_ms(started_at, completed_at),
            trajectory=trajectory if retain_trajectory else None,
        ),
        public_data,
    )


def _workflow_trial_cost(
    pricing: _ValidatedPricingSnapshot | None,
    *,
    session_id: str,
    trajectory: Trajectory | None,
) -> EvalTrialCost:
    """Price the sessions whose usage a workflow trial's usage summary adds up."""

    if trajectory is None or trajectory.children_incomplete or trajectory.usage_summary is None:
        return eval_trial_cost(pricing, session_id=session_id, events=None, evidence_complete=False)
    nodes = (
        _trajectory_nodes(trajectory)[1:]
        if trajectory.workflow_output is not None
        else (trajectory,)
    )
    return eval_trial_cost(
        pricing,
        session_id=session_id,
        events=[event for node in nodes for event in node.events],
        evidence_complete=True,
    )


async def _run_case_once_with_public_projection(
    app: CayuApp,
    case: EvalCase,
    *,
    trial_number: int,
    suite_id: str,
    retain_trajectory: bool = False,
    retain_final_output: bool = True,
    timeout_seconds: float | None = None,
    public_output_preview_bytes: int | None = None,
    run_stream: Callable[[RunRequest], AsyncIterator[Event]] | None = None,
    trial_request_transform: TrialRequestTransform | None = None,
    memory_attribution_bounds: MemoryAttributionBounds | None = None,
    memory_attribution_source_limit: int | None = None,
    memory_attribution_max_bytes: int | None = None,
    memory_attribution_read_lifecycle: _FreshMemoryAttributionReadLifecycle,
    run_id: str | None = None,
    workflow_target: WorkflowEvalTarget | None = None,
    workflow_instance_tracker: _WorkflowInstanceTracker | None = None,
    workflow_execution_profile_fingerprint: str | None = None,
    pricing: _ValidatedPricingSnapshot | None = None,
    eval_reviewer: ApproveAsProposedReviewer | None = None,
    include_provider_error_text: bool = False,
) -> tuple[EvalTrialResult, _EvalTrialPublicData | None]:
    if workflow_target is not None:
        if run_id is None:
            raise ValueError("Workflow eval execution requires the enclosing run_id.")
        if workflow_instance_tracker is None:
            raise ValueError("Workflow eval execution requires an instance tracker.")
        if workflow_execution_profile_fingerprint is None:
            raise ValueError("Workflow eval execution requires an execution-profile identity.")
        # What a trial's factory built is released once its evidence has been read.
        async with AsyncExitStack() as trial_scope:
            return await _run_workflow_case_once_with_public_projection(
                workflow_target,
                case,
                trial_number=trial_number,
                suite_id=suite_id,
                run_id=run_id,
                retain_trajectory=retain_trajectory,
                retain_final_output=retain_final_output,
                timeout_seconds=timeout_seconds,
                public_output_preview_bytes=public_output_preview_bytes,
                memory_attribution_bounds=memory_attribution_bounds,
                memory_attribution_source_limit=memory_attribution_source_limit,
                memory_attribution_max_bytes=memory_attribution_max_bytes,
                memory_attribution_read_lifecycle=memory_attribution_read_lifecycle,
                workflow_instance_tracker=workflow_instance_tracker,
                workflow_execution_profile_fingerprint=(workflow_execution_profile_fingerprint),
                pricing=pricing,
                trial_scope=trial_scope,
            )
    # A trial's workspace checkout lives until its evidence and assertions have read it.
    async with AsyncExitStack() as workspace_scope:
        return await _run_session_case_once(
            app,
            case,
            trial_number=trial_number,
            suite_id=suite_id,
            retain_trajectory=retain_trajectory,
            retain_final_output=retain_final_output,
            timeout_seconds=timeout_seconds,
            public_output_preview_bytes=public_output_preview_bytes,
            run_stream=run_stream,
            trial_request_transform=trial_request_transform,
            memory_attribution_bounds=memory_attribution_bounds,
            memory_attribution_source_limit=memory_attribution_source_limit,
            memory_attribution_max_bytes=memory_attribution_max_bytes,
            memory_attribution_read_lifecycle=memory_attribution_read_lifecycle,
            pricing=pricing,
            workspace_scope=workspace_scope,
            eval_reviewer=eval_reviewer,
            include_provider_error_text=include_provider_error_text,
        )


async def _run_session_case_once(
    app: CayuApp,
    case: EvalCase,
    *,
    trial_number: int,
    suite_id: str,
    retain_trajectory: bool,
    retain_final_output: bool,
    timeout_seconds: float | None,
    public_output_preview_bytes: int | None,
    run_stream: Callable[[RunRequest], AsyncIterator[Event]] | None,
    trial_request_transform: TrialRequestTransform | None,
    memory_attribution_bounds: MemoryAttributionBounds | None,
    memory_attribution_source_limit: int | None,
    memory_attribution_max_bytes: int | None,
    memory_attribution_read_lifecycle: _FreshMemoryAttributionReadLifecycle,
    pricing: _ValidatedPricingSnapshot | None,
    workspace_scope: AsyncExitStack,
    eval_reviewer: ApproveAsProposedReviewer | None = None,
    include_provider_error_text: bool = False,
) -> tuple[EvalTrialResult, _EvalTrialPublicData | None]:
    """Run one trial as a session of ``app``, capture its evidence and evaluate it.

    A case with a workspace fixture gets its checkout inside the trial's deadline,
    as the first step of its run, and ``workspace_scope`` removes it afterwards.
    With ``eval_reviewer``, the reviewer approves the trial's pending tool calls,
    and each approval's continuation is part of the trial's run.
    """

    started_at = datetime.now(UTC)
    trial_request = _isolated_trial_request(case.request)
    if trial_request_transform is not None:
        transformed = trial_request_transform(
            suite_id,
            case.id,
            trial_number,
            trial_request,
        )
        if type(transformed) is not RunRequest:
            raise TypeError("trial_request_transform must return an exact RunRequest.")
        trial_request = copy_run_request(transformed)
    if trial_request.session_id is not None:
        observe_eval_session(app.session_store, trial_request.session_id)
    trial_reviewer: _TrialReviewer | None = None
    if eval_reviewer is not None:
        if trial_request.session_id is None:
            raise RuntimeError("An eval trial lost its session identity before its reviewer.")
        trial_reviewer = _TrialReviewer(
            app,
            eval_reviewer,
            trial_request.session_id,
            loop_policies=trial_request.loop_policies,
        )
    emitted_root_events: list[RunnerObservedEventIdentity] = []
    emitted_root_events_truncated = False
    root_failure_event: Event | None = None
    observed_session_id: str | None = None
    run_drained = False
    session_id: str | None = None
    run_error: str | None = None
    # The exception that ended the candidate's run, when the run raised.
    run_exception: BaseException | None = None
    # Set when the candidate's own run raised or failed while it was being set up.
    not_evaluated_reason: str | None = None
    # Set when the run stopped on a pending tool approval its case does not expect.
    approval_stop_unscored = False
    unavailable_reason: str | None = None
    evidence_complete = False
    session: Session | None = None
    events: tuple[Event, ...] = ()
    transcript: tuple[Message, ...] = ()
    usage_summary: SessionUsageSummary | None = None
    final_output = ""
    validated_answer: Event | None = None
    trajectory: Trajectory | None = None
    terminal_evidence: TerminalSessionEvidence | None = None
    capture_state = _CaptureState(bounds=SessionTrajectoryBounds(), strict=False)
    root_terminal_limits: TerminalSessionEvidenceLimits | None = None
    assertion_results: list[EvalAssertionResult] = []
    public_output = EvalTrialOutputPreviewV1.unavailable()
    diagnostic_code: EvalTrialDiagnosticCode | None = None
    fixture_workspace: Workspace | None = None
    selected_memory_bounds = MemoryAttributionBounds.model_validate(
        (memory_attribution_bounds or standard_eval_memory_attribution_bounds()).model_dump(
            mode="python"
        )
    )
    selected_memory_source_limit = (
        EVAL_MEMORY_ATTRIBUTION_MAX_SOURCES
        if memory_attribution_source_limit is None
        else memory_attribution_source_limit
    )
    selected_memory_max_bytes = (
        EVAL_MEMORY_ATTRIBUTION_MAX_BYTES
        if memory_attribution_max_bytes is None
        else memory_attribution_max_bytes
    )
    memory_alias_key = memory_evidence_key(app._request_footprint)
    memory_attribution = EvalMemoryAttributionEvidenceV1.unavailable(
        EvalMemoryEvidenceLimitation.MISSING,
        effective_bounds=selected_memory_bounds,
        effective_source_limit=selected_memory_source_limit,
        effective_max_bytes=selected_memory_max_bytes,
    )
    deadline: SignedTimeout | None = None

    def require_evidence_read_allowed() -> None:
        if deadline is not None and deadline.expired():
            raise _FreshEvalDeadlineExpired

    # asyncio.timeout(None) never expires, so the unbounded default shares the path.
    # Keep the deadline around the full case lifecycle: runtime execution, state/probe
    # capture, child traversal, and assertion evaluation all belong to one trial.
    try:
        # A trial can run inside the deployed application. The scope marks every session
        # the trial creates, and every session under them, as an eval trial, which keeps
        # them out of the human-attention handoff and out of Cayu Cloud's measures.
        async with (
            eval_trial_scope(),
            execution_deadline_scope(
                ExecutionDeadline.after(timeout_seconds, source="evaluator", scope="case")
            ) as deadline,
        ):
            try:
                if case.workspace is not None:
                    # A checkout that fails fails the trial before its session starts.
                    fixture_workspace = await workspace_scope.enter_async_context(
                        prepared_workspace_fixture(app, case.id, trial_request, case.workspace)
                    )
                stream = app.run(trial_request) if run_stream is None else run_stream(trial_request)
                if trial_reviewer is not None:
                    stream = trial_reviewer.review(stream)
                async for event in stream:
                    # Anchor the trial to the first emitted session. If app.run() ever forwards
                    # child-session events, they must not replace the root trial identity.
                    observed_session_id = observed_session_id or event.session_id
                    if event.session_id == observed_session_id:
                        if event.type == EventType.SESSION_FAILED:
                            root_failure_event = event
                        if len(emitted_root_events) < TERMINAL_SESSION_EVIDENCE_DEFAULT_MAX_EVENTS:
                            emitted_root_events.append(
                                RunnerObservedEventIdentity(
                                    session_id=event.session_id,
                                    sequence=event_durable_sequence(event),
                                    event_type=event.type,
                                )
                            )
                        else:
                            emitted_root_events_truncated = True
                run_drained = True
                require_evidence_read_allowed()
            except TimeoutError as exc:
                # A provider-originated TimeoutError is an eval run error, not the case
                # deadline. Deadline expiry arrives as cancellation and is handled below.
                run_error = _format_exception(exc)
                run_exception = exc
                diagnostic_code = EvalTrialDiagnosticCode.EXECUTION_FAILED
                not_evaluated_reason = (
                    _CANDIDATE_DID_NOT_RUN if observed_session_id is None else _CANDIDATE_RUN_FAILED
                )
            except Exception as exc:
                if exception_tree_contains(
                    exc,
                    (EvalExecutionProfileChangedError, ExecutionProfileMismatchError),
                ):
                    raise
                run_error = _format_exception(exc)
                run_exception = exc
                diagnostic_code = EvalTrialDiagnosticCode.EXECUTION_FAILED
                not_evaluated_reason = (
                    _CANDIDATE_DID_NOT_RUN if observed_session_id is None else _CANDIDATE_RUN_FAILED
                )

            candidate_session_id = observed_session_id or trial_request.session_id
            if candidate_session_id is not None:
                try:
                    root_terminal_limits = capture_state.remaining_terminal_limits(
                        candidate_session_id
                    )
                    require_evidence_read_allowed()
                    terminal_evidence = await _load_terminal_evidence(
                        app,
                        candidate_session_id,
                        limits=root_terminal_limits,
                    )
                    require_evidence_read_allowed()
                    session_id = candidate_session_id
                    session, events, transcript, usage_summary = _project_terminal_evidence(
                        terminal_evidence
                    )
                    evidence_complete = True
                except TerminalSessionEvidenceError as exc:
                    if (
                        run_error is None
                        and run_drained
                        and observed_session_id == candidate_session_id
                        and exc.code == TerminalSessionEvidenceErrorCode.SESSION_INTERRUPTED
                    ):
                        try:
                            if root_terminal_limits is None:
                                raise RuntimeError(
                                    "Exact root evidence limits were lost before interrupted recovery."
                                )
                            terminal_evidence = await _load_fresh_interrupted_evidence(
                                app,
                                candidate_session_id,
                                _through_terminal_event(emitted_root_events),
                                emitted_events_truncated=emitted_root_events_truncated,
                                limits=root_terminal_limits,
                                before_store_read=require_evidence_read_allowed,
                            )
                            require_evidence_read_allowed()
                            session, events, transcript, usage_summary = _project_terminal_evidence(
                                terminal_evidence
                            )
                            session_id = candidate_session_id
                            evidence_complete = True
                        except _FreshInterruptedEvidenceUnavailable as interrupted_exc:
                            unavailable_reason = (
                                f"Fresh interrupted evidence unavailable: {interrupted_exc}"
                            )
                            diagnostic_code = (
                                EvalTrialDiagnosticCode.INTERRUPTED_EVIDENCE_UNAVAILABLE
                            )
                        except Exception as interrupted_exc:
                            run_error = (
                                "Failed to load fresh interrupted eval evidence: "
                                f"{_format_exception(interrupted_exc)}"
                            )
                            diagnostic_code = EvalTrialDiagnosticCode.TERMINAL_EVIDENCE_FAILED
                    elif (
                        run_error is None
                        and run_drained
                        and observed_session_id == candidate_session_id
                        and exc.code
                        == TerminalSessionEvidenceErrorCode.INITIAL_TRANSCRIPT_INCOMPLETE
                        and root_failure_event is not None
                    ):
                        # The session failed while it was being set up, before its initial
                        # transcript was published, so it has no terminal snapshot. The
                        # drained stream names the cause.
                        session_id = candidate_session_id
                        run_error = _session_failure_reason((root_failure_event,))
                        diagnostic_code = EvalTrialDiagnosticCode.SESSION_FAILED
                        not_evaluated_reason = _CANDIDATE_DID_NOT_RUN
                    elif run_error is None:
                        unavailable_reason = (
                            f"Terminal evidence unavailable ({exc.code.value}): {exc}"
                        )
                        diagnostic_code = EvalTrialDiagnosticCode.TERMINAL_EVIDENCE_UNAVAILABLE
                except NotImplementedError:
                    if run_error is None:
                        unavailable_reason = (
                            "Terminal evidence unavailable: the configured session store does "
                            "not support exact terminal evidence reads."
                        )
                        diagnostic_code = EvalTrialDiagnosticCode.TERMINAL_EVIDENCE_UNAVAILABLE
                except Exception as exc:
                    if run_error is None:
                        run_error = (
                            f"Failed to load terminal eval evidence: {_format_exception(exc)}"
                        )
                        diagnostic_code = EvalTrialDiagnosticCode.TERMINAL_EVIDENCE_FAILED

            if evidence_complete:
                try:
                    # app.run() does not raise on a model/tool failure; it ends the session as
                    # SESSION_FAILED and returns normally. Surface that as an eval ERROR so a
                    # crashed run is never scored as PASSED — unless the case explicitly
                    # asserts on session status, in which case the assertion owns the outcome.
                    if (
                        run_error is None
                        and session is not None
                        and session.status == SessionStatus.FAILED
                    ):
                        failed_session_flags = tuple(
                            assertion.evaluates_failed_session for assertion in case.assertions
                        )
                        if any(type(flag) is not bool for flag in failed_session_flags):
                            raise TypeError(
                                "EvalAssertion.evaluates_failed_session must return bool."
                            )
                        if not any(failed_session_flags):
                            external_diagnostic = _external_target_diagnostic(events)
                            failure_reason = _session_failure_reason(events)
                            if external_diagnostic in _EXTERNAL_UNAVAILABLE_DIAGNOSTICS:
                                unavailable_reason = failure_reason
                            else:
                                run_error = failure_reason
                            diagnostic_code = (
                                EvalTrialDiagnosticCode.SESSION_FAILED
                                if external_diagnostic is None
                                else external_diagnostic
                            )
                    # A run that stopped on a pending tool approval never reached its answer,
                    # so unless the case expects that stop it cannot fail the candidate.
                    if (
                        run_error is None
                        and session is not None
                        and _stopped_awaiting_approval(session, events)
                    ):
                        approval_stop_flags = tuple(
                            assertion.evaluates_awaiting_approval for assertion in case.assertions
                        )
                        if any(type(flag) is not bool for flag in approval_stop_flags):
                            raise TypeError(
                                "EvalAssertion.evaluates_awaiting_approval must return bool."
                            )
                        approval_stop_unscored = not any(approval_stop_flags)
                    final_output = final_output_text(transcript)
                    if retain_final_output:
                        validated_answer = _last_validated_output_event(events)
                    probe_requirements = _collect_probe_requirements(case.assertions)
                    probes = await _capture_probes(
                        app, session, probe_requirements, fixture_workspace=fixture_workspace
                    )
                    require_evidence_read_allowed()
                    children_incomplete = _IncompleteFlag()
                    if terminal_evidence is None:
                        raise RuntimeError("Exact root evidence was lost before child capture.")
                    if root_terminal_limits is None:
                        raise RuntimeError(
                            "Exact root evidence limits were lost before child capture."
                        )
                    if session_id is None:
                        raise RuntimeError(
                            "Exact root session identity was lost before child capture."
                        )
                    capture_state.retain(terminal_evidence, limits=root_terminal_limits)
                    if not app.session_store.supports_session_lineage:
                        children_incomplete.value = True
                    children = await _build_child_trajectories(
                        app,
                        session_id,
                        visited={session_id} if session_id is not None else set(),
                        incomplete=children_incomplete,
                        parent_terminal_sequence=(
                            terminal_evidence.boundary.terminal_event_sequence
                        ),
                        state=capture_state,
                        before_store_read=require_evidence_read_allowed,
                    )
                    require_evidence_read_allowed()
                    trajectory = _trajectory_from_terminal_evidence(
                        terminal_evidence,
                        probes=probes,
                        children=children,
                        children_incomplete=children_incomplete.value,
                        metadata=case.metadata,
                    )
                    try:
                        first_memory_projection = await _owned_fresh_memory_attribution_projection(
                            app,
                            trajectory,
                            bounds=selected_memory_bounds,
                            lifecycle=memory_attribution_read_lifecycle,
                        )
                        require_evidence_read_allowed()
                        if app.session_store.supports_session_lineage:
                            try:
                                await _owned_fresh_capture_revalidation(
                                    app,
                                    capture_state,
                                    root_session_id=session_id,
                                    root_interrupted_observed_events=_through_terminal_event(
                                        emitted_root_events
                                    ),
                                    lifecycle=memory_attribution_read_lifecycle,
                                )
                            except SessionTrajectoryError as exc:
                                limitation = _fresh_capture_revalidation_limitation(exc)
                                memory_attribution = (
                                    eval_memory_attribution_evidence_from_trajectory(
                                        trajectory,
                                        effective_bounds=selected_memory_bounds,
                                        effective_source_limit=selected_memory_source_limit,
                                        effective_max_bytes=selected_memory_max_bytes,
                                        source_alias_key_id=(
                                            None
                                            if memory_alias_key is None
                                            else memory_alias_key.key_id
                                        ),
                                        source_alias_key=(
                                            None
                                            if memory_alias_key is None
                                            else memory_alias_key.key
                                        ),
                                        unavailable_reason=limitation,
                                    )
                                )
                                raise RuntimeError(
                                    "Fresh eval evidence changed or became unavailable while "
                                    "its durable closure was being revalidated."
                                ) from None
                        require_evidence_read_allowed()
                        revalidated_memory_projection = (
                            await _owned_fresh_memory_attribution_projection(
                                app,
                                trajectory,
                                bounds=selected_memory_bounds,
                                lifecycle=memory_attribution_read_lifecycle,
                            )
                        )
                        require_evidence_read_allowed()
                    except _FreshMemoryAttributionReadFailed:
                        trajectory = _memory_attribution_read_failed_trajectory(trajectory)
                        memory_attribution = eval_memory_attribution_evidence_from_trajectory(
                            trajectory,
                            effective_bounds=selected_memory_bounds,
                            effective_source_limit=selected_memory_source_limit,
                            effective_max_bytes=selected_memory_max_bytes,
                            source_alias_key_id=(
                                None if memory_alias_key is None else memory_alias_key.key_id
                            ),
                            source_alias_key=(
                                None if memory_alias_key is None else memory_alias_key.key
                            ),
                        )
                    else:
                        if _memory_attribution_snapshot(
                            first_memory_projection
                        ) != _memory_attribution_snapshot(revalidated_memory_projection):
                            memory_attribution = eval_memory_attribution_evidence_from_trajectory(
                                trajectory,
                                effective_bounds=selected_memory_bounds,
                                effective_source_limit=selected_memory_source_limit,
                                effective_max_bytes=selected_memory_max_bytes,
                                source_alias_key_id=(
                                    None if memory_alias_key is None else memory_alias_key.key_id
                                ),
                                source_alias_key=(
                                    None if memory_alias_key is None else memory_alias_key.key
                                ),
                                unavailable_reason=EvalMemoryEvidenceLimitation.CLOSURE_CHANGED,
                            )
                            raise RuntimeError(
                                "Memory attribution changed while fresh eval evidence was closing."
                            )
                        trajectory = revalidated_memory_projection
                        memory_attribution = eval_memory_attribution_evidence_from_trajectory(
                            trajectory,
                            effective_bounds=selected_memory_bounds,
                            effective_source_limit=selected_memory_source_limit,
                            effective_max_bytes=selected_memory_max_bytes,
                            source_alias_key_id=(
                                None if memory_alias_key is None else memory_alias_key.key_id
                            ),
                            source_alias_key=(
                                None if memory_alias_key is None else memory_alias_key.key
                            ),
                        )
                    if children_incomplete.value:
                        evidence_complete = False
                        if run_error is None:
                            unavailable_reason = (
                                "Child-session evidence could not be captured completely."
                            )
                            diagnostic_code = EvalTrialDiagnosticCode.CHILD_EVIDENCE_UNAVAILABLE
                except Exception as exc:
                    # Probe declaration/capture and trajectory construction are part
                    # of assertion evidence preparation. Public assertion extensions
                    # must produce an explicit result instead of aborting the suite.
                    evidence_complete = False
                    trajectory = None
                    if run_error is None:
                        run_error = (
                            f"Failed to prepare eval assertion evidence: {_format_exception(exc)}"
                        )
                        diagnostic_code = EvalTrialDiagnosticCode.EVIDENCE_PREPARATION_FAILED

            prepared_portable_evidence = None
            portable_evidence_error: Exception | None = None
            prepared_context: EvalContext | None = None
            if trajectory is not None and (
                public_output_preview_bytes is not None
                or (run_error is None and unavailable_reason is None)
            ):
                prepared_context = EvalContext(
                    trajectory=trajectory,
                    suite_id=suite_id,
                    case_id=case.id,
                    metadata=case.metadata,
                    root_evidence_available=trajectory.session is not None,
                )
                prepared_portable_evidence, portable_evidence_error = _prepare_portable_evidence(
                    case.assertions,
                    prepared_context,
                    runtime_app=app,
                    memory_attribution_evidence=memory_attribution,
                )
                if (
                    public_output_preview_bytes is not None
                    and prepared_portable_evidence is not None
                ):
                    public_output = EvalTrialOutputPreviewV1.from_retained_evidence(
                        prepared_portable_evidence.final_output,
                        prepared_portable_evidence.final_output_state,
                        max_preview_bytes=public_output_preview_bytes,
                    )

            evaluated: list[EvalAssertionResult] | None = None
            if run_error is None and unavailable_reason is None and prepared_context is not None:
                # A model judge would spend a call judging the answer an approval stop kept
                # the run from reaching, only for the stop to leave that judgment unscored.
                if not (approval_stop_unscored and _judges_with_a_model(case.assertions)):
                    evaluated = list(
                        await _evaluate_assertions_with_prepared_evidence(
                            case.assertions,
                            prepared_context,
                            portable_evidence=prepared_portable_evidence,
                            portable_evidence_error=portable_evidence_error,
                            runtime_app=app,
                        )
                    )
                if approval_stop_unscored and (
                    evaluated is None or _fails_without_error(evaluated)
                ):
                    # What failed may be the answer the stop kept the run from reaching:
                    # report the stop, not a failed candidate. Checks that all hold stand.
                    unavailable_reason = _awaiting_approval_reason(trial_reviewer)
                    evaluated = None

            if run_error is not None:
                # A run that failed without a terminal snapshot leaves its assertions
                # unevaluated; the error itself stays on the trial. Any other error,
                # including evidence preparation failing after the snapshot loaded,
                # blocks them as errors.
                if not_evaluated_reason is not None and session is None:
                    blocked_outcome = EvalOutcome.UNAVAILABLE
                    blocked_message = _NOT_EVALUATED_MESSAGES[not_evaluated_reason]
                else:
                    blocked_outcome, blocked_message = EvalOutcome.ERROR, run_error
                assertion_results = list(
                    _blocked_assertion_results(
                        case.assertions,
                        blocked_outcome,
                        blocked_message,
                        memory_attribution_evidence=memory_attribution,
                    )
                )
            elif unavailable_reason is not None:
                assertion_results = list(
                    _blocked_assertion_results(
                        case.assertions,
                        EvalOutcome.UNAVAILABLE,
                        unavailable_reason,
                        memory_attribution_evidence=memory_attribution,
                    )
                )
                identity_error = _assertion_diagnostic(
                    assertion_results,
                    EvalOutcome.ERROR,
                    "Assertion identity failed",
                )
                if identity_error is not None:
                    run_error = identity_error
                    unavailable_reason = None
                    diagnostic_code = EvalTrialDiagnosticCode.ASSERTION_EVALUATION_FAILED
            elif evaluated is not None:
                assertion_results = evaluated
                assertion_error = _assertion_diagnostic(
                    assertion_results,
                    EvalOutcome.ERROR,
                    "Assertion evaluation failed",
                )
                assertion_unavailable = _assertion_diagnostic(
                    assertion_results,
                    EvalOutcome.UNAVAILABLE,
                    "Assertion evidence was unavailable",
                )
                if assertion_error is not None:
                    run_error = assertion_error
                    diagnostic_code = (
                        EvalTrialDiagnosticCode.EVIDENCE_PREPARATION_FAILED
                        if portable_evidence_error is not None
                        else EvalTrialDiagnosticCode.ASSERTION_EVALUATION_FAILED
                    )
                elif assertion_unavailable is not None:
                    unavailable_reason = assertion_unavailable
                    diagnostic_code = EvalTrialDiagnosticCode.ASSERTION_EVIDENCE_UNAVAILABLE

    except (TimeoutError, _FreshEvalDeadlineExpired) as exc:
        if isinstance(exc, _FreshEvalDeadlineExpired) or (
            deadline is not None and deadline.expired()
        ):
            run_error = f"Eval case timed out after {timeout_seconds} seconds."
            diagnostic_code = EvalTrialDiagnosticCode.CASE_TIMEOUT
        else:
            run_error = _format_exception(exc)
            diagnostic_code = EvalTrialDiagnosticCode.EXECUTION_FAILED
        unavailable_reason = None
        not_evaluated_reason = None
        # A timeout may happen after the exact terminal snapshot, probes, and
        # child tree were fully captured while an assertion was evaluating.
        # Preserve that completed evidence; the ERROR outcome already records
        # that evaluation itself did not finish. Earlier lifecycle timeouts have
        # no completed trajectory and remain evidence-incomplete.
        evidence_complete = trajectory is not None and not trajectory.children_incomplete
        if (
            memory_attribution.completeness.value == "unavailable"
            and not memory_attribution.sources
        ):
            memory_attribution = (
                EvalMemoryAttributionEvidenceV1.unavailable(
                    EvalMemoryEvidenceLimitation.DEADLINE_EXPIRED,
                    effective_bounds=selected_memory_bounds,
                    effective_source_limit=selected_memory_source_limit,
                    effective_max_bytes=selected_memory_max_bytes,
                )
                if trajectory is None
                else eval_memory_attribution_evidence_from_trajectory(
                    trajectory,
                    effective_bounds=selected_memory_bounds,
                    effective_source_limit=selected_memory_source_limit,
                    effective_max_bytes=selected_memory_max_bytes,
                    source_alias_key_id=(
                        None if memory_alias_key is None else memory_alias_key.key_id
                    ),
                    source_alias_key=(None if memory_alias_key is None else memory_alias_key.key),
                    unavailable_reason=EvalMemoryEvidenceLimitation.DEADLINE_EXPIRED,
                )
            )
        # Never expose a partially evaluated assertion prefix after cancellation. Bind
        # blocked portable assertions to the final retained deadline evidence, not the
        # pre-timeout snapshot that may have been replaced above.
        assertion_results = list(
            _blocked_assertion_results(
                case.assertions,
                EvalOutcome.ERROR,
                run_error,
                memory_attribution_evidence=memory_attribution,
            )
        )

    failure_category: EvalExecutionFailureCategory | None = None
    execution_limit: EvalExecutionLimit | None = None
    if session is not None and session.status == SessionStatus.FAILED:
        failure_category = _execution_failure_category(
            (event.type for event in events),
            started=True,
        )
    elif not_evaluated_reason is not None and session is None:
        failure_category = _execution_failure_category(
            (identity.event_type for identity in emitted_root_events),
            started=not_evaluated_reason == _CANDIDATE_RUN_FAILED,
        )
    elif session is not None and session.status == SessionStatus.INTERRUPTED:
        execution_limit = _execution_limit(events)
        if execution_limit is not None:
            failure_category = "limit_reached"
        elif _stopped_awaiting_approval(session, events):
            failure_category = _AWAITING_APPROVAL
    failure_evidence: FailureEvidence | None = None
    if failure_category in _FAILURE_CATEGORIES_WITH_PUBLISHED_REASON or (
        include_provider_error_text and failure_category == "provider_failure"
    ):
        failure_evidence = _candidate_failure_evidence(
            (
                root_failure_event
                if session is None
                else next(
                    (event for event in events if event.type == EventType.SESSION_FAILED), None
                )
            ),
            run_exception,
            redactor=app._secret_redactor,
        )
    provider_error = (
        _provider_error(events, redactor=app._secret_redactor)
        if failure_category == "provider_failure"
        else None
    )
    # Without a terminal snapshot, the drained runtime stream is the run's only record.
    execution_failed = not_evaluated_reason is not None and session is None
    from cayu.budgets.usage import count_model_steps_with_usage

    observed_model_calls = sum(event.type == EventType.MODEL_STARTED for event in events)
    observed_usage_calls = count_model_steps_with_usage(events)
    usage_state = (
        "unavailable"
        if usage_summary is None or (observed_model_calls > 0 and observed_usage_calls == 0)
        else "complete"
        if evidence_complete and observed_usage_calls >= observed_model_calls
        else "partial"
    )
    # A yielded runtime event proves the session was created before a deadline interrupted
    # evidence capture. Do not perform any store I/O after the deadline; without an event, the
    # request UUID remains only a plan and must not be published as a concrete trial ID.
    if session_id is None and observed_session_id is not None:
        session_id = observed_session_id
    completed_at = datetime.now(UTC)
    status = _trial_status(run_error, unavailable_reason, assertion_results)
    if diagnostic_code is None:
        diagnostic_code = {
            EvalStatus.PASSED: EvalTrialDiagnosticCode.PASSED,
            EvalStatus.FAILED: EvalTrialDiagnosticCode.ASSERTION_FAILED,
            EvalStatus.UNAVAILABLE: EvalTrialDiagnosticCode.ASSERTION_EVIDENCE_UNAVAILABLE,
            EvalStatus.ERROR: EvalTrialDiagnosticCode.EXECUTION_FAILED,
            EvalStatus.SKIPPED: None,
        }[status]
    public_data = (
        None
        if public_output_preview_bytes is None or diagnostic_code is None
        else _EvalTrialPublicData(
            diagnostic_code=diagnostic_code,
            output=public_output,
        )
    )
    return (
        EvalTrialResult(
            execution_status="failed" if execution_failed else None,
            execution_failure_category=failure_category,
            execution_limit=execution_limit,
            failure_evidence=failure_evidence,
            provider_error=provider_error,
            usage_evidence_state=usage_state,
            trial_number=trial_number,
            status=status,
            session_id=session_id,
            score=_trial_score(status, assertion_results),
            final_output=final_output if retain_final_output else "",
            structured_output=(
                None if validated_answer is None else validated_answer.payload.get("output")
            ),
            structured_output_is_null=(
                validated_answer is not None
                and "output" in validated_answer.payload
                and validated_answer.payload["output"] is None
            ),
            assertions=tuple(assertion_results),
            error=run_error,
            unavailable_reason=unavailable_reason,
            evidence_complete=evidence_complete,
            events_count=len(emitted_root_events) if execution_failed else len(events),
            usage_summary=session_usage_summary_payload(usage_summary)
            if usage_summary is not None
            else None,
            cost=eval_trial_cost(
                pricing,
                session_id=None if session is None else session.id,
                events=None if session is None else events,
                evidence_complete=evidence_complete,
            ),
            operation_outcomes=trajectory_operation_outcomes(trajectory),
            memory_attribution=memory_attribution,
            workspace=None if case.workspace is None else case.workspace.identity(),
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=_duration_ms(started_at, completed_at),
            # The probe-complete trajectory captured during this trial, for export/replay. Opt-in
            # so the default run does not retain every trial's file bytes in memory.
            trajectory=trajectory if retain_trajectory else None,
        ),
        public_data,
    )


async def _load_fresh_interrupted_evidence(
    app: CayuApp,
    session_id: str,
    emitted_events: tuple[RunnerObservedEventIdentity, ...],
    *,
    emitted_events_truncated: bool,
    limits: TerminalSessionEvidenceLimits,
    before_store_read: Callable[[], None] | None = None,
) -> TerminalSessionEvidence:
    """Reconcile one runner-owned, fully drained interruption with durable state.

    Ordinary historical evidence remains completed/failed-only. This narrower path exists for
    direct Python evals: the runner created a unique session, drained its public event stream,
    and asks the store to prove the exact bounded snapshot before hydrating it.
    """

    if emitted_events_truncated:
        raise _FreshInterruptedEvidenceUnavailable(
            "the root event stream exceeds the fresh-evidence event limit."
        )
    if not emitted_events or any(event.session_id != session_id for event in emitted_events):
        raise _FreshInterruptedEvidenceUnavailable(
            "the drained runtime stream contained no root-session events."
        )
    if not app.session_store.supports_runner_owned_interrupted_evidence:
        raise _FreshInterruptedEvidenceUnavailable(
            "the configured session store does not support exact runner-owned interruptions."
        )
    try:
        if before_store_read is not None:
            before_store_read()
        evidence = await app.session_store.load_runner_owned_interrupted_evidence(
            session_id,
            observed_events=emitted_events,
            limits=limits,
        )
        evidence = _validated_terminal_session_evidence(evidence)
    except (NotImplementedError, TerminalSessionEvidenceError) as exc:
        if not isinstance(exc, TerminalSessionEvidenceError):
            detail = str(exc).strip() or type(exc).__name__
        elif exc.detail is None:
            detail = exc.code.value
        else:
            detail = f"{exc.code.value}: {exc.detail}"
        raise _FreshInterruptedEvidenceUnavailable(detail) from exc
    return evidence


def _isolated_trial_request(request: RunRequest) -> RunRequest:
    copied = copy_run_request(request)
    trial_session_id = str(uuid4())
    # Session identity owns transcript/checkpoint/terminal state and is always isolated.
    # Causal identity intentionally groups related sessions for accounting, so preserve the
    # authored effective identity and only default it to the concrete trial when none exists.
    causal_budget_id = copied.causal_budget_id or copied.session_id or trial_session_id
    return copied.model_copy(
        update={
            "session_id": trial_session_id,
            "causal_budget_id": causal_budget_id,
        }
    )


async def evaluate_assertions(
    trajectory: Trajectory,
    assertions: Iterable[EvalAssertion],
    *,
    suite_id: str = "replay",
    case_id: str = "replay",
) -> tuple[EvalAssertionResult, ...]:
    """Run assertions against a Trajectory — the replay entry point.

    Wraps the trajectory in an `EvalContext` and evaluates the assertions, returning their
    results. Pair with `load_trajectory` to re-check a saved run without a live runtime:
    ``evaluate_assertions(load_trajectory(path), assertions)``.
    """
    if type(trajectory) is not Trajectory:
        raise TypeError("evaluate_assertions requires a Trajectory.")
    # model_copy/model_construct can bypass field and nested-model validation.
    # Reconstruct the complete public input before applying derived record checks,
    # then evaluate only against that detached validated copy.
    trajectory = Trajectory.model_validate(_model_instance_python_input(trajectory))
    _validate_trajectory_record_contract(trajectory)
    context = EvalContext(
        trajectory=trajectory,
        suite_id=suite_id,
        case_id=case_id,
        metadata=dict(trajectory.metadata),
        root_evidence_available=trajectory.session is not None,
    )
    return await _evaluate_assertions(tuple(assertions), context)


async def _evaluate_assertions(
    assertions: Sequence[EvalAssertion],
    context: EvalContext,
    *,
    runtime_app: CayuApp | None = None,
) -> tuple[EvalAssertionResult, ...]:
    portable_evidence, portable_evidence_error = _prepare_portable_evidence(
        assertions,
        context,
        runtime_app=runtime_app,
    )
    return await _evaluate_assertions_with_prepared_evidence(
        assertions,
        context,
        portable_evidence=portable_evidence,
        portable_evidence_error=portable_evidence_error,
        runtime_app=runtime_app,
    )


def _prepare_portable_evidence(
    assertions: Sequence[EvalAssertion],
    context: EvalContext,
    *,
    runtime_app: CayuApp | None,
    memory_attribution_evidence: EvalMemoryAttributionEvidenceV1 | None = None,
) -> tuple[AssertionEvidenceView | None, Exception | None]:
    # Import lazily to keep the public assertion base independent of the
    # optional portable-corpus adapter.
    from cayu.evals.portable_assertions import _prepare_portable_assertion_evidence

    try:
        return (
            _prepare_portable_assertion_evidence(
                assertions,
                context,
                runtime_app=runtime_app,
                memory_attribution_evidence=memory_attribution_evidence,
            ),
            None,
        )
    except Exception as exc:
        return None, exc


async def _evaluate_assertions_with_prepared_evidence(
    assertions: Sequence[EvalAssertion],
    context: EvalContext,
    *,
    portable_evidence: AssertionEvidenceView | None,
    portable_evidence_error: Exception | None,
    runtime_app: CayuApp | None,
) -> tuple[EvalAssertionResult, ...]:
    from cayu.evals.application_evaluators import _CompiledApplicationEvaluatorAssertion
    from cayu.evals.portable_assertions import (
        _CompiledModelJudgeAssertion,
        _CompiledPortableAssertion,
    )

    results: list[EvalAssertionResult] = []
    for assertion in assertions:
        assertion_revision: str | None = None
        try:
            assertion_revision = assertion.assertion_revision
            if type(assertion) is _CompiledPortableAssertion:
                if portable_evidence_error is not None:
                    raise portable_evidence_error
                if portable_evidence is None:
                    raise RuntimeError("Compiled assertion evidence was not prepared.")
                result = assertion.evaluate_evidence(portable_evidence)
            elif type(assertion) is _CompiledModelJudgeAssertion:
                if portable_evidence_error is not None:
                    raise portable_evidence_error
                if portable_evidence is None:
                    raise RuntimeError("Compiled assertion evidence was not prepared.")
                result = await assertion.evaluate_evidence(portable_evidence, context)
            elif type(assertion) is _CompiledApplicationEvaluatorAssertion:
                result = await assertion.evaluate_in(context, runtime_app=runtime_app)
            else:
                result = assertion.evaluate(context)
                if inspect.isawaitable(result):
                    result = await result
            if type(result) is not EvalAssertionResult:
                raise TypeError("EvalAssertion.evaluate must return EvalAssertionResult.")
            # Assertion extensions can return a validator-bypassed model. Rebuild it
            # inside the protected boundary so replay never exposes an impossible
            # result and fresh runs do not fail later during trial construction.
            result = EvalAssertionResult.model_validate(_model_instance_python_input(result))
            if assertion_revision is not None and result.assertion_revision != assertion_revision:
                raise ValueError("Assertion result revision does not match its definition.")
            if result.cost_summary is not None and (
                context.session is None or result.cost_summary.session_id != context.session.id
            ):
                raise ValueError("Assertion cost summaries must belong to the trajectory session.")
            results.append(result)
        except Exception as exc:
            results.append(
                _assertion_error_result(
                    assertion,
                    assertion_revision=assertion_revision,
                    message=f"Assertion raised {_format_exception_summary(exc)}",
                    error_type=type(exc).__name__,
                )
            )
    return tuple(results)


def _assertion_error_result(
    assertion: EvalAssertion,
    *,
    assertion_revision: str | None,
    message: str,
    error_type: str,
) -> EvalAssertionResult:
    try:
        return EvalAssertionResult(
            name=assertion.name,
            assertion_revision=assertion_revision,
            outcome=EvalOutcome.ERROR,
            message=message,
            metadata={"error_type": error_type},
        )
    except Exception as identity_exc:
        return EvalAssertionResult(
            name="EvalAssertion",
            outcome=EvalOutcome.ERROR,
            message=(
                f"{message}; failed to resolve assertion identity: "
                f"{_format_exception_summary(identity_exc)}"
            ),
            metadata={
                "error_type": error_type,
                "identity_error": True,
                "identity_error_type": type(identity_exc).__name__,
            },
        )


_PARTIAL_EVIDENCE_TERMINAL_CODES = frozenset(
    {
        TerminalSessionEvidenceErrorCode.EVENT_LIMIT_EXCEEDED,
        TerminalSessionEvidenceErrorCode.TRANSCRIPT_LIMIT_EXCEEDED,
        TerminalSessionEvidenceErrorCode.RECORD_BYTES_EXCEEDED,
        TerminalSessionEvidenceErrorCode.TOTAL_BYTES_EXCEEDED,
        TerminalSessionEvidenceErrorCode.TRANSPORT_BYTES_EXCEEDED,
    }
)
_PARTIAL_EVIDENCE_TRAJECTORY_CODES = frozenset(
    {
        SessionTrajectoryErrorCode.ORIGIN_EVIDENCE_REJECTED,
        SessionTrajectoryErrorCode.SESSION_LIMIT_EXCEEDED,
        SessionTrajectoryErrorCode.DEPTH_LIMIT_EXCEEDED,
    }
)


def _child_rejection_admits_partial_evidence(error: SessionTrajectoryError) -> bool:
    """Whether a child-tree rejection leaves the completed workflow output scorable.

    Capture limits and ineligible child origins describe the retained evidence,
    not the root result. Read failures, concurrent changes, and non-terminal
    children stay unavailable because they may mean the workflow had not settled.
    """

    if error.code is SessionTrajectoryErrorCode.TERMINAL_EVIDENCE_REJECTED:
        return error.terminal_code in _PARTIAL_EVIDENCE_TERMINAL_CODES
    return error.code in _PARTIAL_EVIDENCE_TRAJECTORY_CODES


def _workflow_capture_diagnostic(
    stage: WorkflowCaptureStage,
    error: SessionTrajectoryError,
    capture_state: _CaptureState | None,
    bounds: SessionTrajectoryBounds,
) -> WorkflowCaptureDiagnostic:
    return WorkflowCaptureDiagnostic(
        stage=stage,
        code=error.code,
        session_id=error.session_id,
        terminal_code=error.terminal_code,
        limit=error.limit,
        observed_lower_bound=error.observed,
        bounds=bounds,
        consumed_events=0 if capture_state is None else capture_state.event_count,
        consumed_transcript_records=0 if capture_state is None else capture_state.transcript_count,
        consumed_bytes=0 if capture_state is None else capture_state.total_bytes,
    )


def _assertion_reads_only_workflow_output(assertion: EvalAssertion) -> bool:
    """Whether an assertion declared that it observes only the projected output.

    Only these can score from a partial child capture. Undeclared assertions may
    read descendant events, usage, routes, or probes and are not guaranteed to
    report a missing subtree as unavailable, so they stay unavailable.
    """

    try:
        return assertion.reads_final_output_only is True
    except Exception:
        return False


def _merge_partial_evidence_results(
    assertions: Sequence[EvalAssertion],
    scored_results: Sequence[EvalAssertionResult],
    *,
    capture_diagnostic: WorkflowCaptureDiagnostic,
    memory_attribution_evidence: EvalMemoryAttributionEvidenceV1,
) -> list[EvalAssertionResult]:
    """Keep case order: output-only results as scored, the rest unavailable."""

    scored = iter(scored_results)
    blocked = iter(
        _blocked_assertion_results(
            tuple(
                assertion
                for assertion in assertions
                if not _assertion_reads_only_workflow_output(assertion)
            ),
            EvalOutcome.UNAVAILABLE,
            "Workflow child evidence was only partially captured: "
            + capture_diagnostic.model_dump_json(),
            memory_attribution_evidence=memory_attribution_evidence,
        )
    )
    return [
        next(scored) if _assertion_reads_only_workflow_output(assertion) else next(blocked)
        for assertion in assertions
    ]


def _blocked_assertion_results(
    assertions: Sequence[EvalAssertion],
    outcome: EvalOutcome,
    message: str,
    *,
    memory_attribution_evidence: EvalMemoryAttributionEvidenceV1,
) -> tuple[EvalAssertionResult, ...]:
    if outcome not in (EvalOutcome.ERROR, EvalOutcome.UNAVAILABLE):
        raise ValueError("Blocked assertions require an error or unavailable outcome.")
    results: list[EvalAssertionResult] = []
    from cayu.evals.portable_assertions import _blocked_portable_assertion_result

    for assertion in assertions:
        try:
            result = _blocked_portable_assertion_result(
                assertion,
                outcome,
                message,
                memory_attribution_evidence=memory_attribution_evidence,
            )
            if result is None:
                result = EvalAssertionResult(
                    name=assertion.name,
                    assertion_revision=assertion.assertion_revision,
                    outcome=outcome,
                    message=message,
                )
        except Exception as exc:
            result = _assertion_error_result(
                assertion,
                assertion_revision=None,
                message=(
                    "Failed to resolve blocked assertion identity: "
                    f"{_format_exception_summary(exc)}"
                ),
                error_type=type(exc).__name__,
            )
        results.append(result)
    return tuple(results)


def _assertion_diagnostic(
    assertions: Sequence[EvalAssertionResult],
    outcome: EvalOutcome,
    prefix: str,
) -> str | None:
    matching = tuple(assertion for assertion in assertions if assertion.outcome == outcome)
    if not matching:
        return None
    return f"{prefix} in {len(matching)} assertion(s); first: {matching[0].message}"


def _collect_probe_requirements(assertions: Sequence[EvalAssertion]) -> ProbeRequirements:
    requirements = ProbeRequirements()
    for assertion in assertions:
        requirements = requirements.merged_with(assertion.required_probes())
    return requirements


def _artifact_matches_probe_requirement(
    artifact: ArtifactMetadata,
    requirement: ArtifactProbeRequirement,
    session: Session,
) -> bool:
    if artifact.scope != requirement.scope:
        return False
    if artifact.scope == ArtifactScope.SESSION and artifact.session_id != session.id:
        return False
    if (
        artifact.scope == ArtifactScope.ENVIRONMENT
        and artifact.environment_name != session.environment_name
    ):
        return False
    if requirement.filename is not None and artifact.filename != requirement.filename:
        return False
    if requirement.content_type is not None and artifact.content_type != requirement.content_type:
        return False
    if requirement.minimum_bytes is not None and artifact.size_bytes < requirement.minimum_bytes:
        return False
    return not (
        requirement.maximum_bytes is not None and artifact.size_bytes > requirement.maximum_bytes
    )


async def _capture_probes(
    app: CayuApp,
    session: Session | None,
    requirements: ProbeRequirements,
    *,
    fixture_workspace: Workspace | None = None,
) -> TrajectoryProbes:
    # Snapshot exactly what the case's assertions declared, while the environment is still
    # live, so assertions evaluate against the serializable trajectory instead of the app.
    # A trial prepared from a workspace fixture reads its own workspace, which holds what
    # the session copied back.
    if session is None or not (
        requirements.workspace_paths
        or requirements.workspace_structure_paths
        or requirements.artifact_scopes
        or requirements.artifact_requirements
    ):
        return TrajectoryProbes()
    if session.environment_name is None:
        # The session ran without an environment; never fall back to the app default.
        return TrajectoryProbes()
    try:
        environment = app.get_environment(session.environment_name)
    except Exception:
        environment = None
    if environment is None and fixture_workspace is None:
        return TrajectoryProbes()
    env = None if environment is None else environment.environment

    workspace_available = False
    workspace_files: dict[str, bytes | None] = {}
    workspace_file_stats: dict[str, WorkspaceFileProbe] = {}
    workspace_unavailable_paths: list[str] = []
    workspace_structures: dict[str, WorkspaceStructuralProbe] = {}
    workspace = (
        fixture_workspace if fixture_workspace is not None else getattr(env, "workspace", None)
    )
    workspace_paths = requirements.workspace_paths | requirements.workspace_structure_paths
    if workspace_paths and workspace is not None:
        workspace_available = True
        for path in sorted(workspace_paths):
            try:
                # Cap the read so an oversized workspace file can't balloon the trajectory JSON
                # (bytes are base64-encoded there). The full size + a content hash are recorded
                # alongside so a truncated capture is still identifiable and stat-able.
                read_result = await workspace.read_bytes(
                    path,
                    max_bytes=WORKSPACE_PROBE_MAX_BYTES,
                )
                if type(read_result) is not WorkspaceReadResult:
                    raise TypeError("Workspace reads must return WorkspaceReadResult.")
                result = WorkspaceReadResult(
                    content=read_result.content,
                    total_bytes=read_result.total_bytes,
                    truncated=read_result.truncated,
                    offset=read_result.offset,
                    revision=read_result.revision,
                    sha256=read_result.sha256,
                    source_bytes_read=read_result.source_bytes_read,
                    redaction_truncated=read_result.redaction_truncated,
                )
                if (
                    result.offset != 0
                    or len(result.content) > WORKSPACE_PROBE_MAX_BYTES
                    or result.source_bytes_read != len(result.content)
                    or result.redaction_truncated
                ):
                    raise ValueError("Workspace returned data outside the requested read window.")
                content = result.content
                total_bytes = result.total_bytes
                truncated = result.truncated
                captured_sha256 = hashlib.sha256(content).hexdigest()
                if path in requirements.workspace_paths:
                    workspace_files[path] = content
                    workspace_file_stats[path] = WorkspaceFileProbe(
                        total_bytes=total_bytes,
                        truncated=truncated,
                        sha256=captured_sha256,
                    )
                if path in requirements.workspace_structure_paths:
                    if total_bytes > MAX_PORTABLE_JSON_INTEGER:
                        workspace_structures[path] = WorkspaceStructuralProbe(
                            state="unavailable",
                            digest_state="unavailable",
                        )
                    else:
                        workspace_structures[path] = WorkspaceStructuralProbe(
                            state="present",
                            total_bytes=total_bytes,
                            digest_state="limit_exceeded" if truncated else "complete",
                            sha256=None if truncated else captured_sha256,
                        )
            except FileNotFoundError:
                # Confirmed absence is negative evidence. Other failures are retained
                # separately because they did not observe whether the file exists.
                if path in requirements.workspace_paths:
                    workspace_files[path] = None
                if path in requirements.workspace_structure_paths:
                    workspace_structures[path] = WorkspaceStructuralProbe(
                        state="missing",
                        digest_state="unavailable",
                    )
            except Exception:
                if path in requirements.workspace_paths:
                    workspace_unavailable_paths.append(path)
                if path in requirements.workspace_structure_paths:
                    workspace_structures[path] = WorkspaceStructuralProbe(
                        state="unavailable",
                        digest_state="unavailable",
                    )

    artifacts_available = False
    artifacts: list[ArtifactMetadata] = []
    artifact_scopes_captured: list[ArtifactScope] = []
    artifact_scopes_truncated: list[ArtifactScope] = []
    artifact_scopes_unavailable: list[ArtifactScope] = []
    artifact_content_probes: list[ArtifactContentProbe] = []
    artifact_store = getattr(env, "artifact_store", None)
    requested_artifact_scopes = requirements.artifact_scopes | frozenset(
        requirement.scope for requirement in requirements.artifact_requirements
    )
    if requested_artifact_scopes and artifact_store is not None:
        artifacts_available = True
        seen_ids: set[str] = set()
        for scope in sorted(requested_artifact_scopes, key=str):
            try:
                listed_result = await artifact_store.list(
                    scope=scope,
                    session_id=(session.id if scope == ArtifactScope.SESSION else None),
                    environment_name=(
                        session.environment_name if scope == ArtifactScope.ENVIRONMENT else None
                    ),
                    limit=EVAL_ARTIFACT_EVIDENCE_MAX_ARTIFACTS,
                )
                if type(listed_result) is not ArtifactListResult:
                    raise TypeError("Artifact store lists must return ArtifactListResult.")
                listed = ArtifactListResult(
                    artifacts=listed_result.artifacts,
                    total_count=listed_result.total_count,
                    truncated=listed_result.truncated,
                )
                listed_ids = tuple(artifact.id for artifact in listed.artifacts)
                valid_owner_scope = all(
                    artifact.scope == scope
                    and (scope != ArtifactScope.SESSION or artifact.session_id == session.id)
                    and (
                        scope != ArtifactScope.ENVIRONMENT
                        or artifact.environment_name == session.environment_name
                    )
                    for artifact in listed.artifacts
                )
                if (
                    not valid_owner_scope
                    or len(listed.artifacts) > EVAL_ARTIFACT_EVIDENCE_MAX_ARTIFACTS
                    or len(listed_ids) != len(set(listed_ids))
                    or any(artifact_id in seen_ids for artifact_id in listed_ids)
                ):
                    artifact_scopes_unavailable.append(scope)
                    continue
            except Exception:
                artifact_scopes_unavailable.append(scope)
                continue
            if listed.truncated:
                artifact_scopes_truncated.append(scope)
            else:
                artifact_scopes_captured.append(scope)
            for artifact in listed.artifacts:
                matches_requirement = any(
                    _artifact_matches_probe_requirement(artifact, requirement, session)
                    for requirement in requirements.artifact_requirements
                )
                owned_scope_probe = scope in requirements.artifact_scopes and (
                    (scope == ArtifactScope.SESSION and artifact.session_id == session.id)
                    or (
                        scope == ArtifactScope.ENVIRONMENT
                        and artifact.environment_name == session.environment_name
                    )
                )
                if (matches_requirement or owned_scope_probe) and artifact.id not in seen_ids:
                    seen_ids.add(artifact.id)
                    artifacts.append(artifact)

        requested_reads: dict[str, tuple[bool, bool]] = {}
        for artifact in artifacts:
            for requirement in requirements.artifact_requirements:
                if not _artifact_matches_probe_requirement(artifact, requirement, session):
                    continue
                previous = requested_reads.get(artifact.id, (False, False))
                requested_reads[artifact.id] = (
                    previous[0] or requirement.capture_digest,
                    previous[1] or requirement.capture_text,
                )

        artifacts_by_id = {artifact.id: artifact for artifact in artifacts}
        for artifact_id in sorted(requested_reads):
            capture_digest, capture_text = requested_reads[artifact_id]
            if not capture_digest and not capture_text:
                continue
            artifact = artifacts_by_id[artifact_id]
            try:
                read = copy_artifact_read_result(
                    await artifact_store.read_bytes(
                        artifact_id,
                        max_bytes=ARTIFACT_PROBE_MAX_BYTES,
                    ),
                    expected_artifact_id=artifact_id,
                    max_content_bytes=ARTIFACT_PROBE_MAX_BYTES,
                )
                if read.metadata != artifact:
                    raise ValueError(
                        "Artifact store read metadata does not match its scoped listing."
                    )
                if read.source_bytes_read != len(read.content) or read.redaction_truncated:
                    raise ValueError("Artifact store returned an incomplete content projection.")
            except Exception:
                artifact_content_probes.append(
                    ArtifactContentProbe(
                        artifact_id=artifact_id,
                        digest_state="unavailable",
                        text_state="unavailable",
                    )
                )
                continue

            digest_state = "limit_exceeded" if read.truncated else "complete"
            sha256 = None if read.truncated else hashlib.sha256(read.content).hexdigest()
            text_state = "unavailable"
            text = None
            text_supported = _artifact_text_media_type_supported(artifact.content_type)
            if capture_text:
                if not text_supported:
                    text_state = "unsupported"
                elif read.truncated:
                    text_state = "truncated"
                else:
                    try:
                        original = read.content.decode("utf-8")
                    except UnicodeError:
                        text_state = "malformed"
                    else:
                        try:
                            redaction = app.redact_utf8_head(
                                read.content,
                                max_bytes=ARTIFACT_PUBLIC_TEXT_MAX_BYTES,
                                source_complete=True,
                            )
                            if type(redaction) is not tuple or len(redaction) != 2:
                                raise TypeError("Artifact redaction must return a two-item tuple.")
                            redacted, redaction_truncated = redaction
                            if type(redacted) is not str or type(redaction_truncated) is not bool:
                                raise TypeError(
                                    "Artifact redaction must return text and a boolean."
                                )
                            if len(redacted.encode("utf-8")) > ARTIFACT_PUBLIC_TEXT_MAX_BYTES:
                                raise ValueError("Artifact redaction exceeded its byte boundary.")
                        except Exception:
                            text_state = "unavailable"
                        else:
                            if redaction_truncated:
                                text_state = "truncated"
                            elif redacted != original:
                                text_state = "redacted"
                            else:
                                try:
                                    text = require_durable_text(redacted, "artifact text")
                                except ValueError:
                                    text_state = "malformed"
                                    text = None
                                else:
                                    text_state = "available"
            artifact_content_probes.append(
                ArtifactContentProbe(
                    artifact_id=artifact_id,
                    digest_state=digest_state,
                    sha256=sha256,
                    text_state=text_state,
                    text=text,
                )
            )

    return TrajectoryProbes(
        workspace_available=workspace_available,
        workspace_files=workspace_files,
        workspace_file_stats=workspace_file_stats,
        workspace_unavailable_paths=tuple(workspace_unavailable_paths),
        workspace_structures=workspace_structures,
        artifacts_available=artifacts_available,
        artifact_scopes_captured=tuple(artifact_scopes_captured),
        artifact_scopes_truncated=tuple(artifact_scopes_truncated),
        artifact_scopes_unavailable=tuple(artifact_scopes_unavailable),
        artifacts=tuple(artifacts),
        artifact_content_probes=tuple(artifact_content_probes),
    )


def _validate_public_output_preview_bytes(value: int | None, field_name: str) -> None:
    if value is None:
        return
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an int or None.")
    if not 1 <= value <= EVAL_TRIAL_OUTPUT_MAX_PREVIEW_BYTES:
        raise ValueError(
            f"{field_name} must be between 1 and {EVAL_TRIAL_OUTPUT_MAX_PREVIEW_BYTES}."
        )


def _validate_trials(value: int, field_name: str) -> None:
    # bool is an int subclass; reject it so trials=True can't silently mean 1 trial.
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an int.")
    if value < 1:
        raise ValueError(f"{field_name} must be >= 1.")


def _aggregate_trials(
    case: EvalCase,
    results: list[EvalTrialResult],
    *,
    started_at: datetime,
    completed_at: datetime,
    trial_policy: EvalSuiteTrialPolicyV1 | None = None,
) -> EvalCaseResult:
    retained = tuple(results)
    validated_policy = (
        EvalSuiteTrialPolicyV1.create(trial_count=len(retained))
        if trial_policy is None
        else trial_policy
    )
    return EvalCaseResult.from_trials(
        case_id=case.id,
        authored_session_id=case.request.session_id,
        trials=retained,
        trial_policy=validated_policy,
        started_at=started_at,
        completed_at=completed_at,
        metadata=case.metadata,
    )


def _validate_timeout_seconds(value: float | None, field_name: str) -> None:
    if value is None:
        return
    if type(value) not in (int, float):
        raise TypeError(f"{field_name} must be a number or None.")
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite positive number.")
    if value <= 0:
        raise ValueError(f"{field_name} must be a positive number.")


def _through_terminal_event(
    identities: Sequence[RunnerObservedEventIdentity],
) -> tuple[RunnerObservedEventIdentity, ...]:
    """Cut drained root events after the run's terminal event, as its evidence is cut.

    Terminal hooks emit records after the terminal event; they are outside the run.
    """

    for index in range(len(identities) - 1, -1, -1):
        if identities[index].event_type in TERMINAL_EVENT_TYPES:
            return tuple(identities[: index + 1])
    return tuple(identities)


def _execution_failure_category(
    event_types: Iterable[EventType | str],
    *,
    started: bool,
) -> EvalExecutionFailureCategory:
    observed = set(event_types)
    if observed & _ENVIRONMENT_FAILURE_EVENT_TYPES:
        return "environment_failure"
    if EventType.MODEL_ERROR in observed:
        return "provider_failure"
    return "execution_failure" if started else "setup_failure"


def _stopped_awaiting_approval(session: Session, events: Sequence[Event]) -> bool:
    """Whether the session stopped on a tool call awaiting approval, from its terminal event.

    A continuation that failed after an approval, or a recovery, can also leave the
    session waiting for one; its terminal event records why, and that is not a plain stop.
    """

    if session.status != SessionStatus.INTERRUPTED or not events:
        return False
    terminal = events[-1]
    return (
        terminal.type == EventType.SESSION_INTERRUPTED
        and terminal.payload.get("interruption_type") == _INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED
        and _APPROVAL_STOP_FAILURE_FIELDS.isdisjoint(terminal.payload)
    )


def _judges_with_a_model(assertions: Sequence[EvalAssertion]) -> bool:
    """Whether a case judges its run with a Cayu model judge, directly or through an
    application evaluator; a judge records the usage and cost of its model call."""

    from cayu.evals.application_evaluators import _CompiledApplicationEvaluatorAssertion
    from cayu.evals.judges import LLMJudge, StructuredLLMJudge
    from cayu.evals.portable_assertions import (
        _CompiledModelJudgeAssertion,
        _CompiledStructuredModelJudgeAssertion,
    )

    for assertion in assertions:
        judged = (
            assertion._inner
            if type(assertion) is _CompiledApplicationEvaluatorAssertion
            else assertion
        )
        if isinstance(judged, LLMJudge | StructuredLLMJudge) or type(judged) in {
            _CompiledModelJudgeAssertion,
            _CompiledStructuredModelJudgeAssertion,
        }:
            return True
    return False


def _fails_without_error(results: Sequence[EvalAssertionResult]) -> bool:
    """Whether an assertion failed and none errored."""

    outcomes = {result.outcome for result in results}
    return EvalOutcome.FAILED in outcomes and EvalOutcome.ERROR not in outcomes


def _awaiting_approval_reason(reviewer: _TrialReviewer | None) -> str:
    """Why a trial's assertions were not evaluated when its run stopped awaiting approval."""

    if reviewer is None:
        detail = "no eval reviewer was declared to approve it"
    else:
        detail = reviewer.stop_reason or "the eval reviewer found no approval it could resolve"
    return (
        f"Not evaluated ({_AWAITING_APPROVAL}): the candidate's run stopped on a tool call "
        f"awaiting approval; {detail}."
    )


def _execution_limit(events: Sequence[Event]) -> EvalExecutionLimit | None:
    """Name the run limit that stopped an interrupted session, from its terminal event."""

    if not events or events[-1].type != EventType.SESSION_INTERRUPTED:
        return None
    payload = events[-1].payload
    limit = payload.get("limit")
    if payload.get("interruption_type") != "limit_reached" or limit not in _EXECUTION_LIMITS:
        return None
    return cast("EvalExecutionLimit", limit)


def _session_failure_reason(events: Iterable[Event]) -> str:
    for event in events:
        if event.type == EventType.SESSION_FAILED:
            error = event.payload.get("error")
            if isinstance(error, str) and error.strip():
                return f"Session failed: {error}"
            return "Session failed."
    return "Session ended in a failed state."


def _candidate_failure_evidence(
    failure_event: Event | None,
    run_exception: BaseException | None,
    *,
    redactor: SecretRedactor,
) -> FailureEvidence | None:
    """Why the candidate's environment or setup failed, as the trial's ``failure_evidence``.

    A session that failed names its cause in its ``session.failed`` event, whose
    ``error`` the trial's error repeats; a run that raised names it in its exception.
    The message is masked and bounded as a tool failure's is. Session identities and
    branch snapshots stay out, as a published trial carries no session identity.
    """

    if failure_event is not None:
        payload = failure_event.payload
        recorded = _recorded_failure_evidence(payload)
        error = payload.get("error")
        message = (
            redactor.with_python_repr_forms().redact_text_bounded(
                error.strip(), max_bytes=FAILURE_EVIDENCE_MESSAGE_MAX_CHARS
            )
            if isinstance(error, str) and error.strip()
            else None
        )
    elif run_exception is not None:
        try:
            recorded = exception_evidence(run_exception)
        except BaseException:
            # A hostile exception never replaces the candidate's failure with its own.
            recorded = FailureEvidence(classification="failure")
        message = failure_evidence_message(run_exception, redactor=redactor)
    else:
        return None
    snapshot = FailureEvidence(
        classification=recorded.classification,
        deadline=recorded.deadline,
        deadline_phase=recorded.deadline_phase,
        exception_types=recorded.exception_types,
        truncated=recorded.truncated or bool(recorded.branch_failures),
        secondary_failures=recorded.secondary_failures,
        exception_message=message or None,
    )
    return FailureEvidence.model_validate(_redacted_failure_evidence(snapshot, redactor=redactor))


def _provider_error(
    events: Sequence[Event], *, redactor: SecretRedactor
) -> EvalProviderError | None:
    """The identifiers of the failure that ended the session's last model attempt.

    The run outcome's failure reads them from the events. A provider name is
    masked like a failure's message; an error type or code that holds a
    registered secret, or does not look like an identifier, is left out.
    """

    try:
        failure = RunOutcome.from_events(events).failure
    except (TypeError, ValueError):
        return None
    if failure is None:
        return None

    def identifier(value: str | None, pattern: re.Pattern[str], max_chars: int) -> str | None:
        if value is None or len(value) > max_chars or pattern.fullmatch(value) is None:
            return None
        return value if redactor.redact_text(value) == value else None

    name = failure.provider_name
    error = EvalProviderError(
        error_type=identifier(
            failure.error_type or next(iter(failure.exception_types), None),
            _EXCEPTION_TYPE_NAME,
            128,
        ),
        classification=failure.classification,
        provider_name=None if name is None else redactor.redact_text_bounded(name, max_bytes=256),
        status_code=failure.status_code,
        provider_error_code=identifier(
            failure.provider_error_code,
            _PROVIDER_ERROR_CODE,
            EVAL_PROVIDER_ERROR_CODE_MAX_CHARS,
        ),
    )
    return error if error.model_dump() else None


_EXCEPTION_TYPE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PROVIDER_ERROR_CODE = re.compile(EVAL_PROVIDER_ERROR_CODE_PATTERN)


def _recorded_failure_evidence(payload: Mapping[str, Any]) -> FailureEvidence:
    """The evidence a ``session.failed`` event records, else the error type it names."""

    for recorded in (
        payload.get("failure_evidence"),
        {"classification": "failure", "exception_types": [payload.get("error_type")]},
    ):
        try:
            return FailureEvidence.model_validate(recorded)
        except ValidationError:
            continue
    return FailureEvidence(classification="failure")


_EXTERNAL_TARGET_DIAGNOSTIC_BY_PROVIDER_CODE = {
    "external_container_unavailable": EvalTrialDiagnosticCode.EXTERNAL_TARGET_UNAVAILABLE,
    "external_container_cancelled": EvalTrialDiagnosticCode.EXTERNAL_TARGET_CANCELLED,
    "external_container_unknown": EvalTrialDiagnosticCode.EXTERNAL_TARGET_UNKNOWN,
    "external_container_incomplete": EvalTrialDiagnosticCode.EXTERNAL_TARGET_INCOMPLETE,
    "external_container_identity_mismatch": (
        EvalTrialDiagnosticCode.EXTERNAL_TARGET_IDENTITY_MISMATCH
    ),
    "external_container_failed": EvalTrialDiagnosticCode.EXTERNAL_TARGET_FAILED,
    "external_container_oom_killed": EvalTrialDiagnosticCode.EXTERNAL_TARGET_FAILED,
}
_EXTERNAL_UNAVAILABLE_DIAGNOSTICS = frozenset(
    {
        EvalTrialDiagnosticCode.EXTERNAL_TARGET_UNAVAILABLE,
        EvalTrialDiagnosticCode.EXTERNAL_TARGET_CANCELLED,
        EvalTrialDiagnosticCode.EXTERNAL_TARGET_UNKNOWN,
        EvalTrialDiagnosticCode.EXTERNAL_TARGET_INCOMPLETE,
        EvalTrialDiagnosticCode.EXTERNAL_TARGET_IDENTITY_MISMATCH,
    }
)


def _external_target_diagnostic(events: Iterable[Event]) -> EvalTrialDiagnosticCode | None:
    for event in reversed(tuple(events)):
        if event.type != EventType.MODEL_ERROR:
            continue
        code = event.payload.get("provider_error_code")
        if type(code) is str:
            diagnostic = _EXTERNAL_TARGET_DIAGNOSTIC_BY_PROVIDER_CODE.get(code)
            if diagnostic is not None:
                return diagnostic
    return None


def _trial_status(
    run_error: str | None,
    unavailable_reason: str | None,
    assertions: Sequence[EvalAssertionResult],
) -> EvalStatus:
    if run_error is not None:
        return EvalStatus.ERROR
    if unavailable_reason is not None:
        return EvalStatus.UNAVAILABLE
    if not assertions:
        return EvalStatus.SKIPPED
    outcomes = tuple(assertion.outcome for assertion in assertions)
    if EvalOutcome.ERROR in outcomes:
        return EvalStatus.ERROR
    if EvalOutcome.UNAVAILABLE in outcomes:
        return EvalStatus.UNAVAILABLE
    if EvalOutcome.FAILED in outcomes:
        return EvalStatus.FAILED
    return EvalStatus.PASSED


def _trial_score(
    status: EvalStatus,
    assertions: Sequence[EvalAssertionResult],
) -> float | None:
    if status in (EvalStatus.ERROR, EvalStatus.UNAVAILABLE):
        return None
    if status == EvalStatus.SKIPPED:
        return 0.0
    if not assertions:
        return 0.0
    scores = tuple(assertion.score for assertion in assertions)
    if any(score is None for score in scores):
        return None
    numeric = tuple(score for score in scores if score is not None)
    return sum(numeric) / len(numeric)


def _duration_ms(started_at: datetime, completed_at: datetime) -> int:
    return max(int((completed_at - started_at).total_seconds() * 1000), 0)
