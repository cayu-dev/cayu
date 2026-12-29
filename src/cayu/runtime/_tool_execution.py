from __future__ import annotations

import asyncio
import json
import logging
import traceback as traceback_module
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from cayu._exception_groups import exception_cause, exception_tree_contains
from cayu._owner_cancellation import (
    absorb_stale_must_cancel,
    active_signed_count,
    adjust_active_signed,
    has_pending_external_cancel,
    internal_cancel,
    internal_uncancel,
)
from cayu._task_wait import restore_task_cancellation_requests
from cayu._validation import (
    DurableValueError,
    FrozenJsonDict,
    copy_durable_json_object,
    copy_durable_metadata,
    freeze_json_value,
    thaw_json_value,
)
from cayu.deadlines import ExecutionDeadlineExceeded, current_execution_deadline
from cayu.environments.admission import ExecutionAdmissionError
from cayu.failure_evidence import FailureEvidence, exception_evidence
from cayu.knowledge.access import agent_knowledge_scope, session_knowledge_labels
from cayu.resource_access import model_data_access
from cayu.runners._adapter_identity import trusted_runner_adapter_name
from cayu.runners._diagnostics import (
    trusted_runner_error_type_name,
    trusted_runner_exception_type_name,
    trusted_runner_unavailable_reason,
)
from cayu.runners.base import (
    RunnerExecutionError,
    RunnerUnavailableError,
    runner_error_text,
    runner_workspace_mutation_settlement,
)
from cayu.runtime import _tool_results as tool_results
from cayu.runtime._auxiliary_invocation import AuxiliaryInferenceScope
from cayu.runtime._diagnostics import ExceptionDiagnostic
from cayu.runtime._durable_subagents import (
    durable_subagent_committed_cancellation_outcome,
    durable_subagent_unsettled_cancellation_outcome,
    is_durable_subagent_submission_unsettled,
)
from cayu.runtime._exception_detail import failure_evidence_message
from cayu.runtime._isolated_tool_process import (
    IsolatedToolCleanupUnproven,
    IsolatedToolDeadlineExceeded,
    IsolatedToolFailure,
    IsolatedToolInvalidOutput,
    IsolatedToolPreDispatchFailure,
    IsolatedToolSettlementFailure,
    execute_process_isolated_tool,
    isolated_failure_text,
    isolated_tool_execution_contract,
)
from cayu.runtime._isolated_tool_protocol import ISOLATED_TOOL_STDERR_WINDOW_CHARS
from cayu.runtime._phase_timing import phase_scope
from cayu.runtime._tool_identity import tool_idempotency_key as tool_idempotency_key
from cayu.tools._invocation_lifetime import tool_invocation_lifetime
from cayu.tools._runner import (
    invocation_interactive_processes,
    is_current_runner_cancellation_group,
    sanitize_runner_failure_group,
)
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult
from cayu.tools.isolated import ProcessIsolatedTool
from cayu.tools.policy import ToolPolicyResult
from cayu.tools.tool_runs import tool_runs_lifetime
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor

if TYPE_CHECKING:
    from cayu.runtime._invocation_secrets import InvocationPublicationSnapshot

logger = logging.getLogger(__name__)

_OUTCOME_CONSTRUCTION_TOKEN = object()
# A logged traceback is not durable, but a deep recursion must not flood logs.
_LOGGED_TOOL_TRACEBACK_MAX_CHARS = 32 * 1024
_BASE_EXCEPTION_ARGS_DESCRIPTOR = BaseException.__dict__["args"]


class _ToolTimeoutCancellationMarker:
    """Per-call authority for the cancellation requested by the tool deadline."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<tool-timeout-cancellation>"

    __str__ = __repr__


class _ToolTimeoutOwner:
    """Own one marker-authenticated timeout request without hiding caller cancellation."""

    __slots__ = (
        "_cancellation_baseline",
        "_entry_pending_cancel",
        "_expired",
        "_external_request_count",
        "_handle",
        "_latest_external_message",
        "_marker",
        "_owned_request_consumed",
        "_owned_request_uncancelled",
        "_previous_cancel_message",
        "_request_dispatched",
        "_same_task",
        "_signed_active",
        "_stops_at",
        "_task",
    )

    def __init__(self, timeout_seconds: float, *, same_task: bool = False) -> None:
        """``same_task`` means the tool runs in this owner's task, not a child task.

        A shield in that task can then consume caller requests along with this
        owner's; ``callers_consumed`` separates them from its reported count.
        """

        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("Tool timeout requires an active asyncio task.")
        self._task = task
        self._cancellation_baseline = task.cancelling()
        self._entry_pending_cancel = has_pending_external_cancel(task)
        self._marker = _ToolTimeoutCancellationMarker()
        self._expired = False
        self._external_request_count = 0
        self._latest_external_message: object | None = None
        self._previous_cancel_message: object | None = getattr(task, "_cancel_message", None)
        self._request_dispatched = False
        self._same_task = same_task
        self._signed_active = False
        self._owned_request_consumed = False
        self._owned_request_uncancelled = False
        loop = asyncio.get_running_loop()
        self._stops_at = loop.time() + timeout_seconds
        self._handle: asyncio.TimerHandle | None = loop.call_later(
            timeout_seconds,
            self._expire,
        )

    def stops_at(self) -> float:
        """The event-loop time at which this owner stops the call."""

        return self._stops_at

    def _expire(self) -> None:
        self._handle = None
        self._expired = True
        # Do not overwrite a caller request that is already pending delivery.
        # The expired owner still classifies the later durable handoff, but it
        # contributes no cancellation request for that handoff to subtract.
        if self._task.cancelling() > self._cancellation_baseline:
            return
        if internal_cancel(self._task, self._marker, signed=True):
            self._request_dispatched = True
            self._signed_active = True

    def _cancel_handle(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is not None:
            handle.cancel()

    def _release_signed(self) -> None:
        if self._signed_active:
            self._signed_active = False
            adjust_active_signed(self._task, -1)

    def close(self) -> None:
        self._cancel_handle()
        self._release_signed()

    def consume_request(self) -> None:
        """Remove this owner's request after its timeout callback has fired."""

        self._cancel_handle()
        pending_requests = max(
            self._task.cancelling() - self._cancellation_baseline,
            0,
        )
        owned_request_is_pending = self._request_dispatched and pending_requests > 0
        self._owned_request_consumed = self._request_dispatched and not owned_request_is_pending
        self._external_request_count = max(
            pending_requests - int(owned_request_is_pending),
            0,
        )
        if self._external_request_count > 0:
            self._latest_external_message = getattr(self._task, "_cancel_message", None)
        if (
            owned_request_is_pending
            and internal_uncancel(self._task, signed=self._signed_active) > 0
        ):
            self._signed_active = False
            self._owned_request_uncancelled = True
            if getattr(self._task, "_cancel_message", None) is self._marker:
                cast("Any", self._task)._cancel_message = self._previous_cancel_message
        else:
            self._release_signed()

    async def absorb_stale_cancellation(self) -> None:
        """Absorb a stale pending delivery left after uncancelling at ``c_0 > 0``."""

        if (
            self._owned_request_uncancelled
            and self._external_request_count == 0
            and not self._entry_pending_cancel
            and active_signed_count(self._task) == 0
        ):
            try:
                await absorb_stale_must_cancel(self._task)
            except asyncio.CancelledError:
                pending_requests = max(
                    self._task.cancelling() - self._cancellation_baseline,
                    0,
                )
                self._external_request_count = max(pending_requests, 1)
                self._latest_external_message = getattr(self._task, "_cancel_message", None)
                raise

    def callers_consumed(self, consumed_requests: int) -> int:
        """How many requests a shield consumed beyond this owner's own.

        In a child task the settlement consumed only that child's requests:
        evidence, not caller requests to replay here. In this owner's task,
        every consumed request but this owner's own was a caller's. If a
        caller's pending request was taken for this owner's and removed above,
        this owner's own request was consumed instead, so it is counted here.
        """

        if not self._same_task:
            return 0
        return max(consumed_requests - int(self._owned_request_consumed), 0)

    def cancellation_request_count(self) -> int:
        return int(self._request_dispatched)

    def external_request_count(self) -> int:
        return self._external_request_count

    def expired(self) -> bool:
        return self._expired

    def owns(self, cancellation: asyncio.CancelledError) -> bool:
        try:
            args = _BASE_EXCEPTION_ARGS_DESCRIPTOR.__get__(cancellation, BaseException)
        except BaseException:
            return False
        return type(args) is tuple and len(args) == 1 and args[0] is self._marker

    def caller_cancellation(
        self,
        observed: asyncio.CancelledError,
    ) -> asyncio.CancelledError:
        """Return caller evidence without exposing the private deadline marker."""

        if self._external_request_count < 1 or not self.owns(observed):
            return observed
        if self._latest_external_message is None:
            return asyncio.CancelledError()
        return asyncio.CancelledError(self._latest_external_message)


def _caller_cancellation_after_tool_timeout(
    cancellation: asyncio.CancelledError,
    subsequent_cancellation: asyncio.CancelledError | None,
    *,
    timer: _ToolTimeoutOwner,
) -> asyncio.CancelledError:
    """Select the first retained cancellation not owned by the tool deadline."""

    for candidate in (cancellation, subsequent_cancellation):
        if candidate is not None and not timer.owns(candidate):
            return candidate
    return asyncio.CancelledError("Tool execution was cancelled during timeout settlement.")


def _isolated_cancellation_cause(
    tool: Tool,
    cancellation: asyncio.CancelledError,
) -> IsolatedToolFailure | IsolatedToolDeadlineExceeded | None:
    """Copy only fixed runtime-owned process evidence onto caller cancellation."""

    if type(tool) is not ProcessIsolatedTool:
        return None
    cause = exception_cause(cancellation)
    if type(cause) is IsolatedToolCleanupUnproven:
        return IsolatedToolCleanupUnproven(cause.code)
    if type(cause) is IsolatedToolInvalidOutput:
        return IsolatedToolInvalidOutput(cause.code)
    if type(cause) is IsolatedToolPreDispatchFailure:
        return IsolatedToolPreDispatchFailure(cause.code)
    if type(cause) is IsolatedToolFailure:
        return IsolatedToolFailure(cause.code)
    if type(cause) is IsolatedToolDeadlineExceeded:
        return IsolatedToolDeadlineExceeded()
    return None


class ToolDispatchAdmissionRefusal(ExecutionAdmissionError):
    """Internal proof that the runtime callback refused before Tool.run."""

    def __init__(self, refusal: ExecutionAdmissionError, *, owner: object) -> None:
        super().__init__(refusal.decision)
        self.refusal = refusal
        self.owner = owner


@dataclass(frozen=True, slots=True, init=False)
class ToolExecutionOutcome:
    """Runtime-owned result plus terminal controls a tool cannot supply.

    Tools are accepted only when they return an exact ``ToolResult``. This
    envelope is created after execution by this module and carries control
    evidence separately, so a forged result or hook cannot clear replay and
    reconciliation semantics.
    """

    result: ToolResult
    _terminal_payload: FrozenJsonDict
    # Process-local: the exception the tool body raised, kept until the
    # invocation's secret scope is final. Never serialized or compared.
    _raised: BaseException | None = field(compare=False, repr=False)
    # Whether the runtime withheld the call before dispatch (``withheld_outcome``).
    not_dispatched: bool = field(compare=False, repr=False)

    def __init__(
        self,
        result: ToolResult,
        terminal_payload: dict[str, Any],
        *,
        _token: object,
        _raised: BaseException | None = None,
        not_dispatched: bool = False,
    ) -> None:
        if _token is not _OUTCOME_CONSTRUCTION_TOKEN:
            raise TypeError("ToolExecutionOutcome is runtime-owned.")
        validated_result = tool_results.normalize_tool_result(
            tool_results.validate_tool_result(result)
        )
        validated_result = ToolResult(
            content=validated_result.content,
            structured=tool_results.restore_runtime_tool_result_control_authority(
                validated_result.structured,
                terminal_payload,
            ),
            artifacts=validated_result.artifacts,
            is_error=validated_result.is_error,
            no_outside_content=validated_result.no_outside_content,
        )
        copied_payload = copy_durable_json_object(
            terminal_payload,
            "tool_execution_terminal_payload",
        )
        frozen_payload = freeze_json_value(copied_payload)
        if type(frozen_payload) is not FrozenJsonDict:
            raise AssertionError("Frozen terminal tool payload must be an object.")
        object.__setattr__(self, "result", validated_result)
        object.__setattr__(self, "_terminal_payload", frozen_payload)
        object.__setattr__(self, "_raised", _raised)
        object.__setattr__(self, "not_dispatched", not_dispatched)

    @property
    def allows_hook_modification(self) -> bool:
        # A withheld call's refusal is the runtime's decision, which hooks only observe.
        return not self.publish_before_hooks and not self.not_dispatched

    @property
    def publish_before_hooks(self) -> bool:
        """Whether authoritative terminal evidence must precede observational hooks."""

        return bool(self._terminal_payload) and (
            self._terminal_payload.get("tool_effect") != ToolEffect.NONE.value
        )

    def terminal_payload_fields(self) -> dict[str, Any]:
        fields = thaw_json_value(self._terminal_payload)
        if type(fields) is not dict:
            raise AssertionError("Terminal tool payload must thaw to an object.")
        return copy_durable_json_object(fields, "tool_execution_terminal_payload")


def _execution_outcome(
    result: ToolResult,
    terminal_payload: dict[str, Any] | None = None,
    *,
    not_dispatched: bool = False,
) -> ToolExecutionOutcome:
    return ToolExecutionOutcome(
        result,
        dict(terminal_payload or {}),
        _token=_OUTCOME_CONSTRUCTION_TOKEN,
        not_dispatched=not_dispatched,
    )


def withheld_outcome(result: ToolResult) -> ToolExecutionOutcome:
    """The outcome of a call the runtime ended before dispatch, with ``result``: an
    ordinary failed result, no effect intent begun, and not replaceable by hooks."""

    return _execution_outcome(result, not_dispatched=True)


def _exception_outcome(
    result: ToolResult,
    terminal_payload: dict[str, Any],
    *,
    exception: BaseException,
) -> ToolExecutionOutcome:
    """Return the failure outcome for an exception raised by the tool body.

    Only the caught invocation exception populates ``failure_evidence``. The
    effect remains uncertain; an exception is never settlement evidence. Its
    message and traceback wait for the final secret scope: see
    ``_finish_raised_outcome``.
    """

    return ToolExecutionOutcome(
        result,
        {
            **terminal_payload,
            "failure_evidence": exception_evidence(exception).model_dump(mode="json"),
        },
        _token=_OUTCOME_CONSTRUCTION_TOKEN,
        _raised=exception,
    )


def _finish_raised_outcome(
    outcome: ToolExecutionOutcome,
    *,
    tool: Tool,
    ctx: ToolContext,
    redactor: SecretRedactor,
) -> ToolExecutionOutcome:
    """Log the traceback and keep the message once the secret scope is final.

    ``redactor`` is the sealed invocation scope's redactor, so a secret
    registered after the raise is still masked. An unsafe scope never reaches
    this: neither text may then leave the process.
    """

    exception = outcome._raised
    if exception is None:
        return outcome
    _log_tool_exception(exception, tool=tool, ctx=ctx, redactor=redactor)
    # Masked with the invocation's workload redactor, as the tool result transcript
    # is, and again when the sealed scope publishes the event.
    message = failure_evidence_message(exception, redactor=redactor)
    if message is None:
        return outcome
    payload = outcome.terminal_payload_fields()
    try:
        evidence = FailureEvidence.model_validate(payload["failure_evidence"])
    except Exception:
        return outcome
    # The message is already bounded to the field's limit.
    payload["failure_evidence"] = evidence.model_copy(
        update={"exception_message": message}
    ).model_dump(mode="json")
    return _execution_outcome(outcome.result, payload)


def _log_tool_exception(
    exception: BaseException,
    *,
    tool: Tool,
    ctx: ToolContext,
    redactor: SecretRedactor,
) -> None:
    """Log the redacted traceback in the process that ran the tool.

    Logging is diagnostic only: a rendering or handler failure never replaces
    the tool outcome.
    """

    try:
        mask = redactor.diagnostic_mask()
        try:
            rendered = mask("".join(traceback_module.format_exception(exception))).rstrip()
        except BaseException:
            # Rendering runs exception code; keep the type when it fails.
            rendered = f"{_safe_type_name(exception)} (traceback could not be rendered)"
        if len(rendered) > _LOGGED_TOOL_TRACEBACK_MAX_CHARS:
            # Keep the end: it names the raising frame and the exception.
            rendered = "...[truncated]\n" + rendered[-_LOGGED_TOOL_TRACEBACK_MAX_CHARS:]
        logger.error(
            "Tool %s raised in session %s (idempotency key %s):\n%s",
            mask(_safe_tool_name(tool)),
            mask(ctx.session_id),
            mask(ctx.idempotency_key or "none"),
            rendered,
        )
    except Exception:
        return


def _log_suppressed_tool_exception(
    *, tool: Tool, ctx: ToolContext, redactor: SecretRedactor
) -> None:
    """Record that the tool raised, without any of its unsafe text."""

    try:
        logger.error(
            "Tool %s raised in session %s (idempotency key %s); its message and "
            "traceback were omitted because the secret-redaction scope could not "
            "be finalized safely.",
            redactor.redact_text(_safe_tool_name(tool)),
            redactor.redact_text(ctx.session_id),
            redactor.redact_text(ctx.idempotency_key or "none"),
        )
    except Exception:
        return


def terminal_payload_limit_failure(
    *,
    effect: ToolEffect,
    maximum_bytes: int,
    observed_bytes: int,
    redactor: SecretRedactor,
) -> ToolExecutionOutcome:
    """Return bounded authority for a tool that violated its declared output contract."""

    if type(maximum_bytes) is not int or maximum_bytes <= 0:
        raise ValueError("maximum_bytes must be a positive integer.")
    if type(observed_bytes) is not int or observed_bytes <= maximum_bytes:
        raise ValueError("observed_bytes must exceed maximum_bytes.")
    message = (
        "Tool output violated its registered durable terminal payload limit "
        f"({observed_bytes} bytes observed; {maximum_bytes} bytes allowed)."
    )
    result, controls = tool_results.terminal_failure_result(
        terminal_outcome="invalid_tool_output",
        effect=effect,
        message=message,
        redactor=redactor,
        # The same size code a result over the durable record limit carries,
        # so callers read one stable code for "the tool returned too much".
        diagnostic=ExceptionDiagnostic(
            message=message,
            error_type="DurableValueError",
            durable_value_error_code="json_value_too_large",
            durable_value_error_path="$",
            durable_value_error_limit=maximum_bytes,
            durable_value_error_observed_lower_bound=observed_bytes,
        ),
    )
    return _execution_outcome(result, controls)


def durable_output_limit_failure(
    *,
    error: DurableValueError,
    effect: ToolEffect,
    result: ToolResult,
    redactor: SecretRedactor,
    projection_evidence: dict[str, Any] | None = None,
) -> ToolExecutionOutcome:
    """Use the existing effect-safe invalid-output disposition for size failures."""

    diagnostic = tool_results.exception_diagnostic(
        error,
        empty_message="Tool output exceeded the durable record limit.",
        nonportable_message="Tool output exceeded the durable record limit.",
        redactor=redactor,
    )
    raw_evidence = tool_results.raw_tool_result_evidence(result)
    if projection_evidence is not None:
        raw_evidence = {"projection_evidence": projection_evidence, **raw_evidence}
    failed, controls = tool_results.terminal_failure_result(
        terminal_outcome="invalid_tool_output",
        effect=effect,
        message=diagnostic.message,
        diagnostic=diagnostic,
        raw_evidence=raw_evidence,
        redactor=redactor,
    )
    return _execution_outcome(failed, controls)


def _timeout_stop_controls(
    *,
    timeout_seconds: float | None,
    run_time_limited: bool,
) -> dict[str, Any]:
    if timeout_seconds is None:
        return {}
    return {
        "stopped_by": "run_time_limit" if run_time_limited else "tool_timeout",
        "stopped_after_seconds": round(timeout_seconds, 3),
    }


def _isolated_failure_outcome(
    *,
    terminal_outcome: str,
    effect: ToolEffect,
    message: str,
    failure_code: str,
    redactor: SecretRedactor,
    cleanup_failure_code: str | None = None,
    timeout_controls: dict[str, Any] | None = None,
) -> ToolExecutionOutcome:
    result, controls = tool_results.terminal_failure_result(
        terminal_outcome=terminal_outcome,
        effect=effect,
        message=message,
        redactor=redactor,
    )
    structured = dict(result.structured or {})
    isolated_controls: dict[str, Any] = {
        "isolated_tool_failure_code": failure_code,
        "tool_execution_boundary": "posix_process",
        "tool_timeout_strength": "hard_process_deadline",
    }
    if cleanup_failure_code is not None:
        isolated_controls["isolated_tool_cleanup_failure_code"] = cleanup_failure_code
    if timeout_controls:
        isolated_controls.update(timeout_controls)
    structured.update(isolated_controls)
    controls.update(isolated_controls)
    return _execution_outcome(
        ToolResult(
            content=result.content,
            structured=structured,
            artifacts=result.artifacts,
            is_error=True,
        ),
        controls,
    )


def _tool_timer(
    timeout_seconds: float | None, run_time_left_seconds: float | None
) -> tuple[float | None, bool]:
    """Pick the earlier of the tool timeout and the run's remaining time.

    Returns the timer's seconds and whether the run's time limit set it.
    """

    if run_time_left_seconds is None:
        return timeout_seconds, False
    run_time_left_seconds = max(run_time_left_seconds, 0.0)
    if timeout_seconds is not None and timeout_seconds <= run_time_left_seconds:
        return timeout_seconds, False
    return run_time_left_seconds, True


def _runner_confirmed_stop(tool: Tool, cancellation: asyncio.CancelledError) -> bool:
    """Whether the cancelled call's runner confirmed that the command it ran has stopped.

    Only a tool that declares ``runner_stop_settles_call`` qualifies: its one
    effect while it waits is that command. The proof is the runner's own
    cleanup receipts on the cancellation (every ``kill_command`` completed, or
    a completed ``kill_sandbox``), with no runner cleanup or workspace
    settlement failure attached as its cause. A missing or failed receipt
    proves nothing, so the call's outcome stays unknown.
    """

    try:
        settles = tool.runner_stop_settles_call
    except Exception:
        return False
    if settles is not True or exception_cause(cancellation) is not None:
        return False
    return runner_workspace_mutation_settlement(result=None, error=cancellation) in {
        "complete",
        "runner_quiescent",
    }


def _tool_timeout_outcome(
    *,
    tool: Tool,
    effect: ToolEffect,
    timeout_seconds: float | None,
    redactor: SecretRedactor,
    run_time_limited: bool = False,
    runner_stopped: bool = False,
) -> ToolExecutionOutcome:
    message = (
        f"Tool call stopped after {timeout_seconds:g} seconds: the run reached its time limit."
        if run_time_limited and timeout_seconds is not None
        else f"Tool call timed out after {timeout_seconds} seconds."
    )
    if run_time_limited and runner_stopped and timeout_seconds is not None:
        # The run's own time limit cut the call and its runner confirmed the
        # command stopped, so nothing of the call is still running or unknown:
        # it ends as an ordinary timed-out failure, like a command that hit
        # its own timeout, and the run finishes the way ``on_limit`` says.
        return _execution_outcome(
            ToolResult(
                content=f"{message} The command was stopped before it finished.",
                structured={
                    "timed_out": True,
                    "stopped_by": "run_time_limit",
                    "stopped_after_seconds": round(timeout_seconds, 3),
                },
                is_error=True,
            )
        )
    stop_controls = _timeout_stop_controls(
        timeout_seconds=timeout_seconds,
        run_time_limited=run_time_limited,
    )
    if type(tool) is ProcessIsolatedTool:
        return _isolated_failure_outcome(
            terminal_outcome="tool_execution_timeout",
            effect=effect,
            message=message,
            failure_code="hard_process_deadline_exceeded",
            redactor=redactor,
            timeout_controls=stop_controls,
        )
    result, controls = tool_results.terminal_failure_result(
        terminal_outcome="tool_execution_timeout",
        effect=effect,
        message=message,
        redactor=redactor,
    )
    timeout_controls = {
        "tool_execution_boundary": "in_process",
        "tool_timeout_strength": "cooperative_in_process",
        **stop_controls,
    }
    structured = dict(result.structured or {})
    structured.update(timeout_controls)
    controls.update(timeout_controls)
    return _execution_outcome(
        ToolResult(
            content=result.content,
            structured=structured,
            artifacts=result.artifacts,
            is_error=True,
        ),
        controls,
    )


async def run_tool(
    *,
    tool: Tool,
    effect: ToolEffect,
    ctx: ToolContext,
    arguments: dict[str, Any],
    redactor: Callable[[], SecretRedactor],
    registered_schema: dict[str, Any] | None = None,
    registered_execution_contract: dict[str, Any] | None = None,
    finalize_publication: Callable[[], InvocationPublicationSnapshot] | None = None,
    timeout_seconds: float | None = None,
    run_time_left_seconds: float | None = None,
    before_dispatch: Callable[[], Awaitable[None]] | None = None,
    reconcile_result: Callable[[], Awaitable[ToolResult | None]] | None = None,
    inference_scope: AuxiliaryInferenceScope | None = None,
    on_invoke: Callable[[], None] | None = None,
) -> ToolExecutionOutcome:
    """Execute one tool and seal its evolving secret scope before publication.

    ``on_invoke`` is called immediately before the tool body runs, after every
    dispatch and pre-dispatch check has passed. ``run_time_left_seconds`` caps
    the call like ``timeout_seconds`` does, with a result naming the run's time
    limit; the registered execution contract still uses ``timeout_seconds``.
    """

    if finalize_publication is not None and not callable(finalize_publication):
        raise TypeError("finalize_publication must be callable or None.")
    if before_dispatch is not None and not callable(before_dispatch):
        raise TypeError("before_dispatch must be callable or None.")
    if reconcile_result is not None and not callable(reconcile_result):
        raise TypeError("reconcile_result must be callable or None.")
    if on_invoke is not None and not callable(on_invoke):
        raise TypeError("on_invoke must be callable or None.")
    try:
        outcome = await _run_tool(
            tool=tool,
            effect=effect,
            ctx=ctx,
            arguments=arguments,
            redactor=redactor,
            registered_schema=registered_schema,
            registered_execution_contract=registered_execution_contract,
            timeout_seconds=timeout_seconds,
            run_time_left_seconds=run_time_left_seconds,
            before_dispatch=before_dispatch,
            inference_scope=inference_scope,
            on_invoke=on_invoke,
        )
        # Runtime-owned reconciliation cannot erase timeout, policy, invalid-output,
        # or uncertain-effect controls. Its replacement follows normal validation
        # before the evolving secret scope is sealed below.
        if reconcile_result is not None and not outcome.terminal_payload_fields():
            replacement = await reconcile_result()
            if replacement is not None:
                outcome = _execution_outcome(replacement)
    except BaseException:
        if finalize_publication is not None:
            finalize_publication()
        raise
    if finalize_publication is None:
        return _finish_raised_outcome(
            outcome, tool=tool, ctx=ctx, redactor=_active_redactor(redactor)
        )
    publication = finalize_publication()
    if not publication.unsafe_output:
        return _finish_raised_outcome(outcome, tool=tool, ctx=ctx, redactor=publication.redactor)
    if outcome._raised is not None:
        _log_suppressed_tool_exception(tool=tool, ctx=ctx, redactor=publication.redactor)
    ctx._discard_policy_denials_for(tool)
    result, controls = tool_results.terminal_failure_result(
        terminal_outcome="invalid_tool_output",
        effect=effect,
        message=(
            "Tool output was omitted because its secret-redaction scope could "
            "not be finalized safely before publication."
        ),
        redactor=publication.redactor,
    )
    return _execution_outcome(result, controls)


async def _run_tool(
    *,
    tool: Tool,
    effect: ToolEffect,
    ctx: ToolContext,
    arguments: dict[str, Any],
    redactor: Callable[[], SecretRedactor],
    registered_schema: dict[str, Any] | None,
    registered_execution_contract: dict[str, Any] | None,
    timeout_seconds: float | None,
    before_dispatch: Callable[[], Awaitable[None]] | None,
    inference_scope: AuxiliaryInferenceScope | None,
    on_invoke: Callable[[], None] | None = None,
    run_time_left_seconds: float | None = None,
) -> ToolExecutionOutcome:
    timer_seconds, run_time_limited = _tool_timer(timeout_seconds, run_time_left_seconds)
    timer: _ToolTimeoutOwner | None = None
    grouped_failure: BaseExceptionGroup | None = None
    current_task = asyncio.current_task()
    cancellation_baseline = 0 if current_task is None else current_task.cancelling()
    dispatch_owner = object()
    if type(effect) is not ToolEffect:
        raise TypeError("effect must be a ToolEffect.")
    if not callable(redactor):
        raise TypeError("redactor must be a callable returning SecretRedactor.")
    try:

        async def invoke_registered_tool() -> ToolResult:
            if before_dispatch is not None:
                try:
                    with phase_scope("authorization"):
                        await before_dispatch()
                except ExecutionAdmissionError as refusal:
                    raise ToolDispatchAdmissionRefusal(refusal, owner=dispatch_owner) from None
            current_execution_deadline().require_admission("tool")
            # Only the tool body uses model-facing store restrictions. Dispatch,
            # reconciliation, and publication retain Runtime-owned bookkeeping access.
            if type(tool) is not ProcessIsolatedTool:
                if on_invoke is not None:
                    on_invoke()
                # A tool such as exec_command fits its own work into the time
                # the run's limit leaves it, so it can settle before the cut.
                run_time_stops_at = (
                    timer.stops_at() if timer is not None and run_time_limited else None
                )
                # Knowledge the tool reads or writes is pinned to its session's labels
                # (a scope's `session_label_keys`), with or without a member binding, and
                # narrowed to its agent's knowledge scope.
                failure: Exception | None = None
                try:
                    if inference_scope is not None:
                        async with inference_scope.lifetime():
                            with tool_invocation_lifetime(ctx, run_time_stops_at=run_time_stops_at):
                                async with (
                                    model_data_access(),
                                    invocation_interactive_processes(ctx.runner),
                                    tool_runs_lifetime(ctx.tools),
                                ):
                                    with (
                                        session_knowledge_labels(ctx.session_labels),
                                        agent_knowledge_scope(ctx.agent_knowledge_scope),
                                        phase_scope("execution"),
                                    ):
                                        result = await tool.run(ctx, arguments)
                    else:
                        with tool_invocation_lifetime(ctx, run_time_stops_at=run_time_stops_at):
                            async with (
                                model_data_access(),
                                invocation_interactive_processes(ctx.runner),
                                tool_runs_lifetime(ctx.tools),
                            ):
                                with (
                                    session_knowledge_labels(ctx.session_labels),
                                    agent_knowledge_scope(ctx.agent_knowledge_scope),
                                    phase_scope("execution"),
                                ):
                                    result = await tool.run(ctx, arguments)
                except Exception as raised:
                    failure = raised
                # Whether the body took the knowledge store without recording what it
                # showed, written once the body's scopes are closed and outside its error,
                # so a failed write carries nothing the tool raised. A cancelled body showed
                # nothing and records nothing.
                await ctx._record_knowledge_reads()
                if failure is not None:
                    raise failure
                return result
            if registered_schema is None:
                raise IsolatedToolPreDispatchFailure("registered_schema_missing")
            if registered_execution_contract is None:
                raise IsolatedToolPreDispatchFailure("registered_execution_contract_missing")
            current_execution_contract = isolated_tool_execution_contract(
                tool,
                runtime_timeout_seconds=timeout_seconds,
            )
            if current_execution_contract != registered_execution_contract:
                raise IsolatedToolPreDispatchFailure("registered_execution_contract_mismatch")
            if on_invoke is not None:
                on_invoke()
            async with model_data_access():
                with phase_scope("execution"):
                    return await execute_process_isolated_tool(
                        tool=tool,
                        context=ctx,
                        arguments=arguments,
                        registered_schema=registered_schema,
                        redactor=_active_redactor(redactor),
                    )

        if timer_seconds is None:
            raw_result = await invoke_registered_tool()
        elif timeout_seconds is None:
            # Only the run's time bounds this call. Without a tool timeout the
            # tool runs in the run's own task, so keep it there and cancel that
            # task at the cut instead of moving the tool into a child task.
            # Requests a durable shield consumes come back as a reported count
            # (callers_consumed). A tool that calls uncancel() on its own task
            # can still hide a caller's request, as it can without a timer.
            timer = _ToolTimeoutOwner(timer_seconds, same_task=True)
            try:
                raw_result = await invoke_registered_tool()
            finally:
                timer.consume_request()
                await timer.absorb_stale_cancellation()
        else:

            async def invoke_tool() -> ToolResult:
                return await invoke_registered_tool()

            operation_task = asyncio.create_task(
                invoke_tool(),
                name="cayu-tool-execution",
            )
            timer = _ToolTimeoutOwner(timer_seconds)
            try:
                # Keep the opaque tool/runner task separate from the deadline
                # owner. Extension code may normalize its own cancellation,
                # but it cannot forge or erase the caller task's cancellation
                # count used to distinguish the deadline from caller control.
                raw_result = await operation_task
            finally:
                timer.consume_request()
                await timer.absorb_stale_cancellation()
    except asyncio.CancelledError as exc:
        if timer is None:
            raise
        if timer.external_request_count() > 0:
            raise timer.caller_cancellation(exc) from _isolated_cancellation_cause(tool, exc)
        if not timer.cancellation_request_count():
            raise
        # A runner boundary may replace the delivered cancellation while
        # retaining the task's cancellation request. The timeout owner, not
        # the replacement exception's arguments, remains authoritative when
        # no separate caller request exists.
        ctx._discard_policy_denials_for(tool)
        cleanup_failure = exception_cause(exc)
        if type(tool) is ProcessIsolatedTool and isinstance(
            cleanup_failure,
            IsolatedToolCleanupUnproven,
        ):
            return _isolated_failure_outcome(
                terminal_outcome="tool_execution_timeout",
                effect=effect,
                message="Isolated tool process cleanup could not be proven.",
                failure_code="process_cleanup_unproven",
                cleanup_failure_code=cleanup_failure.code,
                redactor=_active_redactor(redactor),
                timeout_controls=_timeout_stop_controls(
                    timeout_seconds=timer_seconds,
                    run_time_limited=run_time_limited,
                ),
            )
        if type(tool) is ProcessIsolatedTool and isinstance(
            cleanup_failure,
            IsolatedToolFailure,
        ):
            return _isolated_failure_outcome(
                terminal_outcome="tool_execution_timeout",
                effect=effect,
                message="Isolated tool timed out and reported a secondary process failure.",
                failure_code="hard_process_deadline_exceeded",
                cleanup_failure_code=cleanup_failure.code,
                redactor=_active_redactor(redactor),
                timeout_controls=_timeout_stop_controls(
                    timeout_seconds=timer_seconds,
                    run_time_limited=run_time_limited,
                ),
            )
        return _tool_timeout_outcome(
            tool=tool,
            effect=effect,
            redactor=_active_redactor(redactor),
            timeout_seconds=timer_seconds,
            run_time_limited=run_time_limited,
            runner_stopped=_runner_confirmed_stop(tool, exc),
        )
    except IsolatedToolPreDispatchFailure as exc:
        ctx._discard_policy_denials_for(tool)
        error_kind = (
            "invalid_arguments"
            if exc.code.startswith("argument") or exc.code.startswith("request_invalid")
            else "tool_unavailable"
        )
        isolated_controls = {
            "isolated_tool_failure_code": exc.code,
            "tool_execution_boundary": "posix_process",
            "tool_timeout_strength": "hard_process_deadline",
        }
        return _execution_outcome(
            ToolResult(
                content="Isolated tool execution was rejected before child dispatch.",
                structured={
                    "error": error_kind,
                    **isolated_controls,
                },
                is_error=True,
            ),
            isolated_controls,
        )
    except IsolatedToolSettlementFailure as exc:
        ctx._discard_policy_denials_for(tool)
        terminal_outcome = {
            "timeout": "tool_execution_timeout",
            "invalid_output": "invalid_tool_output",
            "execution_error": "tool_execution_error",
        }[exc.primary_kind]
        return _isolated_failure_outcome(
            terminal_outcome=terminal_outcome,
            effect=effect,
            message="Isolated tool process cleanup could not be proven.",
            failure_code=exc.code,
            cleanup_failure_code=exc.cleanup_code,
            redactor=_active_redactor(redactor),
            timeout_controls=(
                _timeout_stop_controls(
                    timeout_seconds=tool.limits.deadline_seconds,
                    run_time_limited=False,
                )
                if exc.primary_kind == "timeout" and type(tool) is ProcessIsolatedTool
                else None
            ),
        )
    except IsolatedToolCleanupUnproven as exc:
        ctx._discard_policy_denials_for(tool)
        return _isolated_failure_outcome(
            terminal_outcome="tool_execution_error",
            effect=effect,
            message="Isolated tool process cleanup could not be proven.",
            failure_code="process_cleanup_unproven",
            cleanup_failure_code=exc.code,
            redactor=_active_redactor(redactor),
        )
    except IsolatedToolDeadlineExceeded:
        ctx._discard_policy_denials_for(tool)
        return _isolated_failure_outcome(
            terminal_outcome="tool_execution_timeout",
            effect=effect,
            message="Isolated tool exceeded its hard process deadline.",
            failure_code="hard_process_deadline_exceeded",
            redactor=_active_redactor(redactor),
            timeout_controls=(
                _timeout_stop_controls(
                    timeout_seconds=tool.limits.deadline_seconds,
                    run_time_limited=False,
                )
                if type(tool) is ProcessIsolatedTool
                else None
            ),
        )
    except IsolatedToolInvalidOutput as exc:
        ctx._discard_policy_denials_for(tool)
        return _isolated_failure_outcome(
            terminal_outcome="invalid_tool_output",
            effect=effect,
            message="Isolated tool returned an invalid bounded result.",
            failure_code=exc.code,
            redactor=_active_redactor(redactor),
        )
    except IsolatedToolFailure as exc:
        ctx._discard_policy_denials_for(tool)
        active_redactor = _active_redactor(redactor)
        return _isolated_failure_outcome(
            terminal_outcome="tool_execution_error",
            effect=effect,
            message=_isolated_failure_message(exc, active_redactor),
            failure_code=exc.code,
            redactor=active_redactor,
        )
    except TimeoutError as exc:
        if isinstance(exc, ExecutionDeadlineExceeded) and current_execution_deadline().expired:
            # The run's boundary owns cancellation of the whole invocation.
            # A tighter scope owned by the tool has already restored that
            # parent boundary and must retain its normal tool diagnostic.
            raise
        ctx._discard_policy_denials_for(tool)
        if timer is not None and timer.expired():
            return _tool_timeout_outcome(
                tool=tool,
                effect=effect,
                redactor=_active_redactor(redactor),
                timeout_seconds=timer_seconds,
                run_time_limited=run_time_limited,
            )
        active_redactor = _active_redactor(redactor)
        diagnostic = tool_results.exception_diagnostic(
            exc,
            empty_message="tool execution failed",
            nonportable_message="Tool execution failed with a non-portable diagnostic.",
            redactor=active_redactor.with_python_repr_forms(),
        )
        result, controls = tool_results.terminal_failure_result(
            terminal_outcome="tool_execution_error",
            effect=effect,
            message=diagnostic.message,
            diagnostic=diagnostic,
            redactor=active_redactor,
        )
        return _exception_outcome(result, controls, exception=exc)
    except BaseExceptionGroup as exc:
        ctx._discard_policy_denials_for(tool)
        if exception_tree_contains(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
            raise
        if timer is not None and timer.expired():
            if timer.external_request_count() > 0:
                grouped_failure = sanitize_runner_failure_group(
                    exc,
                    caller_cancelled=True,
                )
            else:
                return _tool_timeout_outcome(
                    tool=tool,
                    effect=effect,
                    redactor=_active_redactor(redactor),
                    timeout_seconds=timer_seconds,
                    run_time_limited=run_time_limited,
                )
        elif isinstance(exc, Exception):
            active_redactor = _active_redactor(redactor)
            result, controls = tool_results.terminal_failure_result(
                terminal_outcome="tool_execution_error",
                effect=effect,
                message="Tool execution reported multiple failures.",
                redactor=active_redactor,
            )
            return _exception_outcome(result, controls, exception=exc)
        else:
            current_cancellation = is_current_runner_cancellation_group(exc) or (
                current_task is not None and current_task.cancelling() > cancellation_baseline
            )
            if not current_cancellation:
                active_redactor = _active_redactor(redactor)
                result, controls = tool_results.terminal_failure_result(
                    terminal_outcome="tool_execution_error",
                    effect=effect,
                    message="Tool execution reported multiple failures.",
                    redactor=active_redactor,
                )
                return _exception_outcome(result, controls, exception=exc)
            grouped_failure = sanitize_runner_failure_group(
                exc,
                caller_cancelled=True,
            )
    except (RunnerExecutionError, RunnerUnavailableError) as exc:
        ctx._discard_policy_denials_for(tool)
        active_redactor = _active_redactor(redactor)
        result, controls = _runner_failure_result(
            exc,
            effect=effect,
            redactor=active_redactor,
        )
        return _exception_outcome(result, controls, exception=exc)
    except Exception as exc:
        # Only this invocation's runtime callback proves that Tool.run was
        # never entered. Identical tool-authored errors remain ordinary tool
        # failures, ambiguous for external effects.
        if type(exc) is ToolDispatchAdmissionRefusal and exc.owner is dispatch_owner:
            raise
        committed_cancellation = durable_subagent_committed_cancellation_outcome(exc)
        unsettled_cancellation = durable_subagent_unsettled_cancellation_outcome(exc)
        if committed_cancellation is not None:
            (
                committed_result,
                cancellation,
                subsequent_cancellation,
                cancellation_requests_consumed,
            ) = committed_cancellation
            if timer is not None:
                # In a child task the durable settlement consumed only that
                # child's requests. Caller authority remains pending on this
                # wrapper task and must not be restored twice, whether
                # settlement finishes before or after the deadline. In the
                # timer's own task, the caller's consumed requests are restored.
                callers_consumed = timer.callers_consumed(cancellation_requests_consumed)
                if timer.external_request_count() > 0 or callers_consumed > 0:
                    restore_task_cancellation_requests(callers_consumed, cancellation=cancellation)
                    caller_cancellation = _caller_cancellation_after_tool_timeout(
                        cancellation,
                        subsequent_cancellation,
                        timer=timer,
                    )
                    raise caller_cancellation from None
                if timer.expired():
                    raw_result = committed_result
                else:
                    restore_task_cancellation_requests(
                        cancellation_requests_consumed,
                        cancellation=cancellation,
                    )
                    raise cancellation from None
            else:
                restore_task_cancellation_requests(
                    cancellation_requests_consumed,
                    cancellation=cancellation,
                )
                raise cancellation from None
        elif unsettled_cancellation is not None:
            (
                unsettled,
                cancellation,
                subsequent_cancellation,
                cancellation_requests_consumed,
            ) = unsettled_cancellation
            if timer is not None:
                # Preserve caller requests already pending on the wrapper;
                # child settlement counts are evidence for signal selection,
                # not requests that should be replayed into this task, whether
                # settlement finishes before or after the deadline. In the
                # timer's own task, the caller's consumed requests are restored.
                callers_consumed = timer.callers_consumed(cancellation_requests_consumed)
                if timer.external_request_count() > 0 or callers_consumed > 0:
                    restore_task_cancellation_requests(callers_consumed, cancellation=cancellation)
                    caller_cancellation = _caller_cancellation_after_tool_timeout(
                        cancellation,
                        subsequent_cancellation,
                        timer=timer,
                    )
                    raise caller_cancellation from unsettled
                if timer.expired():
                    raise unsettled from None
                restore_task_cancellation_requests(
                    cancellation_requests_consumed,
                    cancellation=cancellation,
                )
                raise cancellation from unsettled
            else:
                restore_task_cancellation_requests(
                    cancellation_requests_consumed,
                    cancellation=cancellation,
                )
                raise cancellation from unsettled
        elif is_durable_subagent_submission_unsettled(
            exc,
            parent_session_id=ctx.session_id,
            idempotency_key=ctx.idempotency_key,
        ):
            raise
        else:
            ctx._discard_policy_denials_for(tool)
            active_redactor = _active_redactor(redactor)
            diagnostic = tool_results.exception_diagnostic(
                exc,
                empty_message="tool execution failed",
                nonportable_message="Tool execution failed with a non-portable diagnostic.",
                redactor=active_redactor.with_python_repr_forms(),
            )
            result, controls = tool_results.terminal_failure_result(
                terminal_outcome="tool_execution_error",
                effect=effect,
                message=diagnostic.message,
                diagnostic=diagnostic,
                redactor=active_redactor,
            )
            return _exception_outcome(result, controls, exception=exc)

    if grouped_failure is not None:
        raise grouped_failure
    if type(raw_result) is not ToolResult:
        ctx._discard_policy_denials_for(tool)
        active_redactor = _active_redactor(redactor)
        result, controls = tool_results.terminal_failure_result(
            terminal_outcome="invalid_tool_output",
            effect=effect,
            message=(
                "Tool returned invalid result type: "
                f"{_safe_type_name(raw_result)}. Expected ToolResult."
            ),
            raw_evidence=tool_results.raw_tool_result_evidence(raw_result),
            redactor=active_redactor,
        )
        return _execution_outcome(result, controls)
    try:
        validated_result = tool_results.normalize_tool_result(
            tool_results.validate_tool_result(raw_result)
        )
    except Exception as exc:
        ctx._discard_policy_denials_for(tool)
        active_redactor = _active_redactor(redactor)
        diagnostic = tool_results.exception_diagnostic(
            exc,
            empty_message="tool result validation failed",
            nonportable_message="Tool returned a non-portable result after execution.",
            redactor=active_redactor,
        )
        result, controls = tool_results.terminal_failure_result(
            terminal_outcome="invalid_tool_output",
            effect=effect,
            message=diagnostic.message,
            raw_evidence=tool_results.raw_tool_result_evidence(raw_result),
            diagnostic=diagnostic,
            redactor=active_redactor,
        )
        return _execution_outcome(result, controls)
    return _execution_outcome(validated_result)


def _runner_failure_result(
    error: RunnerExecutionError | RunnerUnavailableError,
    *,
    effect: ToolEffect,
    redactor: SecretRedactor,
) -> tuple[ToolResult, dict[str, Any]]:
    """Preserve only the runner boundary's fixed typed failure evidence."""

    if isinstance(error, RunnerUnavailableError):
        source = _base_exception_namespace_value(error, "diagnostic")
        if type(source) is not dict:
            source = {}
        source = cast("dict[str, Any]", source)
        adapter = source.get("adapter")
        diagnostic = {
            "type": "cayu.runner_unavailable.v1",
            "adapter": trusted_runner_adapter_name(adapter),
            "status": "unavailable",
            # A tool gets the runner's own failure already renamed; a workspace's comes as it is.
            "error_type": trusted_runner_error_type_name(source.get("error_type"))
            or trusted_runner_exception_type_name(error),
        }
        if reason := trusted_runner_unavailable_reason(source.get("reason")):
            diagnostic["reason"] = reason
        error_code = "runner_unavailable"
    else:
        diagnostic = copy_durable_json_object(
            error.diagnostic,
            "runner_failure_diagnostic",
        )
        error_code = "runner_execution_failed"
    result, controls = tool_results.terminal_failure_result(
        terminal_outcome="tool_execution_error",
        effect=effect,
        message=_runner_failure_message(error, redactor),
        redactor=redactor,
    )
    structured = dict(result.structured or {})
    structured.update(
        {
            "error": error_code,
            "diagnostic": diagnostic,
        }
    )
    return (
        ToolResult(
            content=result.content,
            structured=structured,
            artifacts=[diagnostic],
            is_error=result.is_error,
        ),
        controls,
    )


def _base_exception_namespace_value(error: BaseException, name: str) -> object:
    try:
        namespace = BaseException.__dict__["__dict__"].__get__(error, BaseException)
    except BaseException:
        return None
    return dict.get(namespace, name) if type(namespace) is dict else None


_ISOLATED_MESSAGE_BYTES = 2048
_ISOLATED_STDERR_TAIL_BYTES = 1536


def _isolated_failure_message(error: IsolatedToolFailure, redactor: SecretRedactor) -> str:
    """Fixed headline plus the child's exception and stderr tail, redacted first."""

    message, stderr_tail = isolated_failure_text(error)
    # The child's text quotes fields with repr, so escaped secrets match too.
    source_redactor = redactor.with_python_repr_forms()
    parts = ["Isolated tool process execution failed."]
    if message is not None:
        # Redact the child's original text, then make it displayable; the
        # bounded redaction also catches a secret the flattening formed.
        displayable = _displayable_text(source_redactor.redact_text(message)).strip()
        bounded, _truncated = redactor.redact_text_bounded_with_marker(
            displayable, max_bytes=_ISOLATED_MESSAGE_BYTES, truncation_marker="...[truncated]"
        )
        if bounded:
            parts.append(bounded)
    if stderr_tail is not None:
        # The child sends a window far larger than this tail and the whole window
        # is redacted before slicing. A full window may start inside a secret,
        # so its head is dropped by position before anything is shown.
        redacted_window = (
            source_redactor.redact_cut_text(stderr_tail, cut_head=True)
            if len(stderr_tail) >= ISOLATED_TOOL_STDERR_WINDOW_CHARS
            else source_redactor.redact_text(stderr_tail)
        )
        displayable = _displayable_text(redacted_window)
        redacted = redactor.redact_text(displayable).encode("utf-8")
        tail = redacted[-_ISOLATED_STDERR_TAIL_BYTES:].decode("utf-8", "ignore").strip()
        if tail:
            prefix = "..." if len(redacted) > _ISOLATED_STDERR_TAIL_BYTES else ""
            parts.append(f"stderr: {prefix}{tail}")
    return "\n".join(parts)


def _runner_failure_message(
    error: RunnerExecutionError | RunnerUnavailableError, redactor: SecretRedactor
) -> str:
    """Fixed headline plus the runner's own text, redacted before it is flattened.

    The caller redacts again and then bounds, which also catches a registered
    secret that flattening happened to form.
    """

    if isinstance(error, RunnerUnavailableError):
        return "Runner is unavailable."
    text = runner_error_text(error)
    if text is None:
        return "Runner command execution failed."
    # Builtin formatters quote fields with repr, so escaped secrets match too.
    printable = _flattened_text(redactor.with_python_repr_forms().redact_text(text))
    return (
        f"Runner command execution failed: {printable}"
        if printable
        else ("Runner command execution failed.")
    )


def _displayable_text(text: str) -> str:
    """Keep line breaks and tabs; turn other controls (CR, escapes) into spaces."""

    return "".join(c if c in "\n\t" or c.isprintable() else " " for c in text)


def _flattened_text(text: str) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def _active_redactor(redactor: Callable[[], SecretRedactor]) -> SecretRedactor:
    active = redactor()
    if not isinstance(active, SecretRedactor):
        raise TypeError("redactor must return a SecretRedactor.")
    return active


def _safe_tool_name(tool: Tool) -> str:
    try:
        name = tool.spec.name
    except Exception:
        return _safe_type_name(tool)
    return name if type(name) is str else _safe_type_name(tool)


def _safe_type_name(value: Any) -> str:
    try:
        name = type.__getattribute__(type(value), "__name__")
    except Exception:
        return "unknown"
    return name if type(name) is str and name.isidentifier() else "unknown"


def policy_denial_reason(policy_result: ToolPolicyResult) -> str:
    return policy_result.reason or "Tool call denied by policy."


def blocked_tool_result(policy_result: ToolPolicyResult, *, reason: str) -> ToolResult:
    return ToolResult(
        content=reason,
        structured={
            "decision": policy_result.decision.value,
            "reason": reason,
            "metadata": policy_result.metadata,
        },
        is_error=True,
    )


def context_metadata(
    *,
    request_metadata: dict[str, Any] | None = None,
    tool_call_id: str,
    approval_id: str | None,
    idempotency_key: str | None = None,
    tool_effect: ToolEffect | None = None,
    input_id: str | None = None,
) -> dict[str, Any]:
    metadata = copy_durable_metadata(request_metadata or {}, "request_metadata")
    metadata["tool_call_id"] = tool_call_id
    if idempotency_key is not None:
        metadata["idempotency_key"] = idempotency_key
    if tool_effect is not None:
        metadata["tool_effect"] = tool_effect.value
    if approval_id is not None:
        metadata["approval_id"] = approval_id
    if input_id is not None:
        metadata["input_id"] = input_id
    return metadata


def validate_tool_policy_result(result: ToolPolicyResult) -> ToolPolicyResult:
    if type(result) is not ToolPolicyResult:
        raise TypeError(
            "Tool policies must return ToolPolicyResult instances. "
            f"Received {type(result).__name__}."
        )
    return ToolPolicyResult(
        decision=result.decision,
        reason=result.reason,
        metadata=copy_durable_metadata(result.metadata, "metadata"),
        command_denial_code=result.command_denial_code,
        approval_expires_in_seconds=result.approval_expires_in_seconds,
        replay_after_worker_loss=result.replay_after_worker_loss,
    )


# Runtime-owned, content-free terminal field: the call ran with arguments a
# person changed, so its final result must begin with the notice.
APPROVED_ARGUMENTS_TERMINAL_FIELD = "approved_with_changes"
APPROVED_ARGUMENTS_NOTICE = (
    "A person changed this call's arguments before approving it; "
    "the call used their arguments, not the ones you proposed."
)


def approved_arguments_notice_content(content: str, *, redactor: Any = None) -> str:
    """Begin content with the runtime notice, once, in the redactor's projection.

    The notice is ordinary result content: it enters before redaction and is
    redacted like any other text, so a registered secret is never published
    even inside it. Producers call this only on content that does not carry the
    notice yet; publication recognizes an edited call by its terminal marker,
    never by this prefix.
    """

    notice = (
        APPROVED_ARGUMENTS_NOTICE
        if redactor is None
        else redactor.redact_text(APPROVED_ARGUMENTS_NOTICE)
    )
    if content.startswith(APPROVED_ARGUMENTS_NOTICE) or content.startswith(notice):
        return content
    return notice if not content else f"{notice}\n\n{content}"


def receipt_approved_arguments_notice_content(message: str, *, redactor: Any = None) -> str:
    """Begin a receipt message with the notice, even if it already starts with one.

    A receipt message is external evidence, so the runtime never infers from its
    text that the notice is already there. The terminal is always the notice
    followed by the whole message, which is the one shape
    ``content_carries_approved_arguments_notice`` accepts.
    """

    notice = (
        APPROVED_ARGUMENTS_NOTICE
        if redactor is None
        else redactor.redact_text(APPROVED_ARGUMENTS_NOTICE)
    )
    return notice if not message else f"{notice}\n\n{message}"


def _is_approved_arguments_notice_projection(text: str) -> bool:
    """Whether ``text`` is the notice, or the notice with registered secrets redacted."""

    if text == APPROVED_ARGUMENTS_NOTICE:
        return True
    fragments = text.split(REDACTED_SECRET)
    if len(fragments) < 2:
        return False
    position = 0
    for index, fragment in enumerate(fragments):
        if index == 0:
            if not APPROVED_ARGUMENTS_NOTICE.startswith(fragment):
                return False
            position = len(fragment)
            continue
        if index == len(fragments) - 1:
            return len(APPROVED_ARGUMENTS_NOTICE) - len(fragment) >= position and (
                APPROVED_ARGUMENTS_NOTICE.endswith(fragment)
            )
        found = APPROVED_ARGUMENTS_NOTICE.find(fragment, position + 1) if fragment else position
        if found < 0:
            return False
        position = found + len(fragment)
    return True


def content_carries_approved_arguments_notice(content: str, *, original: str) -> bool:
    """Whether ``content`` is ``original`` begun with the (possibly redacted) notice.

    Checks a published terminal against evidence that predates the notice,
    such as a validated receipt's message, without the publishing redactor.
    """

    if original:
        suffix = f"\n\n{original}"
        if not content.endswith(suffix):
            return False
        notice = content[: -len(suffix)]
    else:
        notice = content
    return _is_approved_arguments_notice_projection(notice)


def with_approved_arguments_notice(
    result: ToolResult, *, approved: bool, redactor: Any = None
) -> ToolResult:
    """Begin a result with the runtime notice that a person changed the call."""

    if not approved:
        return result
    content = approved_arguments_notice_content(result.content, redactor=redactor)
    return result if content == result.content else result.model_copy(update={"content": content})


def approved_arguments_notice_bytes(redactor: Any = None) -> int:
    """Encoded JSON bytes the (redacted) notice and its separator add to a result."""

    notice = (
        APPROVED_ARGUMENTS_NOTICE
        if redactor is None
        else redactor.redact_text(APPROVED_ARGUMENTS_NOTICE)
    )
    return max(
        len(json.dumps(f"{text}\n\n", ensure_ascii=False).encode()) - 2
        for text in (APPROVED_ARGUMENTS_NOTICE, notice)
    )


# Upper bound for reservations made before the publishing redactor is known:
# redaction could at worst replace every notice character with its marker.
APPROVED_ARGUMENTS_NOTICE_MAX_BYTES = (
    len(json.dumps(REDACTED_SECRET * len(APPROVED_ARGUMENTS_NOTICE) + "\n\n").encode()) - 2
)
