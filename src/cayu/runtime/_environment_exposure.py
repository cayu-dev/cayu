"""Process-local authority for one runtime-admitted environment exposure."""

from __future__ import annotations

import asyncio
import weakref
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, SupportsIndex

from cayu._task_wait import (
    await_shielded_task_outcome,
    bound_once_cancelled,
    restore_task_cancellation_requests,
)
from cayu.environments.admission import (
    _CAPABILITY_IDENTITY_ADAPTER,
    ExecutionAdmissionCandidate,
    ExecutionAdmissionDecision,
    ExecutionAdmissionError,
    ExecutionEnvironmentAuthority,
    _copy_execution_admission_candidate,
    _structured_execution_refusal,
    evaluate_execution_admission,
)
from cayu.environments.factory import (
    attach_environment_factory_cleanup_settlement_task,
    combine_environment_factory_cleanup_settlement_tasks,
    environment_factory_cleanup_settlement_tasks,
    register_environment_factory_cleanup_retry,
    retry_environment_factory_cleanup_settlement_task,
)
from cayu.events import Event, event_durable_sequence
from cayu.runners.base import RunnerExecutionAdmissionObserver
from cayu.runtime import _environment_operation_boundary as environment_operation_boundary
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.execution_profiles import (
        ExecutionProfileIdentity,
    )
    from cayu.runtime import _runtime_records as runtime_records
    from cayu.runtime._invocation_lifecycle import InvocationContext
    from cayu.sessions.records import Session


_ENVIRONMENT_EXPOSURE_AUTHORITY_TOKEN = object()
# Bounds only terminal cleanup's foreground wait, which leaves an unsettled
# owner retained for a later cleanup pass instead of failing anything.
_EXPOSURE_ADMISSION_SETTLEMENT_TIMEOUT_SECONDS = 1.0


class ExposureAdmissionSettlementPending(ExecutionAdmissionError):
    """Foreground waiting ended; the attached exact cleanup owner is still live."""


@dataclass(slots=True, repr=False)
class _EnvironmentExposureAdmission:
    """Mutable dispatch ownership and freshness for one authenticated exposure."""

    interaction_id: str | None
    decision: ExecutionAdmissionDecision
    renewal_lock: asyncio.Lock
    settlement_task: asyncio.Task[None] | None = None


@dataclass(frozen=True, slots=True, repr=False)
class _EnvironmentExposure:
    """Unserializable proof that one exact live environment crossed the lifecycle gate."""

    token: object
    session_id: str
    session_instance_id: str
    run_epoch: int
    registered_agent: Any
    execution_profile: Any
    candidate: str
    execution_environment_authority: ExecutionEnvironmentAuthority | None
    binding_generation_id: str
    environment: Any
    runner: Any
    observer: RunnerExecutionAdmissionObserver | None
    workspace: Any
    bound_workspace: Any
    binding: Any
    artifact_store: Any
    vault: Any
    proxy: Any
    knowledge_store: Any
    decision: ExecutionAdmissionDecision
    admission: _EnvironmentExposureAdmission

    def __repr__(self) -> str:
        return "_EnvironmentExposure(<authenticated>)"

    def __reduce_ex__(self, _protocol: SupportsIndex, /) -> str | tuple[Any, ...]:
        raise TypeError("Environment exposure authority has no serialization form.")


def expose_registered_environment(
    registered_environment: runtime_records.RegisteredEnvironment,
    *,
    session: Session,
    invocation_context: InvocationContext | None,
    registered_agent: runtime_records.RegisteredAgentState,
    execution_profile: ExecutionProfileIdentity | None,
    decision: ExecutionAdmissionDecision,
) -> runtime_records.RegisteredEnvironment:
    """Mint the only runtime-owned admitted/exposed form of a live environment."""

    from cayu.execution_profiles import (
        ExecutionProfileIdentity,
    )
    from cayu.runtime import _runtime_records as runtime_records
    from cayu.runtime._invocation_lifecycle import InvocationContext
    from cayu.sessions.records import Session

    if type(registered_environment) is not runtime_records.RegisteredEnvironment:
        raise TypeError("registered_environment must be a RegisteredEnvironment.")
    if type(session) is not Session:
        raise TypeError("session must be a Session.")
    if type(registered_agent) is not runtime_records.RegisteredAgentState:
        raise TypeError("registered_agent must be a RegisteredAgentState.")
    if execution_profile is not None and type(execution_profile) is not ExecutionProfileIdentity:
        raise TypeError("execution_profile must be an ExecutionProfileIdentity or None.")
    if type(decision) is not ExecutionAdmissionDecision or decision.status != "admitted":
        raise TypeError("Environment exposure requires an admitted execution decision.")
    if registered_environment.environment_exposure is not None:
        raise RuntimeError("Environment exposure authority was already minted.")
    if registered_environment.execution_candidate != decision.candidate:
        raise RuntimeError("Environment exposure decision changed the selected candidate.")

    interaction_id = None
    if invocation_context is not None:
        if type(invocation_context) is not InvocationContext:
            raise TypeError("invocation_context must be an InvocationContext or None.")
        if (
            invocation_context.binding.session_id != session.id
            or invocation_context.binding.session_instance_id != session.instance_id
            or invocation_context.binding.run_epoch != session.run_epoch
            or invocation_context.registered_agent is not registered_agent
            or invocation_context.profile is not execution_profile
        ):
            raise RuntimeError("Environment exposure lost frozen invocation authority.")
        interaction_id = invocation_context.binding.interaction_id

    environment = registered_environment.environment
    observer = registered_environment.execution_admission_observer
    if environment.runner is not None and (
        not isinstance(observer, RunnerExecutionAdmissionObserver)
        or observer.runner is not environment.runner
        or observer.requirements != decision.requirements
    ):
        raise RuntimeError("Environment exposure lost its exact admission observer.")
    exposure = _EnvironmentExposure(
        token=_ENVIRONMENT_EXPOSURE_AUTHORITY_TOKEN,
        session_id=session.id,
        session_instance_id=session.instance_id,
        run_epoch=session.run_epoch,
        registered_agent=registered_agent,
        execution_profile=execution_profile,
        candidate=decision.candidate,
        execution_environment_authority=(registered_environment.execution_environment_authority),
        binding_generation_id=registered_environment.binding_generation_id,
        environment=environment,
        runner=environment.runner,
        observer=registered_environment.execution_admission_observer,
        workspace=environment.workspace,
        bound_workspace=registered_environment.bound_workspace,
        binding=environment.binding,
        artifact_store=environment.artifact_store,
        vault=environment.vault,
        proxy=environment.proxy,
        knowledge_store=environment.knowledge_store,
        decision=decision,
        admission=_EnvironmentExposureAdmission(
            interaction_id=interaction_id,
            decision=decision,
            renewal_lock=asyncio.Lock(),
        ),
    )
    return replace(registered_environment, environment_exposure=exposure)


def _environment_exposure(
    registered_environment: runtime_records.RegisteredEnvironment | None,
    *,
    session: Session,
    invocation_context: InvocationContext,
    registered_agent: runtime_records.RegisteredAgentState,
    execution_profile: ExecutionProfileIdentity,
) -> _EnvironmentExposure | None:
    """Return the exact lifecycle-minted authority after structural validation."""

    from cayu.execution_profiles import (
        ExecutionProfileIdentity,
    )
    from cayu.runtime import _runtime_records as runtime_records
    from cayu.runtime._invocation_lifecycle import InvocationContext
    from cayu.sessions.records import Session

    if registered_environment is None:
        if invocation_context.registered_environment is not None:
            raise RuntimeError("Environment-free dispatch conflicts with invocation authority.")
        return None
    if type(registered_environment) is not runtime_records.RegisteredEnvironment:
        raise TypeError("registered_environment must be a RegisteredEnvironment or None.")
    if type(session) is not Session:
        raise TypeError("session must be a Session.")
    if type(invocation_context) is not InvocationContext:
        raise TypeError("invocation_context must be an InvocationContext.")
    if type(registered_agent) is not runtime_records.RegisteredAgentState:
        raise TypeError("registered_agent must be a RegisteredAgentState.")
    if type(execution_profile) is not ExecutionProfileIdentity:
        raise TypeError("execution_profile must be an ExecutionProfileIdentity.")

    exposure = registered_environment.environment_exposure
    environment = registered_environment.environment
    if (
        type(exposure) is not _EnvironmentExposure
        or exposure.token is not _ENVIRONMENT_EXPOSURE_AUTHORITY_TOKEN
        or invocation_context.registered_environment is not registered_environment
        or invocation_context.registered_agent is not registered_agent
        or invocation_context.profile is not execution_profile
        or exposure.session_id != session.id
        or exposure.session_instance_id != session.instance_id
        or exposure.run_epoch != session.run_epoch
        or exposure.registered_agent is not registered_agent
        or exposure.execution_profile is not execution_profile
        or exposure.candidate != registered_environment.execution_candidate
        or exposure.execution_environment_authority
        is not registered_environment.execution_environment_authority
        or exposure.binding_generation_id != registered_environment.binding_generation_id
        or exposure.environment is not environment
        or exposure.runner is not environment.runner
        or exposure.observer is not registered_environment.execution_admission_observer
        or (
            environment.runner is not None
            and not isinstance(exposure.observer, RunnerExecutionAdmissionObserver)
        )
        or (
            exposure.observer is not None
            and (
                exposure.observer.runner is not environment.runner
                or exposure.observer.requirements != exposure.decision.requirements
            )
        )
        or exposure.workspace is not environment.workspace
        or exposure.bound_workspace is not registered_environment.bound_workspace
        or exposure.binding is not environment.binding
        or exposure.artifact_store is not environment.artifact_store
        or exposure.vault is not environment.vault
        or exposure.proxy is not environment.proxy
        or exposure.knowledge_store is not environment.knowledge_store
        or exposure.decision.status != "admitted"
        or exposure.decision.candidate != exposure.candidate
        or type(exposure.admission) is not _EnvironmentExposureAdmission
        or exposure.admission.interaction_id != invocation_context.binding.interaction_id
        or type(exposure.admission.renewal_lock) is not asyncio.Lock
        or type(exposure.admission.decision) is not ExecutionAdmissionDecision
        or (
            exposure.admission.settlement_task is not None
            and not isinstance(exposure.admission.settlement_task, asyncio.Task)
        )
        or exposure.admission.decision.status != "admitted"
        or exposure.admission.decision.candidate != exposure.candidate
        or exposure.admission.decision.requirements != exposure.decision.requirements
        or _admission_identity(exposure.admission.decision)
        != _admission_identity(exposure.decision)
    ):
        raise RuntimeError(
            "Environment execution requires the exact runtime-admitted exposure authority."
        )
    return exposure


def transfer_queued_environment_exposure(
    *,
    session: Session,
    predecessor: InvocationContext,
    successor: InvocationContext,
) -> None:
    """Move dispatch ownership after an authenticated same-epoch queued handoff.

    Retain the exact environment and admission state, including evidence age and
    outstanding settlement. The predecessor can no longer authorize dispatch.
    """

    if (
        replace(predecessor.binding, interaction_id=successor.binding.interaction_id)
        != successor.binding
        or predecessor.binding.interaction_id == successor.binding.interaction_id
        or predecessor.profile is not successor.profile
        or predecessor.registered_agent is not successor.registered_agent
        or predecessor.registered_environment is not successor.registered_environment
    ):
        raise RuntimeError("Queued environment exposure lost its exact invocation successor.")
    exposure = _environment_exposure(
        predecessor.registered_environment,
        session=session,
        invocation_context=predecessor,
        registered_agent=predecessor.registered_agent,
        execution_profile=predecessor.profile,
    )
    if exposure is not None:
        exposure.admission.interaction_id = successor.binding.interaction_id


def _admission_identity(
    decision: ExecutionAdmissionDecision,
) -> tuple[str | None, str | None, str | None, str | None]:
    evidence = decision.evidence
    if evidence is None:
        return (decision.evidence_schema, None, None, None)
    return (
        evidence.schema_version,
        evidence.environment_fingerprint,
        evidence.image_fingerprint,
        evidence.toolchain_profile_fingerprint,
    )


def _evaluate_exposure_decision(
    exposure: _EnvironmentExposure,
) -> ExecutionAdmissionDecision:
    return evaluate_execution_admission(
        candidate=exposure.candidate,
        requirements=exposure.admission.decision.requirements,
        evidence=exposure.admission.decision.evidence,
        stage="pre_exposure",
    )


def require_environment_exposed(
    registered_environment: runtime_records.RegisteredEnvironment | None,
    *,
    session: Session,
    invocation_context: InvocationContext,
    registered_agent: runtime_records.RegisteredAgentState,
    execution_profile: ExecutionProfileIdentity,
) -> None:
    """Fail closed unless the caller owns lifecycle-minted exposure authority."""

    _environment_exposure(
        registered_environment,
        session=session,
        invocation_context=invocation_context,
        registered_agent=registered_agent,
        execution_profile=execution_profile,
    )


def _retain_exposure_admission_settlement(
    exposure: _EnvironmentExposure,
    settlement_tasks: tuple[asyncio.Task[None], ...],
) -> None:
    """Keep opaque renewal ownership reachable by later terminal cleanup."""

    existing = exposure.admission.settlement_task
    tasks = settlement_tasks if existing is None else (existing, *settlement_tasks)
    settlement = combine_environment_factory_cleanup_settlement_tasks(
        tasks,
        task_name="cayu-environment-admission-renewal-settlement",
        failure_message="Environment admission renewal settlement failed.",
    )
    if settlement is not None:
        exposure.admission.settlement_task = settlement


@dataclass(frozen=True, slots=True)
class _RunnerLoss:
    """Why a terminal runner is gone, from content-free runner and runtime facts."""

    cause_code: str
    event_id: str | None = None
    event_seq: int | None = None


@dataclass(frozen=True, slots=True)
class _RunnerAdmissionSnapshot:
    candidate: ExecutionAdmissionCandidate | None
    candidate_supplied: bool
    authority: object | None
    authority_failed: bool
    settlement_tasks: tuple[asyncio.Task[None], ...]
    terminal_runner_state: Literal["closed", "poisoned"] | None = None
    runner_loss: _RunnerLoss | None = None


# The runtime event after which each runner was first seen closed or poisoned.
# Process-local and keyed weakly, like the runner it describes.
_RUNNER_TERMINAL_EVENTS: weakref.WeakKeyDictionary[Any, tuple[str, int | None]] = (
    weakref.WeakKeyDictionary()
)


def _terminal_runner_state(runner: Any) -> Literal["closed", "poisoned"] | None:
    """Return a runner state from which no later probe or command can succeed."""

    if runner is None:
        return None
    try:
        state = runner.lifecycle_state
    except Exception:
        # Unreadable state grants nothing; the evidence checks still decide.
        return None
    if state == "closed":
        return "closed"
    if state == "poisoned":
        return "poisoned"
    return None


def runner_is_terminal(runner: Any) -> bool:
    """Whether no later probe or command on this runner can succeed."""

    return _terminal_runner_state(runner) is not None


def record_runner_terminal_event(runner: Any, event: Event) -> None:
    """Remember the first runtime event after which ``runner`` was terminal.

    Callers pass a persisted runner event only when the runner was usable when
    the invocation began and is closed or poisoned now.
    """

    if runner is None or not runner_is_terminal(runner):
        return
    try:
        if runner in _RUNNER_TERMINAL_EVENTS:
            return
        _RUNNER_TERMINAL_EVENTS[runner] = (event.id, event_durable_sequence(event))
    except TypeError:
        # A runner that cannot be weakly referenced keeps no event reference.
        return


def _runner_loss(runner: Any) -> _RunnerLoss | None:
    """Read a terminal runner's classified loss reason and closing event."""

    try:
        cause_code = runner.loss_reason
    except Exception:
        return None
    if type(cause_code) is not str:
        return None
    try:
        cause_code = _CAPABILITY_IDENTITY_ADAPTER.validate_python(cause_code)
    except ValueError:
        return None
    try:
        reference = _RUNNER_TERMINAL_EVENTS.get(runner)
    except TypeError:
        reference = None
    event_id, event_seq = reference or (None, None)
    return _RunnerLoss(cause_code=cause_code, event_id=event_id, event_seq=event_seq)


async def _runner_admission_snapshot(
    exposure: _EnvironmentExposure,
    *,
    redactor: SecretRedactor,
) -> _RunnerAdmissionSnapshot:
    runner = exposure.runner

    async def snapshot() -> _RunnerAdmissionSnapshot:
        # Retained evidence can outlive its runner, for example after timeout
        # cleanup removed the sandbox. It must not admit dispatch while fresh,
        # and renewal cannot re-probe it once expired, so refuse with the
        # runner's state instead of a misleading evidence-age code.
        terminal_runner_state = _terminal_runner_state(runner)
        if terminal_runner_state is not None:
            return _RunnerAdmissionSnapshot(
                candidate=None,
                candidate_supplied=False,
                authority=None,
                authority_failed=False,
                settlement_tasks=(),
                terminal_runner_state=terminal_runner_state,
                runner_loss=_runner_loss(runner),
            )
        candidate: ExecutionAdmissionCandidate | None = None
        candidate_supplied = False
        authority: object | None = None
        authority_failed = False
        settlement_tasks: tuple[asyncio.Task[None], ...] = ()
        try:
            if exposure.observer is None:
                raise RuntimeError("Admission snapshot lost its observer.")
            supplied = exposure.observer.snapshot()
        except Exception as error:
            settlement_tasks = environment_factory_cleanup_settlement_tasks(error)
            del error
        else:
            candidate_supplied = supplied is not None
            candidate = _copy_execution_admission_candidate(supplied)
            del supplied
        if exposure.execution_environment_authority is not None:
            try:
                authority = runner.execution_environment_authority()
            except Exception as error:
                authority_failed = True
                settlement_tasks = (
                    *settlement_tasks,
                    *environment_factory_cleanup_settlement_tasks(error),
                )
                del error
        return _RunnerAdmissionSnapshot(
            candidate=candidate,
            candidate_supplied=candidate_supplied,
            authority=authority,
            authority_failed=authority_failed,
            settlement_tasks=settlement_tasks,
        )

    try:
        return await environment_operation_boundary.await_environment_operation(
            snapshot,
            operation_name="Environment admission evidence snapshot",
            redactor=redactor,
        )
    except BaseException as error:
        settlement_tasks = environment_factory_cleanup_settlement_tasks(error)
        if not isinstance(error, Exception):
            _retain_exposure_admission_settlement(exposure, settlement_tasks)
            raise
        del error
        return _RunnerAdmissionSnapshot(
            candidate=None,
            candidate_supplied=False,
            authority=None,
            authority_failed=exposure.execution_environment_authority is not None,
            settlement_tasks=settlement_tasks,
        )


def _snapshot_decision(
    exposure: _EnvironmentExposure,
    snapshot: _RunnerAdmissionSnapshot,
) -> ExecutionAdmissionDecision:
    if snapshot.terminal_runner_state is not None:
        loss = snapshot.runner_loss
        if loss is not None:
            # The execution resource itself is gone (container removed or
            # missing, daemon unreachable, lease lost), not a policy refusal.
            return _structured_execution_refusal(
                candidate=exposure.candidate,
                requirements=exposure.decision.requirements,
                evidence=None,
                code="missing_final_evidence",
                reason_code="runner_lost",
                cause_code=loss.cause_code,
                cause_event_id=loss.event_id,
                cause_event_seq=loss.event_seq,
            )
        return _structured_execution_refusal(
            candidate=exposure.candidate,
            requirements=exposure.decision.requirements,
            evidence=None,
            code="missing_final_evidence",
            reason_code=f"runner_{snapshot.terminal_runner_state}",
        )
    candidate = snapshot.candidate
    if candidate is None:
        return _structured_execution_refusal(
            candidate=exposure.candidate,
            requirements=exposure.decision.requirements,
            evidence=None,
            code=(
                "malformed_evidence" if snapshot.candidate_supplied else "missing_final_evidence"
            ),
        )
    if candidate.candidate != exposure.candidate:
        return _structured_execution_refusal(
            candidate=exposure.candidate,
            requirements=exposure.decision.requirements,
            evidence=candidate.evidence,
            code="evidence_candidate_mismatch",
        )
    if snapshot.authority_failed or (
        exposure.execution_environment_authority is not None
        and snapshot.authority is not exposure.execution_environment_authority
    ):
        return _structured_execution_refusal(
            candidate=exposure.candidate,
            requirements=exposure.decision.requirements,
            evidence=candidate.evidence,
            code="environment_authority_mismatch",
        )
    decision = evaluate_execution_admission(
        candidate=exposure.candidate,
        requirements=exposure.decision.requirements,
        evidence=candidate.evidence,
        stage="pre_exposure",
    )
    if _admission_identity(decision) != _admission_identity(exposure.decision):
        return _structured_execution_refusal(
            candidate=exposure.candidate,
            requirements=exposure.decision.requirements,
            evidence=candidate.evidence,
            code="environment_authority_mismatch",
        )
    return decision


def _refusals_allow_renewal(decision: ExecutionAdmissionDecision) -> bool:
    if decision.status != "refused" or not decision.refusals:
        return False
    # Base requirements are conjunctive. A tool clause, however, can become
    # satisfied by renewing any one stale alternative even when its siblings
    # are unavailable. Renewal is only permission to collect new evidence;
    # the complete decision and exact identity are checked again afterwards.
    clauses: dict[tuple[str, str], bool] = {}
    for refusal in decision.refusals:
        if refusal.tool_name is None or refusal.requirement_name is None:
            if refusal.code != "stale_evidence":
                return False
            continue
        key = (refusal.tool_name, refusal.requirement_name)
        clauses[key] = clauses.get(key, False) or refusal.code == "stale_evidence"
    return all(clauses.values())


async def _await_exposure_admission_settlement(exposure: _EnvironmentExposure) -> None:
    # No deadline of its own: dispatch cannot proceed until this exact owner
    # settles, so a fixed wait would only fail the session while the runner is
    # slow. The caller's cancellation (interruption, the run's execution
    # deadline, shutdown) ends the wait at once and retains the owner, also when
    # the task consumed that cancellation before this wait began.
    task = exposure.admission.settlement_task
    if task is None:
        return
    if task.done():
        try:
            task.result()
        except BaseException:
            replacement = retry_environment_factory_cleanup_settlement_task(task)
            if replacement is task:
                raise RuntimeError(
                    "Environment admission renewal settlement remains unproven."
                ) from None
            exposure.admission.settlement_task = replacement
            task = replacement
        else:
            exposure.admission.settlement_task = None
            return
    outcome = await await_shielded_task_outcome(
        task, timeout_s=bound_once_cancelled(0.0), timeout_after_cancellation_s=0
    )
    cancellation = outcome.cancellation or outcome.subsequent_cancellation
    if not outcome.timed_out and outcome.error is None:
        exposure.admission.settlement_task = None
    cleanup_failure = (
        None
        if outcome.error is None
        else RuntimeError("Environment admission renewal settlement remains unproven.")
    )
    if cancellation is not None:
        if exposure.admission.settlement_task is not None:
            attach_environment_factory_cleanup_settlement_task(cancellation, task)
        restore_task_cancellation_requests(
            outcome.cancellation_requests_consumed,
            cancellation=cancellation,
        )
        with suppress(asyncio.CancelledError):
            await asyncio.sleep(0)
        if cleanup_failure is not None:
            raise cancellation from cleanup_failure
        raise cancellation
    if outcome.timed_out:
        pending = ExposureAdmissionSettlementPending(
            _settlement_refusal(exposure, exposure.admission.decision)
        )
        attach_environment_factory_cleanup_settlement_task(pending, task)
        raise pending
    if cleanup_failure is not None:
        raise cleanup_failure from None


async def await_environment_exposure_settlement(
    registered_environment: runtime_records.RegisteredEnvironment | None,
) -> None:
    """Fence terminal cleanup behind any authenticated renewal handoff."""

    if registered_environment is None:
        return
    exposure = registered_environment.environment_exposure
    if (
        type(exposure) is not _EnvironmentExposure
        or exposure.token is not _ENVIRONMENT_EXPOSURE_AUTHORITY_TOKEN
        or type(exposure.admission) is not _EnvironmentExposureAdmission
    ):
        return
    if exposure.admission.settlement_task is None and not exposure.admission.renewal_lock.locked():
        return

    async def settle() -> None:
        async with exposure.admission.renewal_lock:
            await _await_exposure_admission_settlement(exposure)

    def start() -> asyncio.Task[None]:
        task = asyncio.create_task(settle(), name="cayu-exposure-terminal-settlement")
        register_environment_factory_cleanup_retry(task, start)
        return task

    # The owned task includes lock acquisition: a competing renewal must not
    # make terminal foreground cleanup unbounded or allow release to overtake it.
    task = start()
    outcome = await await_shielded_task_outcome(
        task,
        timeout_s=_EXPOSURE_ADMISSION_SETTLEMENT_TIMEOUT_SECONDS,
        timeout_after_cancellation_s=0,
    )
    cancellation = outcome.cancellation or outcome.subsequent_cancellation
    error = outcome.error
    if cancellation is not None:
        if outcome.timed_out or error is not None:
            attach_environment_factory_cleanup_settlement_task(cancellation, task)
        restore_task_cancellation_requests(
            outcome.cancellation_requests_consumed, cancellation=cancellation
        )
        with suppress(asyncio.CancelledError):
            await asyncio.sleep(0)
        if error is not None:
            raise cancellation from error
        raise cancellation
    if outcome.timed_out:
        pending = ExposureAdmissionSettlementPending(
            _settlement_refusal(exposure, exposure.admission.decision)
        )
        attach_environment_factory_cleanup_settlement_task(pending, task)
        raise pending
    if error is not None:
        attach_environment_factory_cleanup_settlement_task(error, task)
        raise error


def _settlement_refusal(
    exposure: _EnvironmentExposure,
    decision: ExecutionAdmissionDecision,
) -> ExecutionAdmissionDecision:
    if decision.status == "refused":
        return decision
    return _structured_execution_refusal(
        candidate=exposure.candidate,
        requirements=exposure.decision.requirements,
        evidence=decision.evidence,
        code="missing_final_evidence",
    )


async def _settle_dispatch_owners(
    exposure: _EnvironmentExposure,
    decision: ExecutionAdmissionDecision,
    settlement_tasks: tuple[asyncio.Task[None], ...],
) -> None:
    settlement = combine_environment_factory_cleanup_settlement_tasks(
        settlement_tasks,
        task_name="cayu-environment-admission-renewal-settlement",
        failure_message="Environment admission renewal settlement failed.",
    )
    if settlement is not None:
        exposure.admission.settlement_task = settlement
        try:
            await _await_exposure_admission_settlement(exposure)
        except asyncio.CancelledError:
            raise
        except Exception as settlement_error:
            error = ExecutionAdmissionError(_settlement_refusal(exposure, decision))
            attach_environment_factory_cleanup_settlement_task(error, settlement)
            raise error from settlement_error


async def _raise_dispatch_refusal(
    exposure: _EnvironmentExposure,
    decision: ExecutionAdmissionDecision,
    settlement_tasks: tuple[asyncio.Task[None], ...],
) -> None:
    await _settle_dispatch_owners(
        exposure,
        decision,
        settlement_tasks,
    )
    decision.require_admitted()
    raise AssertionError("A dispatch refusal unexpectedly evaluated as admitted.")


async def refresh_and_require_environment_exposed(
    registered_environment: runtime_records.RegisteredEnvironment | None,
    *,
    session: Session,
    invocation_context: InvocationContext,
    registered_agent: runtime_records.RegisteredAgentState,
    execution_profile: ExecutionProfileIdentity,
    redactor: SecretRedactor,
) -> None:
    """Check tool identity, renew stale evidence, then authorize exact dispatch."""

    if not isinstance(redactor, SecretRedactor):
        raise TypeError("redactor must be a SecretRedactor.")
    exposure = _environment_exposure(
        registered_environment,
        session=session,
        invocation_context=invocation_context,
        registered_agent=registered_agent,
        execution_profile=execution_profile,
    )
    if exposure is None:
        return
    decision = _evaluate_exposure_decision(exposure)
    if decision.status == "admitted" and not decision.requirements.tool_requirements:
        return
    if decision.status == "refused" and not _refusals_allow_renewal(decision):
        decision.require_admitted()

    async with exposure.admission.renewal_lock:
        exposure = _environment_exposure(
            registered_environment,
            session=session,
            invocation_context=invocation_context,
            registered_agent=registered_agent,
            execution_profile=execution_profile,
        )
        assert exposure is not None
        await _await_exposure_admission_settlement(exposure)
        decision = _evaluate_exposure_decision(exposure)
        if decision.status == "admitted" and not decision.requirements.tool_requirements:
            return
        if decision.status == "refused" and not _refusals_allow_renewal(decision):
            decision.require_admitted()

        # A fresh TTL does not authenticate a replaced native capability or
        # selected image. Tool-dependent dispatch reads the exact observer even
        # before expiry; _snapshot_decision compares the full admitted identity.
        settlement_tasks: tuple[asyncio.Task[None], ...] = ()
        snapshot = await _runner_admission_snapshot(exposure, redactor=redactor)
        settlement_tasks = (*settlement_tasks, *snapshot.settlement_tasks)
        current = _snapshot_decision(exposure, snapshot)
        if settlement_tasks:
            # A candidate read may itself report an opaque operation still in
            # flight. Do not renew, release, or dispatch concurrently with it.
            await _settle_dispatch_owners(
                exposure,
                current,
                settlement_tasks,
            )
            snapshot = await _runner_admission_snapshot(exposure, redactor=redactor)
            settlement_tasks = snapshot.settlement_tasks
            current = _snapshot_decision(exposure, snapshot)
        if current.status == "admitted" and not settlement_tasks:
            exposure.admission.decision = current
            require_environment_exposed(
                registered_environment,
                session=session,
                invocation_context=invocation_context,
                registered_agent=registered_agent,
                execution_profile=execution_profile,
            )
            return
        if not _refusals_allow_renewal(current):
            await _raise_dispatch_refusal(exposure, current, settlement_tasks)

        try:
            if exposure.observer is None:
                raise RuntimeError("Admission renewal lost its observer.")
            await environment_operation_boundary.await_environment_operation(
                exposure.observer.refresh,
                operation_name="Environment admission renewal",
                redactor=redactor,
            )
        except BaseException as error:
            transferred = environment_factory_cleanup_settlement_tasks(error)
            if not isinstance(error, Exception):
                _retain_exposure_admission_settlement(exposure, transferred)
                raise
            settlement_tasks = (*settlement_tasks, *transferred)
            del error

        snapshot = await _runner_admission_snapshot(exposure, redactor=redactor)
        settlement_tasks = (*settlement_tasks, *snapshot.settlement_tasks)
        renewed = _snapshot_decision(exposure, snapshot)
        if settlement_tasks:
            # A renewal can publish its candidate before acknowledgement while
            # handing off the dispatched probe. Settle that exact owner, then
            # reconcile from a new side-effect-free snapshot. This admits a
            # completed operation after acknowledgement loss without ever
            # treating an in-flight mutation as reusable.
            await _settle_dispatch_owners(
                exposure,
                renewed,
                settlement_tasks,
            )
            snapshot = await _runner_admission_snapshot(exposure, redactor=redactor)
            settlement_tasks = snapshot.settlement_tasks
            renewed = _snapshot_decision(exposure, snapshot)
        if renewed.status == "admitted" and not settlement_tasks:
            exposure.admission.decision = renewed
            require_environment_exposed(
                registered_environment,
                session=session,
                invocation_context=invocation_context,
                registered_agent=registered_agent,
                execution_profile=execution_profile,
            )
            return
        await _raise_dispatch_refusal(exposure, renewed, settlement_tasks)
