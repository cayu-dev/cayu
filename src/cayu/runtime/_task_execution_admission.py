"""Verifier-aware task admission shared by session operations."""

from __future__ import annotations

from cayu.runtime._task_store_operation_boundary import (
    capture_sensitive_validation,
    capture_task_store_operation,
    raise_task_store_operation_failure,
)
from cayu.sessions.store import SessionStore
from cayu.tasks.contracts import TaskCompletionDecisionRequired
from cayu.tasks.records import Task, copy_task, copy_task_session_closure_claim
from cayu.tasks.store import TaskStore
from cayu.vaults.redaction import SecretRedactor


async def require_unretired_task_session_identity(
    session_id: str, *, task_store: TaskStore | None, redactor: SecretRedactor
) -> None:
    """Refuse a new session while its dependent task namespace remains retired."""
    if await task_session_identity_retired(session_id, task_store=task_store, redactor=redactor):
        raise ValueError("Session identity remains retired by task closure.")


async def session_identity_retired(
    session_id: str,
    *,
    session_store: SessionStore | None,
    task_store: TaskStore | None,
    redactor: SecretRedactor,
) -> bool:
    """Whether a session was deleted under this ID, by either store that would refuse it.

    Give no ``session_store`` for an ID that the runtime made. It is new, or it repeats the
    caller's own work, and creating the session refuses it if it was deleted.
    """
    return (
        session_store is not None and await session_store.is_session_id_retired(session_id)
    ) or await task_session_identity_retired(session_id, task_store=task_store, redactor=redactor)


async def task_session_identity_retired(
    session_id: str, *, task_store: TaskStore | None, redactor: SecretRedactor
) -> bool:
    if task_store is None or not task_store.supports_session_closure_claims:
        return False
    outcome = await capture_task_store_operation(
        lambda: task_store.load_session_closure_claim(session_id),
        operation_name="Session identity task-closure lookup",
        redactor=redactor,
    )
    if outcome.failure is not None:
        raise_task_store_operation_failure(outcome.failure)
    if outcome.result is None:
        return False
    validation = capture_sensitive_validation(
        lambda claim=outcome.result: copy_task_session_closure_claim(claim),
        operation_name="Session identity task-closure validation",
        redactor=redactor,
    )
    del outcome
    if validation.failure is not None:
        raise_task_store_operation_failure(validation.failure)
    claim = validation.result
    if claim is None or claim.session_id != session_id:
        raise RuntimeError("Task store returned conflicting session closure authority.")
    return claim.purpose == "deletion"


async def verifier_aware_task_execution_outcome(
    task_id: str | None,
    *,
    task_store: TaskStore | None,
    redactor: SecretRedactor,
    session_id: str | None = None,
    admit_session: bool = True,
    allow_missing_task: bool = False,
    cleanup_only: bool = False,
) -> tuple[bool, BaseException | None]:
    if task_store is None:
        # Preserve the established run lifecycle: a missing TaskStore is
        # terminalized after session creation with ordinary durable failure
        # evidence. With no store there is no contract authority to inspect
        # or admit at this earlier verifier-aware boundary.
        return False, None

    # An explicit task is authoritative evidence in its own right. Inspect
    # it even when the store does not implement the complete verified-work
    # lifecycle: an adopted/custom store must not turn a materialized
    # contract binding into ordinary execution merely through its
    # capability flag.
    if task_id is not None:
        task_outcome = await capture_task_store_operation(
            lambda: task_store.load_task(task_id),
            operation_name="Verified-work task lookup",
            redactor=redactor,
        )
        if task_outcome.failure is not None:
            return False, task_outcome.failure
        task = task_outcome.result
        del task_outcome
        if task is None:
            if not allow_missing_task:
                return False, KeyError("Task not found.")
        else:
            validation = capture_sensitive_validation(
                lambda task=task: copy_task(task),
                operation_name="Verified-work task lookup result validation",
                redactor=redactor,
            )
            del task
            if validation.failure is not None:
                return False, validation.failure
            task = validation.result
            del validation
            if task is None:
                return False, RuntimeError("Task store returned an invalid task lookup result.")
            if task.id != task_id:
                del task
                return False, RuntimeError(
                    "Task store returned a task other than the exact requested task."
                )
            requires_completion_decision = task.work_contract is not None
            del task
            if requires_completion_decision:
                return True, None

    if session_id is None:
        return False, None
    session_contract_lookup_supported = (
        type(task_store).load_active_work_contract_task_for_session
        is not TaskStore.load_active_work_contract_task_for_session
    )
    session_admission_supported = (
        type(task_store).admit_ordinary_session_execution
        is not TaskStore.admit_ordinary_session_execution
    )
    if (
        not task_store.supports_verified_work_contracts
        and not session_contract_lookup_supported
        and not session_admission_supported
    ):
        return False, None
    if not admit_session:
        if (
            not task_store.supports_verified_work_contracts
            and not session_contract_lookup_supported
        ):
            return False, None
        task_outcome = await capture_task_store_operation(
            lambda: task_store.load_active_work_contract_task_for_session(session_id),
            operation_name="Verified-work session lookup",
            redactor=redactor,
        )
        if task_outcome.failure is not None:
            return False, task_outcome.failure
        task = task_outcome.result
        del task_outcome
        if task is not None and type(task) is not Task:
            del task
            return False, RuntimeError(
                "Task store returned an invalid session contract lookup result."
            )
        requires_completion_decision = task is not None
        del task
        return requires_completion_decision, None
    # Validate the concrete mutation, not TaskStore's compatibility delegate.
    # Existing stores prove their execution-admission method's quiescence.
    admission_method = (
        "admit_ordinary_session_cleanup"
        if cleanup_only
        and type(task_store).admit_ordinary_session_cleanup
        is not TaskStore.admit_ordinary_session_cleanup
        else "admit_ordinary_session_execution"
    )
    admission_outcome = await capture_task_store_operation(
        lambda: getattr(task_store, admission_method)(session_id),
        operation_name="Ordinary session cleanup admission"
        if cleanup_only
        else "Ordinary session execution admission",
        redactor=redactor,
        mutation_store=task_store,
        mutation_method_name=admission_method,
    )
    if type(admission_outcome.failure) is TaskCompletionDecisionRequired:
        return True, None
    if admission_outcome.failure is not None:
        return False, admission_outcome.failure
    return False, None


async def require_ordinary_session_execution(
    session_id: str,
    *,
    admit_session: bool,
    task_store: TaskStore | None,
    redactor: SecretRedactor,
) -> None:
    (
        requires_completion_decision,
        admission_failure,
    ) = await verifier_aware_task_execution_outcome(
        None,
        task_store=task_store,
        redactor=redactor,
        session_id=session_id,
        admit_session=admit_session,
    )
    if admission_failure is not None:
        raise_task_store_operation_failure(admission_failure)
    if requires_completion_decision:
        raise TaskCompletionDecisionRequired(
            "Contracted tasks require the verifier-aware execution entrance."
        ) from None
