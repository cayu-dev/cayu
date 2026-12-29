"""Provider exception boundaries that do not retain credential-bearing receivers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from threading import RLock
from typing import Any, NoReturn, ParamSpec, TypeVar, cast
from weakref import WeakKeyDictionary

from cayu._exception_groups import (
    add_exception_note_safely,
    exception_group_children,
    rebuild_exception_group,
)
from cayu._exception_state import (
    exception_state,
    exception_state_contains,
    set_exception_state,
)
from cayu._validation import require_durable_nonblank
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.providers._cleanup_diagnostics import (
    MAX_CLEANUP_DIAGNOSTIC_FIELDS,
    cleanup_diagnostics,
    copy_cleanup_diagnostics,
    mark_close_cancellation,
)
from cayu.providers.base import ModelProviderError, ModelStreamDeadlineError
from cayu.providers.deadlines import (
    ProviderStreamCapacityExhausted,
    ProviderStreamDeadlineExceeded,
    _positive_stream_capacity,
)

_P = ParamSpec("_P")
_T = TypeVar("_T")
_CREDENTIAL_SAFE_CANCELLATION_STATE = "_cayu_credential_safe_provider_cancellation"
_CREDENTIAL_SAFE_CANCELLATION_TOKEN = object()
_NATIVE_MODEL_ADMISSION_STATE = "_cayu_native_model_admission"
_NATIVE_MODEL_ADMISSION_TOKEN = object()
_STREAM_CLEANUP_CANCELLATION_STATE = "_cayu_provider_stream_cleanup_cancellation"
_STREAM_CLEANUP_CANCELLATION_TOKEN = object()
_CLEANUP_ONLY_STREAM_ERROR_STATE = "_cayu_cleanup_only_provider_stream_error"
_CLEANUP_ONLY_STREAM_ERROR_TOKEN = object()
_STREAM_CLEANUP_CANCELLATION_NOTE = (
    "Provider stream cleanup was cancelled after a provider operation failure."
)
_PROVIDER_CANCELLATION_FAILURE_CLASSIFICATIONS = {
    "model_stream": (
        "Model provider stream failed before cancellation.",
        "ModelProviderStreamError",
    ),
    "provider_stream_cleanup": (
        "Provider stream cleanup did not complete normally.",
        "ProviderStreamCleanupError",
    ),
    "billing_identity_for_request": (
        "Provider billing identity cleanup failed during caller cancellation.",
        "BillingIdentityCleanupError",
    ),
}
_MAX_OWNED_PROVIDER_STREAM_DEADLINE_CLEANUPS = 64
# Reentrant because garbage collection can start on a thread that holds this lock.
# Collecting an abandoned suspended coroutine closes it, and its cleanup releases
# its ownership, which takes the lock again on that thread. Every critical section
# must therefore tolerate a nested release at any allocation or Python call.
# Closing a coroutine never reserves, so a capacity check stays valid until the
# add that follows it.
_PROVIDER_STREAM_CLEANUP_REGISTRIES_LOCK = RLock()
_PROVIDER_STREAM_CLEANUP_REGISTRIES: WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    set[_ProviderStreamCleanupOwnership],
] = WeakKeyDictionary()
_PROVIDER_STREAM_DEADLINE_CLEANUP_REGISTRIES: WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    set[_ProviderStreamCleanupOwnership],
] = WeakKeyDictionary()


@dataclass(frozen=True, slots=True)
class _CredentialSafeCancellationHandoff:
    """Authenticated runtime-owned state for one sanitized cancellation."""

    message: str
    stream_cleanup_cancelled_after_failure: bool
    provider_cancellation_failures: tuple[dict[str, Any], ...]
    token: object
    native_admission_deadline: ExecutionDeadline | None = None


@dataclass(frozen=True, slots=True)
class _NativeModelAdmissionHandoff:
    deadline: ExecutionDeadline
    token: object


def retain_native_model_admission_expiry(
    failure: ExecutionDeadlineExceeded, deadline: ExecutionDeadline
) -> None:
    """Mark only the Runtime's pre-dispatch admission check, before cleanup."""
    if not set_exception_state(
        failure,
        _NATIVE_MODEL_ADMISSION_STATE,
        _NativeModelAdmissionHandoff(deadline, _NATIVE_MODEL_ADMISSION_TOKEN),
    ):
        raise RuntimeError("Could not retain native model admission provenance.")


def native_model_admission_deadline(failure: BaseException | None) -> ExecutionDeadline | None:
    if type(failure) is not ExecutionDeadlineExceeded:
        return None
    handoff = exception_state(failure, _NATIVE_MODEL_ADMISSION_STATE)
    if (
        type(handoff) is not _NativeModelAdmissionHandoff
        or handoff.token is not _NATIVE_MODEL_ADMISSION_TOKEN
    ):
        return None
    return handoff.deadline


@dataclass(frozen=True, slots=True)
class _StreamCleanupCancellationHandoff:
    """Authenticated evidence that real cancellation interrupted stream cleanup."""

    token: object


@dataclass(frozen=True, slots=True)
class _CleanupOnlyStreamErrorHandoff:
    """Authenticated evidence that only stream cleanup failed after normal exit."""

    token: object


@dataclass(frozen=True, slots=True)
class _ProviderStreamCleanupOutcome:
    error: BaseException | None = None


class _ProviderStreamCleanupOwnership:
    """Explicit live-model ownership for one possibly opaque stream close."""

    __slots__ = ("_loop", "_registries", "_released", "_task")

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        registries: WeakKeyDictionary[
            asyncio.AbstractEventLoop,
            set[_ProviderStreamCleanupOwnership],
        ],
    ) -> None:
        self._loop = loop
        self._registries = registries
        self._released = False
        self._task: asyncio.Task[_ProviderStreamCleanupOutcome] | None = None

    @property
    def reserved(self) -> bool:
        return not self._released

    def track(self, task: asyncio.Task[_ProviderStreamCleanupOutcome]) -> None:
        if self._released or self._task is not None or task.get_loop() is not self._loop:
            raise RuntimeError("Provider stream cleanup ownership is invalid.")
        self._task = task
        task.add_done_callback(lambda _completed: self.release())

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        with _PROVIDER_STREAM_CLEANUP_REGISTRIES_LOCK:
            owners = self._registries.get(self._loop)
            if owners is not None:
                # Leave an empty set registered: a reservation interrupted by this
                # release may already have looked it up and is about to add to it.
                # The weak registry drops the set together with its event loop.
                owners.discard(self)


def reserve_provider_stream_cleanup(
    max_concurrent_streams: int | None = None,
) -> _ProviderStreamCleanupOwnership:
    """Reserve cleanup ownership for one live model dispatch.

    ``max_concurrent_streams`` is the provider's stream capacity; ``None``
    leaves it unset, so the reservation never fails for capacity.
    """

    max_concurrent_streams = _positive_stream_capacity(
        max_concurrent_streams, "max_concurrent_streams"
    )
    loop = asyncio.get_running_loop()
    with _PROVIDER_STREAM_CLEANUP_REGISTRIES_LOCK:
        owners = _PROVIDER_STREAM_CLEANUP_REGISTRIES.setdefault(loop, set())
        if max_concurrent_streams is not None and len(owners) >= max_concurrent_streams:
            raise ProviderStreamCapacityExhausted(
                "Provider stream cleanup capacity is exhausted: "
                f"{max_concurrent_streams} provider streams are already open in this "
                "process. Raise ProviderStreamDeadlines(max_concurrent_streams=...) on "
                "the provider."
            )
        ownership = _ProviderStreamCleanupOwnership(
            loop,
            _PROVIDER_STREAM_CLEANUP_REGISTRIES,
        )
        owners.add(ownership)
    return ownership


def _reserve_provider_stream_deadline_cleanup() -> _ProviderStreamCleanupOwnership:
    """Reserve bounded ownership for cleanup that outlives a stream deadline."""

    loop = asyncio.get_running_loop()
    with _PROVIDER_STREAM_CLEANUP_REGISTRIES_LOCK:
        owners = _PROVIDER_STREAM_DEADLINE_CLEANUP_REGISTRIES.setdefault(loop, set())
        if len(owners) >= _MAX_OWNED_PROVIDER_STREAM_DEADLINE_CLEANUPS:
            raise RuntimeError("Provider stream deadline cleanup capacity is exhausted.")
        ownership = _ProviderStreamCleanupOwnership(
            loop,
            _PROVIDER_STREAM_DEADLINE_CLEANUP_REGISTRIES,
        )
        owners.add(ownership)
    return ownership


def release_provider_stream_cleanup(
    ownership: _ProviderStreamCleanupOwnership,
) -> None:
    """Release an unused live-model cleanup reservation."""

    if type(ownership) is not _ProviderStreamCleanupOwnership:
        raise TypeError("Provider stream cleanup ownership is invalid.")
    ownership.release()


class ProviderStreamCleanupError(ModelProviderError):
    """Terminal failure proving a provider stream could not be safely closed."""


def credential_safe_provider_cancellation(
    message: str,
    *,
    preserve_empty_artifacts: bool,
    stream_cleanup_cancelled_after_failure: bool = False,
    provider_cancellation_failures: tuple[dict[str, Any], ...] = (),
    native_admission_deadline: ExecutionDeadline | None = None,
) -> asyncio.CancelledError:
    """Create a cancellation whose safe projection survives the outer boundary."""

    try:
        message = require_durable_nonblank(message, "provider cancellation message")
    except (TypeError, ValueError):
        message = "Provider operation cancelled"
    cancellation = asyncio.CancelledError(message)
    failures = _copy_provider_cancellation_failures(provider_cancellation_failures)
    handoff = _CredentialSafeCancellationHandoff(
        message=message,
        stream_cleanup_cancelled_after_failure=(stream_cleanup_cancelled_after_failure is True),
        provider_cancellation_failures=failures,
        token=_CREDENTIAL_SAFE_CANCELLATION_TOKEN,
        native_admission_deadline=native_admission_deadline,
    )
    if not set_exception_state(
        cancellation,
        _CREDENTIAL_SAFE_CANCELLATION_STATE,
        handoff,
    ):
        cancellation = asyncio.CancelledError("Provider operation cancelled")
    if preserve_empty_artifacts:
        set_exception_state(cancellation, "artifacts", [])
    return cancellation


def _credential_safe_cancellation_handoff(
    failure: asyncio.CancelledError,
) -> _CredentialSafeCancellationHandoff | None:
    """Return only cancellation state authenticated by the runtime-owned handoff."""

    handoff = exception_state(failure, _CREDENTIAL_SAFE_CANCELLATION_STATE)
    if (
        type(handoff) is not _CredentialSafeCancellationHandoff
        or handoff.token is not _CREDENTIAL_SAFE_CANCELLATION_TOKEN
        or type(handoff.message) is not str
        or not handoff.message.strip()
        or type(handoff.stream_cleanup_cancelled_after_failure) is not bool
        or type(handoff.provider_cancellation_failures) is not tuple
    ):
        return None
    return handoff


def copy_provider_cancellation_failures(
    failures: object,
) -> tuple[dict[str, Any], ...]:
    """Validate reconstructed bounded provider-cancellation diagnostics."""

    if type(failures) not in {list, tuple}:
        raise ValueError("Provider cancellation failures must be a list or tuple.")
    copied_source = cast("list[object] | tuple[object, ...]", failures)
    if len(copied_source) > 2:
        raise ValueError("Provider cancellation failures must contain at most two entries.")
    copied: list[dict[str, Any]] = []
    seen_phases: set[str] = set()
    for index, failure in enumerate(copied_source):
        if type(failure) is not dict:
            raise TypeError(f"Provider cancellation failure {index} must be a dict.")
        failure = cast("dict[object, object]", failure)
        if (
            len(failure) > 3 + MAX_CLEANUP_DIAGNOSTIC_FIELDS
            or any(type(key) is not str for key in failure)
            or not {"phase", "error", "error_type"} <= failure.keys()
        ):
            raise ValueError("Provider cancellation failure fields are invalid.")
        phase = failure.get("phase")
        error = failure.get("error")
        error_type = failure.get("error_type")
        if type(phase) is not str or phase not in _PROVIDER_CANCELLATION_FAILURE_CLASSIFICATIONS:
            raise ValueError("Provider cancellation failure phase is invalid.")
        if phase in seen_phases:
            raise ValueError("Provider cancellation failure phases must be unique.")
        expected_error, expected_error_type = _PROVIDER_CANCELLATION_FAILURE_CLASSIFICATIONS[phase]
        if type(error) is not str or error != expected_error:
            raise ValueError("Provider cancellation failure error is invalid.")
        if type(error_type) is not str or error_type != expected_error_type:
            raise ValueError("Provider cancellation failure error_type is invalid.")
        seen_phases.add(phase)
        entry = {"phase": phase, "error": error, "error_type": error_type}
        extra = {key: value for key, value in failure.items() if key not in entry}
        if extra:
            if phase != "provider_stream_cleanup":
                raise ValueError("Provider cancellation failure fields are invalid.")
            entry.update(copy_cleanup_diagnostics(cast("dict[str, Any]", extra)))
        copied.append(entry)
    return tuple(copied)


def _copy_provider_cancellation_failures(
    failures: tuple[dict[str, Any], ...],
) -> tuple[dict[str, Any], ...]:
    if type(failures) is not tuple:
        raise ValueError("Provider cancellation failures must be a tuple.")
    return copy_provider_cancellation_failures(failures)


def _merge_provider_cancellation_failures(
    *failure_sets: tuple[dict[str, Any], ...],
) -> tuple[dict[str, Any], ...]:
    merged: list[dict[str, Any]] = []
    seen_phases: set[str] = set()
    for failures in failure_sets:
        for failure in _copy_provider_cancellation_failures(failures):
            phase = failure["phase"]
            if phase in seen_phases:
                continue
            seen_phases.add(phase)
            merged.append(failure)
            if len(merged) == 2:
                return tuple(merged)
    return tuple(merged)


def provider_cancellation_failures(
    failure: asyncio.CancelledError,
) -> tuple[dict[str, Any], ...]:
    """Return authenticated bounded diagnostics from a provider cancellation."""

    handoff = _credential_safe_cancellation_handoff(failure)
    if handoff is None:
        return ()
    return _copy_provider_cancellation_failures(handoff.provider_cancellation_failures)


def provider_cancellation_admission_deadline(
    failure: BaseException,
) -> ExecutionDeadline | None:
    """Read only admission provenance carried by the authenticated handoff."""
    if not isinstance(failure, asyncio.CancelledError):
        return None
    handoff = _credential_safe_cancellation_handoff(failure)
    return None if handoff is None else handoff.native_admission_deadline


def has_provider_cancellation_handoff(failure: asyncio.CancelledError) -> bool:
    """Return whether ``failure`` carries an authenticated provider cancellation handoff."""

    return _credential_safe_cancellation_handoff(failure) is not None


def merge_provider_cancellations(
    primary: asyncio.CancelledError,
    cleanup: asyncio.CancelledError,
    *,
    preserve_plain_primary: bool = False,
) -> asyncio.CancelledError:
    """Combine two caller cancellations while keeping authenticated diagnostics."""

    primary_handoff = _credential_safe_cancellation_handoff(primary)
    cleanup_handoff = _credential_safe_cancellation_handoff(cleanup)
    cleanup_cancelled_after_failure = (
        stream_cleanup_cancelled_after_provider_failure(primary)
        or stream_cleanup_cancelled_after_provider_failure(cleanup)
        or (primary_handoff is not None and primary_handoff.stream_cleanup_cancelled_after_failure)
        or (cleanup_handoff is not None and cleanup_handoff.stream_cleanup_cancelled_after_failure)
    )
    admission_deadline = provider_cancellation_admission_deadline(
        primary
    ) or provider_cancellation_admission_deadline(cleanup)
    failures = _merge_provider_cancellation_failures(
        provider_cancellation_failures(primary),
        provider_cancellation_failures(cleanup),
    )
    if (
        preserve_plain_primary
        and primary_handoff is None
        and cleanup_handoff is None
        and not cleanup_cancelled_after_failure
        and admission_deadline is None
        and not failures
    ):
        return primary
    merged = credential_safe_provider_cancellation(
        "Provider operation cancelled",
        preserve_empty_artifacts=False,
        stream_cleanup_cancelled_after_failure=cleanup_cancelled_after_failure,
        native_admission_deadline=admission_deadline,
        provider_cancellation_failures=failures,
    )
    if cleanup_cancelled_after_failure:
        _mark_stream_cleanup_cancellation(merged)
    return merged


def detach_credential_safe_provider_cancellation(
    failure: asyncio.CancelledError,
) -> asyncio.CancelledError | None:
    """Return a fresh public cancellation without provider traceback state."""

    handoff = _credential_safe_cancellation_handoff(failure)
    if handoff is None:
        return None
    return asyncio.CancelledError(handoff.message)


def _mark_stream_cleanup_cancellation(failure: asyncio.CancelledError) -> None:
    """Authenticate a real task cancellation observed while closing a stream."""

    set_exception_state(
        failure,
        _STREAM_CLEANUP_CANCELLATION_STATE,
        _StreamCleanupCancellationHandoff(token=_STREAM_CLEANUP_CANCELLATION_TOKEN),
    )


def stream_cleanup_cancelled_after_provider_failure(
    failure: asyncio.CancelledError,
) -> bool:
    """Return whether Cayu observed this cancellation during provider cleanup."""

    handoff = exception_state(failure, _STREAM_CLEANUP_CANCELLATION_STATE)
    return (
        type(handoff) is _StreamCleanupCancellationHandoff
        and handoff.token is _STREAM_CLEANUP_CANCELLATION_TOKEN
    )


def _mark_cleanup_only_provider_stream_error(
    failure: ProviderStreamCleanupError,
) -> ProviderStreamCleanupError:
    """Authenticate a cleanup-only provider stream close failure."""

    if not set_exception_state(
        failure,
        _CLEANUP_ONLY_STREAM_ERROR_STATE,
        _CleanupOnlyStreamErrorHandoff(token=_CLEANUP_ONLY_STREAM_ERROR_TOKEN),
    ):
        raise RuntimeError("Could not retain cleanup-only provider stream error provenance.")
    return failure


def is_cleanup_only_provider_stream_error(failure: BaseException | None) -> bool:
    """Return whether ``failure`` is an authenticated cleanup-only stream close error."""

    if type(failure) is not ProviderStreamCleanupError:
        return False
    handoff = exception_state(failure, _CLEANUP_ONLY_STREAM_ERROR_STATE)
    return (
        type(handoff) is _CleanupOnlyStreamErrorHandoff
        and handoff.token is _CLEANUP_ONLY_STREAM_ERROR_TOKEN
    )


def preserve_cleanup_only_provider_stream_error(
    source: BaseException,
    target: ProviderStreamCleanupError,
) -> ProviderStreamCleanupError:
    """Copy authenticated cleanup-only provenance onto a cloned cleanup error."""

    if is_cleanup_only_provider_stream_error(source):
        return _mark_cleanup_only_provider_stream_error(target)
    return target


def _provider_stream_cleanup_error(
    operation_failure: BaseException | None = None,
) -> ProviderStreamCleanupError:
    """Build a terminal detached classification for unsafe stream cleanup."""

    cleanup_only = operation_failure is None or is_cleanup_only_provider_stream_error(
        operation_failure
    )
    message = (
        "Provider stream cleanup failed."
        if cleanup_only
        else "Provider stream cleanup failed after a provider operation failure."
    )
    provider = "unknown"
    status_code: int | None = None
    error_type: str | None = "ProviderStreamCleanupError" if cleanup_only else None
    error_code: str | None = None
    request_id: str | None = None
    if isinstance(operation_failure, ModelProviderError):
        try:
            candidate_provider = operation_failure.provider
            candidate_status = operation_failure.status_code
            candidate_error_type = operation_failure.error_type
            candidate_error_code = operation_failure.error_code
            candidate_request_id = operation_failure.request_id
            if type(candidate_provider) is str and candidate_provider.strip():
                provider = candidate_provider
            if type(candidate_status) is int and 100 <= candidate_status <= 599:
                status_code = candidate_status
            if type(candidate_error_type) is str:
                error_type = candidate_error_type
            if type(candidate_error_code) is str:
                error_code = candidate_error_code
            if type(candidate_request_id) is str:
                request_id = candidate_request_id
        except BaseException:
            provider = "unknown"
            status_code = None
            error_type = "ProviderStreamCleanupError" if cleanup_only else None
            error_code = None
            request_id = None
    try:
        failure = ProviderStreamCleanupError(
            message,
            provider=provider,
            status_code=status_code,
            error_type=error_type,
            error_code=error_code,
            request_id=request_id,
            retryable=False,
        )
    except BaseException:
        failure = ProviderStreamCleanupError(
            message,
            provider="unknown",
            retryable=False,
        )
    if cleanup_only:
        _mark_cleanup_only_provider_stream_error(failure)
    return failure


def _raise_detached_provider_stream_cleanup_error(
    failure: ProviderStreamCleanupError,
) -> NoReturn:
    """Raise a cleanup failure without retaining Python's implicit context edge."""

    try:
        raise failure from None
    finally:
        # ``from None`` only hides implicit context from formatting; it does not
        # remove the stored reference that can retain a provider traceback.
        failure.__cause__ = None
        failure.__context__ = None


def _deadline_with_cleanup_failure(
    failure: BaseException,
) -> ProviderStreamDeadlineExceeded | ModelStreamDeadlineError | None:
    if type(failure) is ProviderStreamDeadlineExceeded:
        return ProviderStreamDeadlineExceeded(
            failure.evidence,
            stream_cleanup_failed=True,
        )
    if type(failure) is ModelStreamDeadlineError:
        return ModelStreamDeadlineError(
            provider=failure.provider,
            evidence=failure.deadline_evidence,
            stream_cleanup_failed=True,
        )
    return None


def _raise_detached_stream_deadline_failure(
    failure: ProviderStreamDeadlineExceeded | ModelStreamDeadlineError,
) -> NoReturn:
    """Raise preserved deadline evidence without either cleanup traceback."""

    try:
        raise failure from None
    finally:
        failure.__cause__ = None
        failure.__context__ = None


def _detached_cleanup_failure(failure: BaseException) -> BaseException:
    """Rebuild a provider cleanup failure without retaining provider-controlled data."""

    if isinstance(failure, BaseExceptionGroup):
        return rebuild_exception_group(
            failure,
            group_message="Provider stream cleanup failed",
            leaf_mapper=_detached_cleanup_failure,
            invalid_leaf_factory=lambda: RuntimeError("Provider stream cleanup failed"),
        )
    if isinstance(failure, asyncio.CancelledError):
        return asyncio.CancelledError("Provider stream cleanup cancelled")
    if isinstance(failure, GeneratorExit):
        return GeneratorExit("Provider stream cleanup terminated")
    if isinstance(failure, KeyboardInterrupt):
        return KeyboardInterrupt("Provider stream cleanup interrupted")
    if isinstance(failure, SystemExit):
        return SystemExit("Provider stream cleanup exited")
    if isinstance(failure, Exception):
        return RuntimeError("Provider stream cleanup failed")
    return BaseException("Provider stream cleanup failed")


def _contains_fatal_signal(failure: BaseException) -> bool:
    """Return whether a failure contains a process-level control signal."""

    pending = [failure]
    visited: set[int] = set()
    while pending:
        candidate = pending.pop()
        if id(candidate) in visited:
            continue
        visited.add(id(candidate))
        if isinstance(candidate, (GeneratorExit, KeyboardInterrupt, SystemExit)):
            return True
        if isinstance(candidate, BaseExceptionGroup):
            children = exception_group_children(candidate)
            if children is None:
                return True
            pending.extend(children)
    return False


async def _close_after_provider_read(
    close: Callable[[], Awaitable[None]] | None,
    read: asyncio.Future[Any] | None,
    evidence: dict[str, Any],
) -> None:
    """Join an interrupted read before closing its iterator, preserving both failures."""

    read_failure: BaseException | None = None
    if read is not None:
        # Shield retained reads: repeated caller cancellation must not inject a
        # second cancellation into provider finalization.
        if not read.done():
            await asyncio.wait((read,))
        if read.cancelled():
            try:
                read.result()
            except asyncio.CancelledError as failure:
                if provider_cancellation_failures(failure):
                    read_failure = failure
        else:
            read_failure = read.exception()
            if read_failure is None:
                read_failure = RuntimeError("Provider read suppressed cancellation")
    if read_failure is not None:
        fields = cleanup_diagnostics(read_failure, unsettled=False, action="stream_close")
        evidence.update(
            cleanup_failure_phase="read",
            cleanup_read_exception_type=fields["cleanup_exception_type"],
            cleanup_read_exception_message=fields["cleanup_exception_message"],
        )
    try:
        if close is not None:
            await close()
    except BaseException as close_failure:
        fields = cleanup_diagnostics(close_failure, unsettled=False, action="stream_close")
        evidence.update(
            cleanup_failure_phase="close" if read_failure is None else "read_and_close",
            cleanup_close_exception_type=fields["cleanup_exception_type"],
            cleanup_close_exception_message=fields["cleanup_exception_message"],
        )
        if read_failure is not None:
            evidence["cleanup_reason"] = "read_and_close_exception"
            raise BaseExceptionGroup(
                "Provider read and close failed", [read_failure, close_failure]
            ) from None
        raise
    if close is not None:
        evidence["stream_close_state"] = "confirmed"
    if read_failure is not None:
        evidence["cleanup_reason"] = "read_exception"
        raise read_failure


async def close_provider_stream_after_deadline(source: AsyncIterator[object]) -> bool:
    """Start bounded retained cleanup without delaying an established deadline.

    The returned flag is true when cleanup failed, did not settle immediately,
    or could not obtain bounded retained ownership. Genuine caller cancellation
    and process-level control signals remain authoritative.
    """

    try:
        close = getattr(source, "aclose", None)
    except (GeneratorExit, KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        return True
    if not callable(close):
        return False
    try:
        ownership = _reserve_provider_stream_deadline_cleanup()
    except RuntimeError:
        return True
    close_operation = cast("Callable[[], Awaitable[None]]", close)

    async def capture_close() -> _ProviderStreamCleanupOutcome:
        try:
            await close_operation()
        except BaseException as exc:
            return _ProviderStreamCleanupOutcome(error=exc)
        return _ProviderStreamCleanupOutcome()

    try:
        cleanup_task = asyncio.create_task(capture_close())
        ownership.track(cleanup_task)
    except BaseException:
        ownership.release()
        raise
    await asyncio.sleep(0)
    if not cleanup_task.done():
        # Let a caller already awakened by cleanup startup deliver real
        # cancellation before the bounded handoff completes.
        await asyncio.sleep(0)
    if not cleanup_task.done():
        return True
    cleanup_failure = cleanup_task.result().error
    if cleanup_failure is not None and _contains_fatal_signal(cleanup_failure):
        raise cleanup_failure
    return cleanup_failure is not None


@asynccontextmanager
async def aclosing_provider_stream(
    source: AsyncIterator[object],
    *,
    cancellation_baseline: int | None = None,
    cleanup_ownership: _ProviderStreamCleanupOwnership | None = None,
    pending_read: Callable[[], asyncio.Future[Any] | None] | None = None,
    retain_cleanup: Callable[[asyncio.Future[Any]], None] | None = None,
    cancellation_grace_s: float = 0.0,
) -> AsyncIterator[AsyncIterator[object]]:
    """Close a nested provider stream before propagating its outcome.

    Provider translators and transports are layered async generators. Closing
    only the outer generator does not close a suspended inner iterator, while
    ``contextlib.aclosing`` lets an ordinary close-hook failure replace the
    typed provider error that initiated cleanup. A successful close preserves
    that typed outcome. A failed close is terminal because retrying while the
    old stream may remain live is unsafe; it retains the primary typed identity
    without exposing provider-controlled cleanup details. Genuine task
    cancellation and process-level cleanup signals remain authoritative.
    ``cancellation_grace_s`` optionally gives an owned close a bounded chance
    to settle after caller cancellation. Expiry retains the task; it never
    cancels it again. Provider stream clock expiry retains its immediate handoff.
    A supplied ``retain_cleanup`` also owns deadline cleanup when expiry is
    observed between reads and there is no pending read to join.
    """

    if type(cancellation_grace_s) not in {int, float} or not 0 <= cancellation_grace_s <= 1:
        raise ValueError("cancellation_grace_s must be between zero and one second.")
    if pending_read is not None and retain_cleanup is None:
        raise ValueError("Interrupted provider reads require retained cleanup ownership.")

    operation_failure: BaseException | None = None
    cleanup_failure: BaseException | None = None
    cleanup_unsettled = False
    cleanup_task_tracked = False
    cleanup_action = "stream_close_lookup"
    cleanup_evidence: dict[str, Any] = {}
    closing: GeneratorExit | None = None
    task = asyncio.current_task()
    if cancellation_baseline is None:
        cancellation_baseline = task.cancelling() if task is not None else 0
    elif type(cancellation_baseline) is not int or cancellation_baseline < 0:
        raise ValueError("cancellation_baseline must be a non-negative int or None.")
    if cleanup_ownership is not None and (
        type(cleanup_ownership) is not _ProviderStreamCleanupOwnership
        or not cleanup_ownership.reserved
    ):
        raise TypeError("Provider stream cleanup ownership is invalid.")
    cleanup_cancellation_baseline = cancellation_baseline
    try:
        try:
            yield source
        except GeneratorExit as exc:
            closing = exc
        except BaseException as exc:
            operation_failure = exc
    finally:
        try:
            task = asyncio.current_task()
            cleanup_cancellation_baseline = task.cancelling() if task is not None else 0
            deadline_failure = (
                type(operation_failure) is ProviderStreamDeadlineExceeded
                or type(operation_failure) is ModelStreamDeadlineError
            )
            read = None if pending_read is None else pending_read()
            # Expiry can be observed before the next read starts. The dispatch
            # still owns a slot; do not move its close into the smaller fallback
            # registry and release that slot while cleanup remains pending.
            use_retained_close = (
                cleanup_ownership is not None
                or read is not None
                or (deadline_failure and retain_cleanup is not None)
            )
            close = None
            if deadline_failure and not use_retained_close:
                cleanup_action = "unknown"
                cleanup_unsettled = await close_provider_stream_after_deadline(source)
            else:
                close = getattr(source, "aclose", None)
            if callable(close) or read is not None:
                cleanup_action = "stream_close"
                close_operation = (
                    cast("Callable[[], Awaitable[None]]", close) if callable(close) else None
                )
                if not use_retained_close:
                    await _close_after_provider_read(close_operation, read, cleanup_evidence)
                else:

                    async def capture_close() -> _ProviderStreamCleanupOutcome:
                        try:
                            await _close_after_provider_read(
                                close_operation, read, cleanup_evidence
                            )
                        except BaseException as exc:
                            return _ProviderStreamCleanupOutcome(error=exc)
                        return _ProviderStreamCleanupOutcome()

                    cleanup_task = asyncio.create_task(capture_close())
                    if cleanup_ownership is not None:
                        cleanup_ownership.track(cleanup_task)
                    else:
                        # The dispatch already reserved a read slot. Retain its
                        # ordered close under the same owner, without introducing
                        # a smaller cancellation-only capacity limit.
                        assert retain_cleanup is not None
                        retain_cleanup(cleanup_task)
                    cleanup_task_tracked = True
                    current_count = task.cancelling() if task is not None else 0
                    if deadline_failure or current_count > cancellation_baseline:
                        # Start the retained close before releasing the live-model
                        # caller. The child owns any later physical settlement.
                        if cancellation_grace_s and not deadline_failure:
                            # Wait without cancelling the owned close on timeout
                            # or a second caller cancellation.
                            await asyncio.wait((cleanup_task,), timeout=cancellation_grace_s)
                        else:
                            await asyncio.sleep(0)
                        if deadline_failure and not cleanup_task.done():
                            # Let a caller awakened by cleanup startup deliver
                            # cancellation before the bounded handoff completes.
                            await asyncio.sleep(0)
                        cleanup_unsettled = not cleanup_task.done()
                        if cleanup_task.done():
                            cleanup_failure = cleanup_task.result().error
                    else:
                        try:
                            outcome = await asyncio.shield(cleanup_task)
                        except asyncio.CancelledError as exc:
                            cleanup_failure = exc
                            cleanup_unsettled = not cleanup_task.done()
                            if cleanup_task.done():
                                cleanup_failure = cleanup_task.result().error
                        else:
                            cleanup_failure = outcome.error
            elif cleanup_ownership is not None:
                cleanup_ownership.release()
        except BaseException as exc:
            cleanup_failure = exc
            if cleanup_task_tracked:
                cleanup_unsettled = not cleanup_task.done()
                if isinstance(exc, asyncio.CancelledError) and cleanup_task.done():
                    # Caller cancellation can arrive at the startup handoff after
                    # the owned close has already succeeded. Its settled outcome
                    # is authoritative for cleanup; caller cancellation remains
                    # authoritative for the operation below.
                    cleanup_failure = cleanup_task.result().error
            if (
                cleanup_ownership is not None
                and cleanup_ownership.reserved
                and not cleanup_task_tracked
            ):
                cleanup_ownership.release()
        finally:
            close = None
            del source

    if cleanup_failure is not None and _contains_fatal_signal(cleanup_failure):
        if operation_failure is not None:
            raise cleanup_failure from operation_failure
        raise cleanup_failure

    task = asyncio.current_task()
    cancellation_count = task.cancelling() if task is not None else cancellation_baseline
    if cancellation_count > cancellation_baseline:
        cancellation_during_cleanup = cancellation_count > cleanup_cancellation_baseline
        inherited_handoff = (
            _credential_safe_cancellation_handoff(operation_failure)
            if isinstance(operation_failure, asyncio.CancelledError)
            else None
        )
        if isinstance(cleanup_failure, asyncio.CancelledError):
            cancellation = cleanup_failure
        elif isinstance(operation_failure, asyncio.CancelledError):
            cancellation = operation_failure
        else:
            cancellation = asyncio.CancelledError(
                "Provider stream cleanup cancelled"
                if cancellation_during_cleanup
                else "Provider operation cancelled"
            )
        native_admission = native_model_admission_deadline(operation_failure)
        diagnostics: list[dict[str, Any]] = []
        if (
            operation_failure is not None
            and not isinstance(operation_failure, asyncio.CancelledError)
            and native_admission is None
        ):
            diagnostics.append(
                {
                    "phase": "model_stream",
                    "error": "Model provider stream failed before cancellation.",
                    "error_type": "ModelProviderStreamError",
                }
            )
        if cleanup_failure is not None or cleanup_unsettled:
            diagnostics.append(
                {
                    "phase": "provider_stream_cleanup",
                    "error": "Provider stream cleanup did not complete normally.",
                    "error_type": "ProviderStreamCleanupError",
                    **cleanup_diagnostics(
                        cleanup_failure, unsettled=cleanup_unsettled, action=cleanup_action
                    ),
                    **cleanup_evidence,
                }
            )
        cancellation = credential_safe_provider_cancellation(
            "Provider stream cleanup cancelled"
            if isinstance(cleanup_failure, asyncio.CancelledError)
            else "Provider operation cancelled",
            preserve_empty_artifacts=False,
            stream_cleanup_cancelled_after_failure=(
                operation_failure is not None and (cleanup_failure is not None or cleanup_unsettled)
            ),
            native_admission_deadline=(
                native_admission
                if inherited_handoff is None
                else inherited_handoff.native_admission_deadline
            ),
            provider_cancellation_failures=_merge_provider_cancellation_failures(
                ()
                if inherited_handoff is None
                else inherited_handoff.provider_cancellation_failures,
                provider_cancellation_failures(cleanup_failure)
                if isinstance(cleanup_failure, asyncio.CancelledError)
                else (),
                tuple(diagnostics),
            ),
        )
        if operation_failure is not None and (cleanup_failure is not None or cleanup_unsettled):
            _mark_stream_cleanup_cancellation(cancellation)
        if operation_failure is cancellation:
            cause = cleanup_failure
        elif operation_failure is not None:
            cause = operation_failure
        else:
            cause = cleanup_failure
        if cause is not None and cause is not cancellation:
            raise cancellation from cause
        raise cancellation

    if operation_failure is not None and _contains_fatal_signal(operation_failure):
        if cleanup_failure is not None:
            raise operation_failure from cleanup_failure
        raise operation_failure
    if (cleanup_failure is not None or cleanup_unsettled) and operation_failure is not None:
        deadline_failure = _deadline_with_cleanup_failure(operation_failure)
        if deadline_failure is not None:
            operation_failure = None
            cleanup_failure = None
            task = None
            _raise_detached_stream_deadline_failure(deadline_failure)
        terminal_failure = _provider_stream_cleanup_error(operation_failure)
        operation_failure = None
        cleanup_failure = None
        task = None
        _raise_detached_provider_stream_cleanup_error(terminal_failure)
    if operation_failure is not None:
        raise operation_failure
    if cleanup_failure is not None:
        terminal_failure = _provider_stream_cleanup_error()
        cleanup_failure = None
        task = None
        _raise_detached_provider_stream_cleanup_error(terminal_failure)
    if closing is not None:
        raise closing


def _detached_provider_failure(failure: BaseException) -> BaseException:
    """Detach one grouped provider failure from receiver-bearing traceback state."""

    if isinstance(failure, BaseExceptionGroup):
        return rebuild_exception_group(
            failure,
            group_message="Provider operation failed",
            leaf_mapper=_detached_provider_failure,
            invalid_leaf_factory=lambda: RuntimeError("Provider operation failed"),
        )
    if isinstance(failure, asyncio.CancelledError):
        handoff = _credential_safe_cancellation_handoff(failure)
        if handoff is None:
            cancellation = asyncio.CancelledError("Provider operation cancelled")
            if exception_state_contains(failure, "artifacts"):
                set_exception_state(cancellation, "artifacts", [])
            return cancellation
        cancellation = credential_safe_provider_cancellation(
            handoff.message,
            preserve_empty_artifacts=exception_state_contains(failure, "artifacts"),
            stream_cleanup_cancelled_after_failure=(handoff.stream_cleanup_cancelled_after_failure),
            provider_cancellation_failures=handoff.provider_cancellation_failures,
            native_admission_deadline=handoff.native_admission_deadline,
        )
        if handoff is not None and handoff.stream_cleanup_cancelled_after_failure:
            add_exception_note_safely(cancellation, _STREAM_CLEANUP_CANCELLATION_NOTE)
        return cancellation
    if isinstance(failure, GeneratorExit):
        return GeneratorExit("Provider operation terminated")
    if isinstance(failure, KeyboardInterrupt):
        return KeyboardInterrupt("Provider operation interrupted")
    if isinstance(failure, SystemExit):
        return SystemExit("Provider operation exited")
    if isinstance(failure, Exception):
        return RuntimeError("Provider operation failed")
    return BaseException("Provider operation failed")


def _clear_traceback_safely(failure: BaseException) -> BaseException:
    """Prepare a direct failure without exposing provider-controlled signals."""

    if not isinstance(failure, Exception):
        return _detached_provider_failure(failure)
    try:
        BaseException.with_traceback(failure, None)
    except BaseException:
        return _detached_provider_failure(failure)
    return failure


def detach_provider_call_traceback(
    method: Callable[_P, Awaitable[_T]],
) -> Callable[_P, Awaitable[_T]]:
    """Keep a failed async provider call from retaining its receiver or arguments."""

    @wraps(method)
    async def boundary(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        failure: BaseException | None = None
        try:
            try:
                return await method(*args, **kwargs)
            except BaseExceptionGroup as exc:
                failure = _detached_provider_failure(exc)
            except BaseException as exc:
                failure = _clear_traceback_safely(exc)
        finally:
            del args, kwargs
        if failure is None:  # pragma: no cover - the try branch returns
            raise AssertionError("provider call failure was not captured")
        raise failure from None

    return boundary


def detach_provider_stream_traceback(
    method: Callable[_P, AsyncIterator[_T]],
) -> Callable[_P, AsyncIterator[_T]]:
    """Keep a failed provider stream from retaining its receiver or arguments."""

    @wraps(method)
    async def boundary(
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> AsyncIterator[_T]:
        failure: BaseException | None = None
        cleanup_failure: BaseException | None = None
        completed = False
        closing: GeneratorExit | None = None
        source: AsyncIterator[_T] | None = None
        cleanup_cancellation_baseline = 0
        try:
            try:
                source = method(*args, **kwargs)
                async for item in source:
                    yield item
                completed = True
            except GeneratorExit:
                # Keep abandonment observable without retaining an opaque
                # provider's message, receiver, or traceback frames.
                closing = GeneratorExit("Provider operation terminated")
            except BaseExceptionGroup as exc:
                failure = _detached_provider_failure(exc)
            except BaseException as exc:
                failure = _clear_traceback_safely(exc)
        finally:
            close: object | None = None
            task = asyncio.current_task()
            cleanup_cancellation_baseline = task.cancelling() if task is not None else 0
            try:
                try:
                    close = None if source is None else getattr(source, "aclose", None)
                    if callable(close):
                        await close()
                except BaseException as exc:
                    cleanup_failure = _detached_cleanup_failure(exc)
            except BaseException:
                # Sanitization is a security boundary too. It must never expose
                # an extension failure or retain the source after lookup/close.
                cleanup_failure = RuntimeError("Provider stream cleanup failed")
            finally:
                close = None
                source = None
                del args, kwargs
        if cleanup_failure is not None and _contains_fatal_signal(cleanup_failure):
            failure = None
            raise cleanup_failure from None
        if failure is not None:
            cleanup_failure = None
            raise failure from None
        if cleanup_failure is not None:
            task = asyncio.current_task()
            cancellation_count = (
                task.cancelling() if task is not None else cleanup_cancellation_baseline
            )
            if (
                isinstance(cleanup_failure, asyncio.CancelledError)
                and cancellation_count <= cleanup_cancellation_baseline
            ):
                terminal_failure = _provider_stream_cleanup_error()
                mark_close_cancellation(terminal_failure)
                cleanup_failure = None
                task = None
                _raise_detached_provider_stream_cleanup_error(terminal_failure)
            raise cleanup_failure from None
        if closing is not None:
            raise closing from None
        if not completed:  # pragma: no cover - non-caught base exceptions propagate
            raise AssertionError("provider stream termination was not captured")

    return boundary


__all__ = [
    "ProviderStreamCleanupError",
    "aclosing_provider_stream",
    "copy_provider_cancellation_failures",
    "credential_safe_provider_cancellation",
    "detach_credential_safe_provider_cancellation",
    "detach_provider_call_traceback",
    "detach_provider_stream_traceback",
    "has_provider_cancellation_handoff",
    "is_cleanup_only_provider_stream_error",
    "merge_provider_cancellations",
    "preserve_cleanup_only_provider_stream_error",
    "provider_cancellation_failures",
    "release_provider_stream_cleanup",
    "reserve_provider_stream_cleanup",
    "stream_cleanup_cancelled_after_provider_failure",
]
