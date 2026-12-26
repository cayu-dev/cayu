from __future__ import annotations

import asyncio
import gc
import threading
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import Future
from contextlib import suppress
from typing import Any
from weakref import WeakKeyDictionary

import pytest
from tests.provider_traceback_assertions import assert_cayu_traceback_does_not_retain

import cayu.providers._credential_boundary as credential_boundary_module
from cayu._exception_groups import iter_exception_tree
from cayu.providers._credential_boundary import (
    ProviderStreamCleanupError,
    aclosing_provider_stream,
    copy_provider_cancellation_failures,
    credential_safe_provider_cancellation,
    detach_provider_call_traceback,
    detach_provider_stream_traceback,
    provider_cancellation_failures,
    stream_cleanup_cancelled_after_provider_failure,
)
from cayu.providers._http import sanitize_provider_cancellation
from cayu.providers.base import ModelProviderError
from cayu.providers.deadlines import (
    ProviderDeadlineKind,
    ProviderStreamCapacityExhausted,
    ProviderStreamDeadlineEvidence,
    ProviderStreamDeadlineExceeded,
)


class _FailingCloseStream:
    def __init__(self) -> None:
        self._yielded = False

    def __aiter__(self) -> _FailingCloseStream:
        return self

    async def __anext__(self) -> str:
        if not self._yielded:
            self._yielded = True
            return "started"
        raise RuntimeError("authoritative provider failure")

    async def aclose(self) -> None:
        raise RuntimeError("provider cleanup failure")


def test_provider_sanitizer_preserves_authenticated_cancellation_diagnostics() -> None:
    diagnostics = (
        {
            "phase": "model_stream",
            "error": "Model provider stream failed before cancellation.",
            "error_type": "ModelProviderStreamError",
        },
        {
            "phase": "provider_stream_cleanup",
            "error": "Provider stream cleanup did not complete normally.",
            "error_type": "ProviderStreamCleanupError",
        },
    )
    inner = credential_safe_provider_cancellation(
        "Provider stream cleanup cancelled",
        preserve_empty_artifacts=False,
        stream_cleanup_cancelled_after_failure=True,
        provider_cancellation_failures=diagnostics,
    )

    outer = sanitize_provider_cancellation(
        inner,
        provider_label="Chat Completions",
        credential_values=("private-provider-credential",),
    )

    assert provider_cancellation_failures(outer) == diagnostics


@pytest.mark.parametrize(
    "failures",
    [
        pytest.param(
            [
                {
                    "phase": "model_stream",
                    "error": "provider-owned replacement",
                    "error_type": "ModelProviderStreamError",
                }
            ],
            id="wrong-message",
        ),
        pytest.param(
            [
                {
                    "phase": "model_stream",
                    "error": "Model provider stream failed before cancellation.",
                    "error_type": "ModelProviderStreamError",
                },
                {
                    "phase": "model_stream",
                    "error": "Model provider stream failed before cancellation.",
                    "error_type": "ModelProviderStreamError",
                },
            ],
            id="duplicate-phase",
        ),
    ],
)
def test_provider_cancellation_diagnostic_reconstruction_rejects_malformed_values(
    failures: object,
) -> None:
    with pytest.raises(ValueError):
        copy_provider_cancellation_failures(failures)


class _CancellationGroupCloseStream(_FailingCloseStream):
    async def aclose(self) -> None:
        raise BaseExceptionGroup(
            "provider cleanup cancelled",
            [asyncio.CancelledError()],
        )


class _CancelledCloseStream(_FailingCloseStream):
    async def aclose(self) -> None:
        raise asyncio.CancelledError("provider child cleanup cancelled")


class _GroupedCloseStream(_FailingCloseStream):
    def __init__(self, failure: BaseExceptionGroup) -> None:
        super().__init__()
        self._failure = failure

    async def aclose(self) -> None:
        raise self._failure


class _ProviderWithGroupedCleanup:
    def __init__(self, failure: BaseExceptionGroup) -> None:
        self._failure = failure

    @detach_provider_stream_traceback
    def stream(self) -> AsyncIterator[str]:
        return _GroupedCloseStream(self._failure)


def _deep_group(leaf: BaseException, *, depth: int = 1_500) -> BaseExceptionGroup:
    failure: BaseException = leaf
    for _ in range(depth):
        failure = BaseExceptionGroup("provider failure", [failure])
    assert isinstance(failure, BaseExceptionGroup)
    return failure


def _exception_texts(failure: BaseException) -> list[str]:
    if isinstance(failure, BaseExceptionGroup):
        return [
            str(failure),
            *[text for child in failure.exceptions for text in _exception_texts(child)],
        ]
    return [str(failure)]


def _assert_detached_exception_tree(failure: BaseException) -> None:
    assert failure.__cause__ is None
    assert failure.__context__ is None
    assert getattr(failure, "__notes__", ()) == ()
    if isinstance(failure, BaseExceptionGroup):
        for child in failure.exceptions:
            assert child.__traceback__ is None
            _assert_detached_exception_tree(child)


@pytest.mark.anyio
async def test_detached_provider_stream_closes_its_source_on_early_close() -> None:
    source_closed = asyncio.Event()

    @detach_provider_stream_traceback
    async def stream() -> AsyncIterator[str]:
        try:
            yield "started"
            await asyncio.Event().wait()
        finally:
            source_closed.set()

    events = stream()
    assert await anext(events) == "started"

    await events.aclose()

    assert source_closed.is_set()


@pytest.mark.anyio
async def test_aclosing_provider_stream_fails_closed_and_retains_primary_identity() -> None:
    source = _FailingCloseStream()
    primary = ModelProviderError(
        "authoritative provider failure",
        provider="test-provider",
        status_code=500,
        error_type="server_error",
        error_code="internal_error",
        retryable=True,
    )

    with pytest.raises(ProviderStreamCleanupError) as exc_info:
        async with aclosing_provider_stream(source):
            raise primary

    assert exc_info.value is not primary
    assert exc_info.value.provider == "test-provider"
    assert exc_info.value.status_code == 500
    assert exc_info.value.error_type == "server_error"
    assert exc_info.value.error_code == "internal_error"
    assert exc_info.value.retryable is False
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert_cayu_traceback_does_not_retain(exc_info.value, primary)
    assert_cayu_traceback_does_not_retain(exc_info.value, source)


@pytest.mark.anyio
async def test_aclosing_provider_stream_reclassifies_cleanup_only_child_cancellation() -> None:
    task = asyncio.current_task()
    assert task is not None
    cancellation_baseline = task.cancelling()

    with pytest.raises(ProviderStreamCleanupError) as exc_info:
        async with aclosing_provider_stream(_CancelledCloseStream()):
            pass

    assert exc_info.value.provider == "unknown"
    assert exc_info.value.retryable is False
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert task.cancelling() == cancellation_baseline
    assert not task.cancelled()


@pytest.mark.anyio
async def test_aclosing_provider_stream_reclassifies_cleanup_only_failure() -> None:
    source = _FailingCloseStream()

    with pytest.raises(ProviderStreamCleanupError) as exc_info:
        async with aclosing_provider_stream(source):
            pass

    assert str(exc_info.value) == "Provider stream cleanup failed."
    assert exc_info.value.provider == "unknown"
    assert exc_info.value.error_type == "ProviderStreamCleanupError"
    assert exc_info.value.retryable is False
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert_cayu_traceback_does_not_retain(exc_info.value, source)


@pytest.mark.anyio
async def test_explicit_live_model_cleanup_owner_releases_caller_during_opaque_close() -> None:
    close_started = asyncio.Event()
    close_release = asyncio.Event()
    close_finished = asyncio.Event()

    class BlockingCloseStream(_FailingCloseStream):
        async def aclose(self) -> None:
            close_started.set()
            await close_release.wait()
            close_finished.set()

    primary = RuntimeError("authoritative provider failure")

    async def consume() -> None:
        task = asyncio.current_task()
        assert task is not None
        ownership = credential_boundary_module.reserve_provider_stream_cleanup()
        async with aclosing_provider_stream(
            BlockingCloseStream(),
            cancellation_baseline=task.cancelling(),
            cleanup_ownership=ownership,
        ):
            raise primary

    task = asyncio.create_task(consume())
    await close_started.wait()
    task.cancel("caller cancelled provider cleanup")

    with pytest.raises(asyncio.CancelledError) as exc_info:
        await task

    assert task.cancelling() == 1
    assert task.cancelled()
    assert not close_finished.is_set()
    failures = provider_cancellation_failures(exc_info.value)
    assert failures[1]["cleanup_exception_message"] == "redacted"
    assert "_credential_boundary.py" in failures[1]["cleanup_local_stack"]
    assert tuple(
        {
            key: value
            for key, value in item.items()
            if key not in {"cleanup_exception_message", "cleanup_local_stack"}
        }
        for item in failures
    ) == (
        {
            "phase": "model_stream",
            "error": "Model provider stream failed before cancellation.",
            "error_type": "ModelProviderStreamError",
        },
        {
            "phase": "provider_stream_cleanup",
            "error": "Provider stream cleanup did not complete normally.",
            "error_type": "ProviderStreamCleanupError",
            "cleanup_diagnostic_version": 1,
            "cleanup_action": "stream_close",
            "cleanup_reason": "cleanup_cancelled",
            "cleanup_exception_type": "CancelledError",
            "cancellation_requested": True,
            "stream_close_state": "pending",
            "remote_cancellation_state": "unknown",
            "remote_settlement_state": "unknown",
        },
    )

    close_release.set()
    await close_finished.wait()


@pytest.mark.anyio
async def test_explicit_cleanup_owner_preserves_real_cancellation_after_deadline() -> None:
    close_started = asyncio.Event()
    close_release = asyncio.Event()
    close_finished = asyncio.Event()

    class BlockingCloseStream(_FailingCloseStream):
        async def aclose(self) -> None:
            close_started.set()
            await close_release.wait()
            close_finished.set()

    deadline = ProviderStreamDeadlineExceeded(
        ProviderStreamDeadlineEvidence(
            deadline_kind=ProviderDeadlineKind.SEMANTIC_IDLE,
            configured_timeout_s=1.0,
            elapsed_s=1.0,
            last_progress_kind=None,
            last_progress_elapsed_s=None,
            last_progress_at=None,
        )
    )

    async def consume() -> None:
        task = asyncio.current_task()
        assert task is not None
        ownership = credential_boundary_module.reserve_provider_stream_cleanup()
        async with aclosing_provider_stream(
            BlockingCloseStream(),
            cancellation_baseline=task.cancelling(),
            cleanup_ownership=ownership,
        ):
            raise deadline

    task = asyncio.create_task(consume())
    try:
        async with asyncio.timeout(0.5):
            await close_started.wait()
        task.cancel("caller cancelled deadline cleanup")

        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task

        assert task.cancelling() == 1
        assert task.cancelled()
        failures = provider_cancellation_failures(exc_info.value)
        assert failures[1]["cleanup_exception_message"] == "redacted"
        assert "_credential_boundary.py" in failures[1]["cleanup_local_stack"]
        assert tuple(
            {
                key: value
                for key, value in item.items()
                if key not in {"cleanup_exception_message", "cleanup_local_stack"}
            }
            for item in failures
        ) == (
            {
                "phase": "model_stream",
                "error": "Model provider stream failed before cancellation.",
                "error_type": "ModelProviderStreamError",
            },
            {
                "phase": "provider_stream_cleanup",
                "error": "Provider stream cleanup did not complete normally.",
                "error_type": "ProviderStreamCleanupError",
                "cleanup_diagnostic_version": 1,
                "cleanup_action": "stream_close",
                "cleanup_reason": "cleanup_cancelled",
                "cleanup_exception_type": "CancelledError",
                "cancellation_requested": True,
                "stream_close_state": "pending",
                "remote_cancellation_state": "unknown",
                "remote_settlement_state": "unknown",
            },
        )
    finally:
        close_release.set()
        await asyncio.wait_for(close_finished.wait(), timeout=0.5)


@pytest.mark.anyio
async def test_second_caller_cancellation_does_not_release_tracked_cleanup_owner() -> None:
    body_started = asyncio.Event()
    close_started = asyncio.Event()
    close_release = asyncio.Event()
    close_finished = asyncio.Event()
    ownership = credential_boundary_module.reserve_provider_stream_cleanup()

    class BlockingCloseStream(_FailingCloseStream):
        def __init__(self) -> None:
            super().__init__()
            self.owner: asyncio.Task[None] | None = None

        async def aclose(self) -> None:
            assert self.owner is not None
            close_started.set()
            self.owner.cancel("second caller cancellation during cleanup handoff")
            await close_release.wait()
            close_finished.set()

    stream = BlockingCloseStream()

    async def consume() -> None:
        task = asyncio.current_task()
        assert task is not None
        stream.owner = task
        async with aclosing_provider_stream(
            stream,
            cancellation_baseline=task.cancelling(),
            cleanup_ownership=ownership,
        ):
            body_started.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(consume())
    await body_started.wait()
    task.cancel("first caller cancellation")
    await close_started.wait()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert ownership.reserved
    assert not close_finished.is_set()

    close_release.set()
    await close_finished.wait()
    await asyncio.sleep(0)
    assert not ownership.reserved


@pytest.mark.anyio
async def test_successful_cleanup_winning_cancellation_race_has_no_cleanup_failure() -> None:
    close_finished = asyncio.Event()

    class SuccessfulCloseStream:
        def __init__(self) -> None:
            self.owner: asyncio.Task[None] | None = None

        def __aiter__(self) -> SuccessfulCloseStream:
            return self

        async def __anext__(self) -> str:
            raise StopAsyncIteration

        async def aclose(self) -> None:
            assert self.owner is not None
            self.owner.cancel("caller cancelled as provider cleanup completed")
            close_finished.set()

    stream = SuccessfulCloseStream()
    primary = RuntimeError("authoritative provider failure")

    async def consume() -> None:
        stream.owner = asyncio.current_task()
        async with aclosing_provider_stream(stream):
            raise primary

    task = asyncio.create_task(consume())
    with pytest.raises(asyncio.CancelledError) as exc_info:
        await task

    assert close_finished.is_set()
    assert provider_cancellation_failures(exc_info.value) == (
        {
            "phase": "model_stream",
            "error": "Model provider stream failed before cancellation.",
            "error_type": "ModelProviderStreamError",
        },
    )
    assert not stream_cleanup_cancelled_after_provider_failure(exc_info.value)
    assert exc_info.value.__cause__ is primary
    assert task.cancelling() == 1
    assert task.cancelled()


@pytest.mark.anyio
async def test_detached_provider_stream_does_not_mask_provider_failure_during_close() -> None:
    @detach_provider_stream_traceback
    def stream() -> AsyncIterator[str]:
        return _FailingCloseStream()

    events = stream()
    assert await anext(events) == "started"

    with pytest.raises(RuntimeError, match="authoritative provider failure"):
        await anext(events)


@pytest.mark.anyio
async def test_detached_provider_stream_reports_early_close_failure() -> None:
    @detach_provider_stream_traceback
    def stream() -> AsyncIterator[str]:
        return _FailingCloseStream()

    events = stream()
    assert await anext(events) == "started"

    with pytest.raises(RuntimeError, match="Provider stream cleanup failed"):
        await events.aclose()


@pytest.mark.anyio
async def test_detached_provider_stream_reclassifies_cleanup_only_child_cancellation() -> None:
    @detach_provider_stream_traceback
    def stream() -> AsyncIterator[str]:
        return _CancelledCloseStream()

    events = stream()
    assert await anext(events) == "started"
    task = asyncio.current_task()
    assert task is not None
    cancellation_baseline = task.cancelling()

    with pytest.raises(ProviderStreamCleanupError) as exc_info:
        await events.aclose()

    assert exc_info.value.provider == "unknown"
    assert exc_info.value.retryable is False
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert task.cancelling() == cancellation_baseline
    assert not task.cancelled()


@pytest.mark.anyio
async def test_detached_provider_stream_keeps_primary_over_cleanup_cancellation_group() -> None:
    @detach_provider_stream_traceback
    def stream() -> AsyncIterator[str]:
        return _CancellationGroupCloseStream()

    events = stream()
    assert await anext(events) == "started"

    with pytest.raises(RuntimeError, match="authoritative provider failure"):
        await anext(events)


@pytest.mark.anyio
async def test_detached_provider_stream_scrubs_fatal_cleanup_group_after_clearing_receiver() -> (
    None
):
    credential = "provider-secret-cleanup-canary"
    provider = _ProviderWithGroupedCleanup(
        BaseExceptionGroup(
            f"raw cleanup group {credential}",
            [KeyboardInterrupt(f"raw fatal child {credential}")],
        )
    )
    events = provider.stream()
    assert await anext(events) == "started"

    with pytest.raises(BaseExceptionGroup) as exc_info:
        await events.aclose()

    assert all(credential not in text for text in _exception_texts(exc_info.value))
    _assert_detached_exception_tree(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_stream_rebuilds_nonfatal_cleanup_group() -> None:
    credential = "provider-secret-cleanup-canary"
    provider = _ProviderWithGroupedCleanup(
        ExceptionGroup(
            f"raw cleanup group {credential}",
            [RuntimeError(f"raw cleanup child {credential}")],
        )
    )
    events = provider.stream()
    assert await anext(events) == "started"

    with pytest.raises(ExceptionGroup) as exc_info:
        await events.aclose()

    assert all(credential not in text for text in _exception_texts(exc_info.value))
    _assert_detached_exception_tree(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_stream_bypasses_hostile_group_accessors() -> None:
    credential = "provider-secret-group-accessor-canary"

    class HostileCleanupGroup(ExceptionGroup):
        def __getattribute__(self, name: str):
            if name in {"exceptions", "__cause__", "__context__"}:
                raise RuntimeError(f"{credential}-{name}")
            return super().__getattribute__(name)

        def subgroup(self, _condition):
            raise RuntimeError(f"{credential}-subgroup")

        def split(self, _condition):
            raise RuntimeError(f"{credential}-split")

    provider = _ProviderWithGroupedCleanup(
        HostileCleanupGroup(
            f"raw cleanup group {credential}",
            [RuntimeError(f"raw cleanup child {credential}")],
        )
    )
    events = provider.stream()
    assert await anext(events) == "started"

    with pytest.raises(ExceptionGroup) as exc_info:
        await events.aclose()

    assert all(credential not in text for text in _exception_texts(exc_info.value))
    _assert_detached_exception_tree(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_call_rebuilds_mixed_exception_group() -> None:
    credential = "provider-secret-call-group-canary"

    class Provider:
        @detach_provider_call_traceback
        async def call(self) -> None:
            raise BaseExceptionGroup(
                f"provider call failed near {credential}",
                [
                    asyncio.CancelledError(f"cancelled near {credential}"),
                    RuntimeError(f"request failed near {credential}"),
                ],
            )

    provider = Provider()
    with pytest.raises(BaseExceptionGroup) as exc_info:
        await provider.call()

    assert credential not in repr(exc_info.value)
    assert [type(candidate) for candidate in iter_exception_tree(exc_info.value)] == [
        BaseExceptionGroup,
        asyncio.CancelledError,
        RuntimeError,
    ]
    _assert_detached_exception_tree(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_call_preserves_fatal_child_hidden_by_descriptor() -> None:
    credential = "provider-secret-group-descriptor-canary"

    class HostileFatalGroup(BaseExceptionGroup):
        @property
        def exceptions(self) -> tuple[BaseException, ...]:
            raise RuntimeError(credential)

    class Provider:
        @detach_provider_call_traceback
        async def call(self) -> None:
            raise HostileFatalGroup(
                f"provider call failed near {credential}",
                [KeyboardInterrupt(f"interrupted near {credential}")],
            )

    provider = Provider()
    with pytest.raises(BaseExceptionGroup) as exc_info:
        await provider.call()

    assert [type(candidate) for candidate in iter_exception_tree(exc_info.value)] == [
        BaseExceptionGroup,
        KeyboardInterrupt,
    ]
    assert credential not in repr(exc_info.value)
    _assert_detached_exception_tree(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_call_bypasses_hostile_with_traceback() -> None:
    credential = "provider-secret-with-traceback-canary"

    class HostileFailure(RuntimeError):
        def with_traceback(self, _traceback):
            raise RuntimeError(credential)

    class Provider:
        @detach_provider_call_traceback
        async def call(self) -> None:
            raise HostileFailure("safe provider failure")

    provider = Provider()
    with pytest.raises(HostileFailure, match="safe provider failure") as exc_info:
        await provider.call()

    assert credential not in repr(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_call_scrubs_direct_fatal_failure() -> None:
    credential = "provider-secret-direct-fatal-canary"

    class Provider:
        @detach_provider_call_traceback
        async def call(self) -> None:
            failure = KeyboardInterrupt(credential)
            failure.authorization = credential
            raise failure

    provider = Provider()
    with pytest.raises(KeyboardInterrupt, match="Provider operation interrupted") as exc_info:
        await provider.call()

    assert type(exc_info.value) is KeyboardInterrupt
    assert credential not in repr(exc_info.value)
    assert vars(exc_info.value) == {}
    _assert_detached_exception_tree(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_call_preserves_authenticated_cancellation_message() -> None:
    credential = "provider-secret-sanitized-cancellation-canary"
    safe_message = "OpenAI provider request cancelled"

    class Provider:
        @detach_provider_call_traceback
        async def call(self) -> None:
            raise sanitize_provider_cancellation(
                asyncio.CancelledError(credential),
                provider_label="OpenAI",
                credential_values=(credential,),
                safe_message=safe_message,
            )

    provider = Provider()
    with pytest.raises(asyncio.CancelledError, match=safe_message) as exc_info:
        await provider.call()

    assert type(exc_info.value) is asyncio.CancelledError
    assert exc_info.value.args == (safe_message,)
    assert credential not in repr(exc_info.value)
    assert provider_cancellation_failures(exc_info.value) == ()
    assert credential not in repr(vars(exc_info.value))
    _assert_detached_exception_tree(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_stream_scrubs_direct_cancellation() -> None:
    credential = "provider-secret-direct-cancellation-canary"

    class Provider:
        @detach_provider_stream_traceback
        async def stream(self) -> AsyncIterator[str]:
            failure = asyncio.CancelledError(credential)
            failure.authorization = credential
            failure.artifacts = [{"credential": credential}]
            failure.__dict__["_cayu_credential_safe_provider_cancellation"] = {
                "message": credential,
            }
            raise failure
            yield "unreachable"

    provider = Provider()
    with pytest.raises(asyncio.CancelledError, match="Provider operation cancelled") as exc_info:
        async for _ in provider.stream():
            pass

    assert type(exc_info.value) is asyncio.CancelledError
    assert credential not in repr(exc_info.value)
    assert vars(exc_info.value) == {"artifacts": []}
    _assert_detached_exception_tree(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_stream_contains_hostile_close_lookup() -> None:
    credential = "provider-secret-close-lookup-canary"

    class HostileCloseLookupStream:
        def __init__(self, provider: object) -> None:
            self.provider = provider

        def __aiter__(self):
            return self

        async def __anext__(self) -> str:
            raise StopAsyncIteration

        def __getattribute__(self, name: str):
            if name == "aclose":
                raise RuntimeError(credential)
            return super().__getattribute__(name)

    class Provider:
        @detach_provider_stream_traceback
        def stream(self) -> AsyncIterator[str]:
            return HostileCloseLookupStream(self)

    provider = Provider()
    with pytest.raises(RuntimeError, match="Provider stream cleanup failed") as exc_info:
        async for _ in provider.stream():
            pass

    assert credential not in repr(exc_info.value)
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_detached_provider_stream_rebuilds_deep_cleanup_group_iteratively() -> None:
    provider = _ProviderWithGroupedCleanup(_deep_group(RuntimeError("provider cleanup failed")))
    events = provider.stream()
    assert await anext(events) == "started"

    with pytest.raises(ExceptionGroup) as exc_info:
        await events.aclose()

    assert sum(1 for _ in iter_exception_tree(exc_info.value)) == 1_501
    assert_cayu_traceback_does_not_retain(exc_info.value, provider)


@pytest.mark.anyio
async def test_provider_close_preserves_original_generator_exit_after_async_cleanup() -> None:
    closed = False
    abandonment = GeneratorExit("original abandonment")

    class Stream:
        async def aclose(self):
            nonlocal closed
            await asyncio.sleep(0)
            closed = True

    with pytest.raises(GeneratorExit) as caught:
        async with aclosing_provider_stream(Stream()):
            raise abandonment
    assert caught.value is abandonment
    assert closed


@pytest.mark.anyio
async def test_detached_provider_abandonment_does_not_retain_receiver_or_credentials() -> None:
    class Provider:
        credential = "private-abandonment-credential"

        @detach_provider_stream_traceback
        async def stream(self):
            yield "started"
            raise GeneratorExit(self.credential)

    provider = Provider()
    stream = provider.stream()
    assert await anext(stream) == "started"
    with pytest.raises(GeneratorExit) as caught:
        await anext(stream)
    assert str(caught.value) == "Provider operation terminated"
    assert_cayu_traceback_does_not_retain(caught.value, provider)


class _CollectingRegistry(WeakKeyDictionary[Any, Any]):
    """Collect garbage right after an owner set is looked up, when armed."""

    armed = False

    def _collect_once(self) -> None:
        if self.armed:
            self.armed = False
            gc.collect()

    def get(self, key: Any, default: Any = None) -> Any:
        owners = super().get(key, default)
        self._collect_once()
        return owners

    def setdefault(self, key: Any, default: Any = None) -> Any:
        owners = super().setdefault(key, default)
        self._collect_once()
        return owners


@pytest.fixture
def collecting_cleanup_registries(monkeypatch: pytest.MonkeyPatch):
    """Give the test its own registries and lock, and collect only where it asks.

    The lock is a new one of the production type, so a worker that deadlocks on
    it fails its own test and leaves the process-wide lock usable.
    """

    was_enabled = gc.isenabled()
    gc.collect()
    streams, deadlines = _CollectingRegistry(), _CollectingRegistry()
    lock = credential_boundary_module._PROVIDER_STREAM_CLEANUP_REGISTRIES_LOCK
    monkeypatch.setattr(
        credential_boundary_module, "_PROVIDER_STREAM_CLEANUP_REGISTRIES_LOCK", type(lock)()
    )
    monkeypatch.setattr(credential_boundary_module, "_PROVIDER_STREAM_CLEANUP_REGISTRIES", streams)
    monkeypatch.setattr(
        credential_boundary_module, "_PROVIDER_STREAM_DEADLINE_CLEANUP_REGISTRIES", deadlines
    )
    gc.disable()
    try:
        yield {"stream": streams, "deadline": deadlines}
    finally:
        if was_enabled:
            gc.enable()


def _reserve_cleanup(kind: str) -> Any:
    if kind == "stream":
        return credential_boundary_module.reserve_provider_stream_cleanup(1)
    return credential_boundary_module._reserve_provider_stream_deadline_cleanup()


def _abandon_suspended_cleanup(ownership: Any) -> None:
    """Leave a suspended coroutine that only the garbage collector can close."""

    async def hold() -> None:
        try:
            await asyncio.sleep(0)
        finally:
            credential_boundary_module.release_provider_stream_cleanup(ownership)

    suspended = hold()
    suspended.send(None)
    cycle: list[object] = [suspended]
    cycle.append(cycle)


def _run_loop_without_deadlock(scenario: Callable[[], Coroutine[Any, Any, None]]) -> None:
    outcome: Future[None] = Future()

    def run() -> None:
        try:
            outcome.set_result(asyncio.run(scenario()))
        except BaseException as failure:
            outcome.set_exception(failure)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=30)
    if worker.is_alive():
        # The worker is stuck inside the collector, which would leave garbage
        # collection off for the rest of the process. Let it finish, then fail.
        with suppress(RuntimeError):
            credential_boundary_module._PROVIDER_STREAM_CLEANUP_REGISTRIES_LOCK.release()
        worker.join(timeout=30)
        pytest.fail("garbage collection deadlocked on the cleanup registry lock")
    outcome.result(timeout=0)


@pytest.mark.parametrize("kind", ["stream", "deadline"])
def test_collecting_abandoned_cleanup_during_release_frees_both_owners(
    kind: str, collecting_cleanup_registries: dict[str, _CollectingRegistry]
) -> None:
    registry = collecting_cleanup_registries[kind]

    async def scenario() -> None:
        abandoned = credential_boundary_module._ProviderStreamCleanupOwnership(
            asyncio.get_running_loop(), registry
        )
        ownership = _reserve_cleanup(kind)
        owners = registry[asyncio.get_running_loop()]
        owners.add(abandoned)
        _abandon_suspended_cleanup(abandoned)

        registry.armed = True
        credential_boundary_module.release_provider_stream_cleanup(ownership)

        assert not registry.armed
        assert not abandoned.reserved
        assert not owners

    _run_loop_without_deadlock(scenario)


@pytest.mark.parametrize("kind", ["stream", "deadline"])
def test_reservation_counts_after_nested_release_empties_its_owner_set(
    kind: str,
    collecting_cleanup_registries: dict[str, _CollectingRegistry],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        credential_boundary_module, "_MAX_OWNED_PROVIDER_STREAM_DEADLINE_CLEANUPS", 1
    )
    registry = collecting_cleanup_registries[kind]
    exhausted = ProviderStreamCapacityExhausted if kind == "stream" else RuntimeError

    async def scenario() -> None:
        abandoned = _reserve_cleanup(kind)
        _abandon_suspended_cleanup(abandoned)

        registry.armed = True
        ownership = _reserve_cleanup(kind)

        assert not registry.armed
        assert not abandoned.reserved
        with pytest.raises(exhausted, match="capacity is exhausted"):
            _reserve_cleanup(kind)
        ownership.release()
        _reserve_cleanup(kind).release()

    _run_loop_without_deadlock(scenario)
