"""A finished explicit compaction is published despite a slow renewal of its own claim."""

# ruff: noqa: F811
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from tests.core._explicit_compaction_fixtures import (
    UsageCompactionProvider,
    _create_profiled_session,
)
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,  # noqa: F401
    session_store_case,  # noqa: F401
)

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.context.base import (
    CheckpointCompactionContextPolicy,
    CompactionRequest,
    CompactionResult,
    ContextCompactor,
    ModelCompactor,
)
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.providers import ModelRequest
from cayu.runtime._compaction import explicit as _session_compaction
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.sessions.requests import CompactSessionRequest, RunRequest

_KEY = "compact-slow-renewal"

# Far more than the short time a stopped heartbeat gets to end.
_RENEWAL_SECONDS = 1.0

RenewalWrite = Callable[..., Awaitable[Any]]


class _Renewal:
    """How the store treats the first renewal of a running compaction's claim."""

    def __init__(self, behaviour: Callable[[_Renewal, RenewalWrite], Awaitable[Any]]) -> None:
        self.behaviour = behaviour
        self.started = asyncio.Event()
        #: Set when the compaction may finish.
        self.under_way = asyncio.Event()
        #: Lets a renewal that hangs go on.
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.failure: BaseException | None = None

    async def publish(self, publish: Callable[..., Awaitable[Any]], kwargs: dict[str, Any]) -> Any:
        if kwargs["events"] != [] or self.started.is_set():
            return await publish(**kwargs)
        # Past the commit guard the write can no longer be called back.
        kwargs["commit_guard"]()
        self.started.set()

        async def write(*, holding_s: float = 0.0) -> Any:
            transform = kwargs["operation_transform"]

            def held(*args: Any) -> Any:
                time.sleep(holding_s)
                return transform(*args)

            return await publish(**{**kwargs, "operation_transform": held})

        try:
            return await self.behaviour(self, write)
        except BaseException as failure:
            self.failure = failure
            raise
        finally:
            self.finished.set()

    async def end(self) -> None:
        self.release.set()
        if self.started.is_set():
            await self.finished.wait()


async def _open_slow_store(case: Any, renewal: _Renewal) -> Any:
    store: Any = await _open_store(case)
    publish = store.publish_session_operation_guarded_with_store_time

    async def slowed(session_id: str, **kwargs: Any) -> Any:
        return await renewal.publish(lambda **call: publish(session_id, **call), kwargs)

    store.publish_session_operation_guarded_with_store_time = slowed
    return store


class _WaitingCompactor(ContextCompactor):
    """Finishes its summary while the claim's renewal is under way."""

    def __init__(self, renewal: _Renewal) -> None:
        self.renewal = renewal

    def provider_budget_identity(self, _session: Any) -> None:
        return None

    async def compact(self, request: CompactionRequest) -> CompactionResult:
        await self.renewal.under_way.wait()
        return CompactionResult(summary="summary", covered_message_count=len(request.messages))


class _WaitingProvider(UsageCompactionProvider):
    """The same from a model, whose completion is written and renews the claim too."""

    def __init__(self, renewal: _Renewal) -> None:
        super().__init__()
        self.renewal = renewal

    async def stream(self, request: ModelRequest) -> Any:
        await self.renewal.under_way.wait()
        async for event in super().stream(request):
            yield event


async def _start(store: Any, compactor: ContextCompactor) -> tuple[str, Any]:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        context_policy=CheckpointCompactionContextPolicy(compactor=compactor, max_user_turns=1),
    )
    created = await _create_profiled_session(
        app,
        store,
        RunRequest(agent_name="assistant", session_id="sess_slow_renewal", messages=[]),
        identity=SessionIdentity(provider_name="fake", model="fake-model"),
    )
    transcript = [
        Message.text("user", "old request"),
        Message.text("assistant", "old answer"),
        Message.text("user", "current request"),
    ]
    await store.append_transcript_messages(created.id, transcript)
    completed = await store.update_status(created.id, SessionStatus.COMPLETED)

    async def collect() -> list[Event]:
        return [
            event
            async for event in app.compact_session(
                CompactSessionRequest(
                    session_id=created.id,
                    idempotency_key=_KEY,
                    expected_run_epoch=completed.run_epoch,
                    expected_transcript_cursor=len(transcript),
                )
            )
        ]

    return created.id, collect


async def _never_lands(renewal: _Renewal, write: RenewalWrite) -> Any:
    renewal.under_way.set()
    await renewal.release.wait()
    return await write()


async def _never_answers(renewal: _Renewal, write: RenewalWrite) -> Any:
    result = await write()
    renewal.under_way.set()
    await renewal.release.wait()
    return result


async def _never_lands_and_fails(renewal: _Renewal, _write: RenewalWrite) -> Any:
    renewal.under_way.set()
    await renewal.release.wait()
    raise ConnectionError("the store dropped the renewal")


async def _holds_the_store(renewal: _Renewal, write: RenewalWrite) -> Any:
    renewal.under_way.set()
    return await write(holding_s=_RENEWAL_SECONDS)


@pytest.fixture(autouse=True)
def _renews_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _session_compaction, "_SESSION_OPERATION_CLAIM_HEARTBEAT_INTERVAL_SECONDS", 0.01
    )


@pytest.mark.parametrize("by_model", [False, True])
@pytest.mark.parametrize(
    "behaviour", [_never_lands, _never_answers, _never_lands_and_fails, _holds_the_store]
)
def test_a_finished_compaction_is_published_while_a_renewal_is_open(
    session_store_case: Any, behaviour: Any, by_model: bool
) -> None:
    async def run() -> None:
        renewal = _Renewal(behaviour)
        store = await _open_slow_store(session_store_case, renewal)
        compactor = (
            ModelCompactor(provider=_WaitingProvider(renewal), model="summary-model")
            if by_model
            else _WaitingCompactor(renewal)
        )
        try:
            session_id, collect = await _start(store, compactor)
            # Far less than the claim's lease, which waiting for the renewal would take.
            events = await asyncio.wait_for(collect(), timeout=60)

            assert events[-1].type == EventType.SESSION_CHECKPOINTED
            assert (EventType.MODEL_COMPLETED in {event.type for event in events}) is by_model
            assert renewal.finished.is_set() is (behaviour is _holds_the_store)
            operation = await store.load_session_operation(session_id, _KEY)
            assert operation is not None
            assert operation["status"] == "completed"
            checkpoint = await store.load_checkpoint(session_id)

            # A renewal that lands after all changes nothing.
            await renewal.end()
            if behaviour is _never_lands:
                assert isinstance(
                    renewal.failure, _session_compaction.SessionCompactionAttemptSuperseded
                )
            assert await store.load_session_operation(session_id, _KEY) == operation
            assert await store.load_checkpoint(session_id) == checkpoint
        finally:
            await renewal.end()
            await _close_store(store)

    asyncio.run(run())


def test_a_claim_taken_over_meanwhile_is_not_published(session_store_case: Any) -> None:
    async def run() -> None:
        async def loses_the_claim(renewal: _Renewal, _write: RenewalWrite) -> Any:
            def take_over(_session: Any, checkpoint: Any, _now: Any) -> Any:
                record = checkpoint["session_operations"]["records"][_KEY]
                record["current_attempt_id"] = "another-attempt"
                return checkpoint

            await store.transform_checkpoint_with_store_time(session_id, take_over)
            renewal.under_way.set()
            await renewal.release.wait()
            raise ConnectionError("the store dropped the renewal")

        renewal = _Renewal(loses_the_claim)
        store = await _open_slow_store(session_store_case, renewal)
        try:
            session_id, collect = await _start(store, _WaitingCompactor(renewal))
            with pytest.raises(RuntimeError, match="superseded before publication"):
                await asyncio.wait_for(collect(), timeout=60)
            assert "context_compaction" not in (await store.load_checkpoint(session_id) or {})
        finally:
            await renewal.end()
            await _close_store(store)

    asyncio.run(run())
