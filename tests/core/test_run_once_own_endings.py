# ruff: noqa: F401, F811 (`world` is a fixture)
"""``run_once(attempts=N)`` starts another attempt only after an ending that says it may.

``NEXT`` and ``SAME`` are as in ``test_run_once_attempt_states``.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from tests.core.test_run_once_attempt_states import (
    BACKENDS,
    NEXT,
    SAME,
    _failed,
    _Post,
    _Script,
    world,
)
from tests.external_wait_support import CONTEXT, Policy, registration, reservation

from cayu import Message, ResumeRequest, RunRequest, SessionStatus
from cayu.budgets import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    InMemoryBudgetLedger,
    ModelPrice,
    PriceBook,
    RunLimits,
)
from cayu.deadlines import ExecutionDeadline
from cayu.environments import EnvironmentSpec
from cayu.environments.factory import EnvironmentFactory
from cayu.events import Event, EventType
from cayu.external_waits import ExternalEventWaits
from cayu.providers import ModelProviderError, ModelStreamEvent
from cayu.providers.operations import (
    ProviderOperationAdapter,
    ProviderOperationCancellationSupport,
    ProviderOperationConnection,
    ProviderOperationMode,
    ProviderOperationSnapshot,
    ProviderOperationState,
    ProviderOperationStatus,
)
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime._own_ending import _ENDED_REQUESTS, _lost_its_worker
from cayu.runtime._session_abandonment import (
    ABANDONED_SESSION_CHECKPOINT_KEY,
    abandoned_session_from_checkpoint,
    abandoned_session_record,
)
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.runtime.provider_operations import ProviderOperationInspectionStatus
from cayu.session_external_waits import SessionExternalWaitAdapter
from cayu.sessions import (
    EventQuery,
    RunOnceSessionNotFinished,
    run_once_attempt_id,
    run_to_completion,
)
from cayu.sessions._pending_tool_round_reader import pending_tool_round_from_checkpoint
from cayu.sessions._terminal_evidence import _INTERRUPTION_TYPES
from cayu.tasks import InMemoryTaskStore, TaskCreate
from cayu.tasks.session_wakes import deliver_session_wake
from cayu.tools.base import ToolResult

# Every ``interruption_type`` the runtime writes, with nothing else known of the session.
# A new type needs a decision here; until it has one, it is held.
INTERRUPTION_TYPES = {
    "limit_reached": NEXT,
    "operator_requested": SAME,
    "provider_operation_unavailable": SAME,
    "runtime_interrupted": SAME,  # Its reason decides, below.
    "tool_approval_required": SAME,
    "user_input_required": SAME,
    "waiting_on_child_action": SAME,
    "wake_scheduled": SAME,
}


def _interrupted(reason, expected, **payload):
    payload = {"interruption_type": "runtime_interrupted", "reason": reason, **payload}
    return pytest.param(EventType.SESSION_INTERRUPTED, payload, expected, id=f"stop: {reason}")


def _failure(name, expected, **payload):
    payload = {"error": "It broke.", "error_type": "RuntimeError", **payload}
    return pytest.param(EventType.SESSION_FAILED, payload, expected, id=f"failure: {name}")


OWN = {"failure_evidence": {"session_id": "<this session>"}}
# The payloads that the runtime's writers of a terminal event give it.
ENDINGS = [
    *(
        pytest.param(EventType.SESSION_INTERRUPTED, {"interruption_type": kind}, expected, id=kind)
        for kind, expected in {**INTERRUPTION_TYPES, "added_later": SAME}.items()
    ),
    _interrupted("event_stream_closed", NEXT, abandoned=True),
    _interrupted("task_cancellation_requested", NEXT, abandoned=True),
    _interrupted("application_shutdown", NEXT, abandoned=True),
    _interrupted("orphaned_session_reconciled", NEXT, recovered=True, orphan_reconciled=True),
    # The same words from whoever recovered it by hand.
    _interrupted("orphaned_session_reconciled", SAME, recovered=True),
    _interrupted(
        "terminal_event_evidence_repaired", SAME, recovered=True, terminal_evidence_repaired=True
    ),
    _interrupted("producer_completed_with_queued_messages", SAME),
    _interrupted("operator_model_outcome_unknown", SAME),
    _interrupted("Out of scope.", SAME, policy_metadata={}),  # A stop policy's own words,
    _interrupted("event_stream_closed", SAME),  # which can be anything.
    _failure("the run's own", NEXT, **OWN),
    _failure("of another session", SAME, failure_evidence={"session_id": "other"}),
    _failure("a stream deadline", SAME, provider_effect_outcome="unknown", **OWN),
    _failure("setting up a resumed run", SAME),
    _failure("workspace not finalized", SAME, failure_phase="workspace_finalize"),
    _failure("of an approved call", SAME, approval_id="approval"),
    _failure("ended by an operator", SAME, failure_type="provider_operation_unavailable"),
    _failure("model call given up by hand", SAME, reason="gone", terminalization_only=True),
    _failure("repaired evidence", SAME, terminal_evidence_repaired=True),
]


async def _held_or_next(made, expected) -> None:
    before = made.model.calls
    outcome = await made.ask()
    attempt = run_once_attempt_id(made.name, 2 if expected is NEXT else 1)
    assert (outcome.session_id, made.model.calls - before) == (attempt, int(expected is NEXT))


def test_every_interruption_type_has_a_decision() -> None:
    assert set(INTERRUPTION_TYPES) == _INTERRUPTION_TYPES


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("kind", "payload", "expected"), ENDINGS)
def test_what_the_terminal_event_says(kind, payload, expected, backend, world) -> None:
    async def scenario(world):
        await _failed(world)
        failed = [
            record.event
            for record in await world.store.query_events(EventQuery(session_id=world.name))
            if record.event.type == EventType.SESSION_FAILED
        ][-1]
        written = dict(payload)
        if written.get("failure_evidence") == OWN["failure_evidence"]:
            written["failure_evidence"] = {"session_id": world.name}
        if kind == EventType.SESSION_INTERRUPTED:
            await world.store.update_status(world.name, SessionStatus.INTERRUPTED)
        ending = Event(
            type=kind,
            session_id=world.name,
            interaction_id=failed.interaction_id,
            agent_name=failed.agent_name,
            payload=written,
        )
        await world.store.append_event(world.name, ending)
        await _held_or_next(world, expected)

    world(scenario, backend)


# What an inspection of the last model request may find. A new status needs a decision.
REQUESTS = {
    "synchronous": NEXT,
    "provider_operation_reconciled": NEXT,
    "provider_operation_in_progress": SAME,
    "reconnect_scheduled": SAME,
    "reconnect_in_progress": SAME,
    "provider_operation_unavailable": SAME,
    "ambiguous_submission": SAME,
    "fallback_retry": SAME,
}


def test_every_state_of_the_last_model_request_has_a_decision() -> None:
    assert set(REQUESTS) == {status.value for status in ProviderOperationInspectionStatus}
    assert {status for status, then in REQUESTS.items() if then is NEXT} == set(_ENDED_REQUESTS)


class _Metered(_Script):
    async def stream(self, request):
        async for event in super().stream(request):
            if event.type == "completed":
                usage = {"input_tokens": 500_000, "output_tokens": 0}
                event = ModelStreamEvent.completed({"finish_reason": "stop", "usage": usage})
            yield event


def test_a_request_cut_off_is_charged_once_before_the_next_attempt_reserves(world) -> None:
    step = BudgetReservation(max_input_tokens=1_000_000, max_output_tokens=0)
    prices = PriceBook(
        price_book_version="test",
        prices=(
            ModelPrice.fixed(
                provider_name="scripted",
                model="scripted-model",
                match="exact",
                input_per_million=Decimal(1),
                output_per_million=Decimal(1),
            ),
        ),
    )
    budget = BudgetLimit.usd("2.9", scope="app", pricing=prices, reservation=step)

    async def scenario(world):
        ledger = InMemoryBudgetLedger()
        policy = BudgetPolicy(limits=(budget,))
        world.build("block", script=_Metered, budget_policy=policy, budget_ledger=ledger)
        await world.start_and_cancel(world.model.started)

        async def total():
            [found] = (await ledger.total_reservations(scope="app", key=None)).limits
            return found.settled, found.reserved

        assert await total() == (1, 0)
        # Counted twice, the first request would leave no room for this one.
        outcome = await world.ask()
        assert (outcome.session_id, outcome.ok) == (run_once_attempt_id(world.name, 2), True)
        assert await total() == (Decimal("1.5"), 0)

    world(scenario, "memory")


# What is still open about a session whose run ended by itself.


async def _keeps_an_unknown_record(world) -> None:
    await _failed(world)
    await world.store.transform_checkpoint(
        world.name, lambda _, checkpoint: {**checkpoint, "added_later": {}}
    )


async def _has_a_queued_task(world) -> None:
    queue = InMemoryTaskStore()
    world.build("fail", task_store=queue)
    await world.ask(attempts=1)
    await queue.create_task(TaskCreate(task_id="job", type="job", session_id=world.name))


async def _has_a_running_child(world) -> None:
    world.build("fail", "block")
    await world.ask(attempts=1)
    child = RunRequest(
        agent_name="child",
        session_id=f"{world.name}-child",
        parent_session_id=world.name,
        messages=[Message.text("user", "Help.")],
    )
    world.tasks.append(asyncio.create_task(run_to_completion(world.app, child)))
    await world.model.started.wait()


async def _cut_off_before_its_external_wait_parked(world) -> None:
    # Continuations need one of the stores as it is, without this module's faults.
    world.store.__class__ = type(world.store).__base__
    world.build()
    await world.ask(attempts=1)
    waits = ExternalEventWaits(store=world.store, access_policy=Policy())
    waiting = registration(await waits.reserve_correlation(reservation(), context=CONTEXT))
    await waits.register(waiting, context=CONTEXT)
    parking = asyncio.Event()

    async def never_park(self, invocation):
        parking.set()
        await asyncio.Event().wait()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_ExternalExecutionToWait, "park", never_park)
        again = ResumeRequest(session_id=world.name, messages=[Message.text("user", "Submit it.")])
        adapter = SessionExternalWaitAdapter(world.app, waits)
        running = asyncio.create_task(adapter.resume_to_wait(again, waiting, context=CONTEXT))
        started = asyncio.create_task(parking.wait())
        await asyncio.wait({started, running}, return_when="FIRST_COMPLETED")
        if not started.done():
            await running
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
    await waits.aclose()
    assert (await world.ends())[-1] == (EventType.SESSION_INTERRUPTED, "runtime_interrupted")
    checkpoint = await world.store.load_checkpoint(world.name)
    assert checkpoint["session_continuations"]["entries"][0]["state"] == "ARMING"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "arrange",
    [
        _keeps_an_unknown_record,
        _has_a_queued_task,
        _has_a_running_child,
        _cut_off_before_its_external_wait_parked,
    ],
)
def test_something_is_still_open(arrange, backend, world) -> None:
    async def scenario(world):
        await arrange(world)
        await _held_or_next(world, SAME)

    world(scenario, backend)


def test_an_abandonment_record_must_say_that_nobody_asked_for_a_stop() -> None:
    def record(**fields):
        made = abandoned_session_record(
            **{
                "reason": "orphaned_session_reconciled",
                "metadata": {},
                "tool_round": {},
                "unknown_tool_calls": [],
                "stop_requested": False,
                **fields,
            }
        )
        return abandoned_session_from_checkpoint({ABANDONED_SESSION_CHECKPOINT_KEY: made})

    assert _lost_its_worker(record())
    assert not _lost_its_worker(record(stop_requested=True))
    assert not _lost_its_worker(record(stop_requested=None))  # Written by an older release.
    assert not _lost_its_worker(record(closed={}, open_below=[]))  # Closed by a person.
    assert not _lost_its_worker(record(unknown_tool_calls=[{"tool_call_id": "call-1"}]))


# Endings that a real run reaches: its environment, and requests that run at the provider.


class _BrokenFactory(EnvironmentFactory):
    async def create(self, request):
        raise RuntimeError("No room.")


class _Background(_Script):
    """Runs its requests at the provider: they go on when the connection breaks."""

    provider_operation_mode = ProviderOperationMode.BACKGROUND
    cancels_as = None

    @property
    def provider_operations(self):
        return _Operations(self)


class _Operations(ProviderOperationAdapter):
    def __init__(self, script) -> None:
        self.script = script

    async def start(self, request):
        if self.script.steps[:1] == ["unanswered"]:
            self.script.calls += 1
            self.script.steps.pop(0)
            raise TimeoutError("The submission was not acknowledged.")

        async def events():
            if self.script.steps[:1] == ["cut"]:
                self.script.calls += 1
                self.script.steps.pop(0)
                raise ModelProviderError("Disconnected.", provider="scripted", retryable=False)
            cursor = 0
            async for event in self.script.stream(request):
                cursor += 1
                fields = event.model_dump()
                yield ModelStreamEvent(**{**fields, "recovery_metadata": {"cursor": cursor}})

        return ProviderOperationConnection(
            state=ProviderOperationState(
                operation_id=f"op-{self.script.calls}",
                stream_protocol="scripted-v1",
                recovery_metadata={"cursor": 0},
            ),
            status=ProviderOperationStatus.IN_PROGRESS,
            events=events(),
        )

    async def retrieve(self, state):
        raise ModelProviderError("Unreachable.", provider="scripted", retryable=False)

    async def reconnect(self, state):
        raise ModelProviderError("Unreachable.", provider="scripted", retryable=False)

    @property
    def cancellation_support(self):
        return ProviderOperationCancellationSupport.SUPPORTED

    async def cancel(self, state):
        if self.script.cancels_as is None:
            raise ModelProviderError("Unreachable.", provider="scripted", retryable=False)
        return ProviderOperationSnapshot(state=state, status=self.script.cancels_as)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "cancels_as",
    # With None the cancel request fails too, so the request may still be running.
    [None, *ProviderOperationStatus],
)
def test_a_background_model_request_cut_off_by_its_caller(cancels_as, backend, world) -> None:
    async def scenario(world):
        world.build("block", script=_Background)
        world.model.cancels_as = cancels_as
        await world.start_and_cancel(world.model.started)
        await _held_or_next(world, SAME)

    world(scenario, backend)


ONE_CALL = {"limits": RunLimits(max_tool_calls=1)}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("steps", "limits", "ends", "expected"),
    [
        pytest.param(
            ["unanswered"], {}, SessionStatus.INTERRUPTED, SAME, id="submission not acknowledged"
        ),
        pytest.param(["cut"], {}, SessionStatus.FAILED, SAME, id="stream broke after the start"),
        pytest.param(["post", "post"], ONE_CALL, SessionStatus.INTERRUPTED, NEXT, id="answered"),
    ],
)
def test_a_background_model_request(steps, limits, ends, expected, backend, world) -> None:
    async def scenario(world):
        world.build(*steps, script=_Background)
        first = await world.ask(attempts=1, **limits)
        assert first.status == ends, first.error
        await _held_or_next(world, expected)

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_environment_that_could_not_be_made(backend, world) -> None:
    async def scenario(world):
        world.build()
        world.app.register_environment_factory(
            EnvironmentSpec(name="box"), _BrokenFactory(), default=True
        )
        first = await world.ask(attempts=1)
        assert first.status is SessionStatus.FAILED and world.model.calls == 0
        world.build()
        # It may have made one before it failed, and has no record that says so.
        await _held_or_next(world, SAME)

    world(scenario, backend)


# The evidence takes several reads, and the session can move between them.


@pytest.mark.parametrize(
    "read", ["last_run_once_attempt", "load", "query_events", "load_checkpoint"]
)
def test_a_wake_delivered_between_the_reads(read, world) -> None:
    async def scenario(world):
        now = datetime.now(UTC)
        clock = [now]
        world.build(
            "sleep_until",
            "block",
            task_store=InMemoryTaskStore(clock=lambda: clock[0]),
            clock=lambda: clock[0],
        )
        await world.ask(attempts=1)
        checkpoint = await world.store.load_checkpoint(world.name)
        wake = checkpoint["pending_wake"]["continuation"]["input_id"]
        clock[0] = now + timedelta(days=2)
        reading = getattr(world.store, read)

        async def read_then_wake(*args, **kwargs):
            found = await reading(*args, **kwargs)
            delattr(world.store, read)
            delivery = deliver_session_wake(world.app, session_id=world.name, wake_id=wake)
            world.tasks.append(asyncio.create_task(delivery))
            started = asyncio.create_task(world.model.started.wait())
            await asyncio.wait({started, world.tasks[-1]}, return_when="FIRST_COMPLETED")
            assert started.done(), world.tasks[-1]
            return found

        setattr(world.store, read, read_then_wake)
        try:
            assert (await world.ask()).session_id == world.name
        except RunOnceSessionNotFinished as refused:
            assert refused.session_id == world.name
        if getattr(world.store, read) == reading:  # The wake was delivered in that call.
            assert world.model.calls == 2
        assert await world.store.load(run_once_attempt_id(world.name, 2)) is None

    world(scenario, "memory")


# A deadline or a time limit that passes while the attempt is in a tool call.


class _Slow(_Post):
    how = "never answers"

    async def run(self, ctx, args):
        self.started.set()
        if self.how is None:
            return ToolResult(content="Posted.")
        until = time.monotonic() + self.seconds
        while self.how != "ignores it" or time.monotonic() < until:
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                if self.how == "never answers":
                    raise
                if self.how == "reports an error":
                    return ToolResult(content="Stopped.", is_error=True)
        return ToolResult(content="Posted.")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("limit", ["deadline", "elapsed time"])
@pytest.mark.parametrize(
    ("effect", "how", "expected"),
    [
        ("external", "never answers", SAME),
        ("idempotent", "never answers", NEXT),
        ("none", "never answers", NEXT),
        # Its effect record holds the outcome.
        ("external", "ignores it", NEXT),
        ("external", "reports an error", NEXT),
    ],
)
def test_a_limit_passes_in_a_tool_call(effect, how, expected, limit, backend, world) -> None:
    async def scenario(world):
        name = world.name
        for seconds in (1, 4, 16):
            world.name = f"{name}-{seconds}"
            world.build("post", effect=effect, post=_Slow)
            world.post.how, world.post.seconds = how, seconds + 2
            options = (
                {"execution_deadline": ExecutionDeadline.after(seconds)}
                if limit == "deadline"
                else {"limits": RunLimits(max_elapsed_seconds=seconds)}
            )
            first = await world.ask(attempts=1, **options)
            if world.post.started.is_set():
                break
        # A limit that passes earlier proves nothing about the call: see the next test.
        assert world.post.started.is_set() and not first.ok
        world.post.how = None
        await _held_or_next(world, expected)

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reached", ["prepared", "executing"])
def test_a_deadline_passes_before_the_tool_is_called(reached, backend, world) -> None:
    async def effect(store, name):
        held = pending_tool_round_from_checkpoint(await store.load_checkpoint(name))
        if held is None:
            return None
        return await ToolEffectStateOwner(store).resolve_call(
            await store.load(name),
            tool_round_id=held.tool_round_id,
            tool_call_id=held.tool_calls[0].tool_call_id,
        )

    async def scenario(world):
        publish, name, hit = world.store.publish_session_operation, world.name, []

        async def publish_then_wait(*args, **kwargs):
            published = await publish(*args, **kwargs)
            record = None if hit else await effect(world.store, world.name)
            if record is not None and record.state == reached:
                hit.append(record.state)
                await asyncio.sleep(seconds + 1)
            return published

        world.store.publish_session_operation = publish_then_wait
        for seconds in (1, 4, 16):
            world.name = f"{name}-{seconds}"
            world.build("post")
            await world.ask(attempts=1, execution_deadline=ExecutionDeadline.after(seconds))
            if hit:
                break
        world.store.publish_session_operation = publish
        assert hit and not world.post.started.is_set()
        await _held_or_next(world, SAME)

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_deadline_that_passed_before_the_session_existed_uses_no_attempt(
    backend,
    world,
) -> None:
    async def scenario(world):
        world.build("post")
        await world.ask(execution_deadline=ExecutionDeadline.after(0))
        assert await world.store.load(world.name) is None and world.model.calls == 0
        outcome = await world.ask()
        assert outcome.ok and outcome.session_id == world.name and world.model.calls == 2

    world(scenario, backend)
