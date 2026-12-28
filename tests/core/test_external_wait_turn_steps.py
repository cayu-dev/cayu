"""What recovering a turn's external wait does, by its last model step and by what ended it.

Every case is a turn that lost its process or its store before it was parked, or while it was.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from decimal import Decimal

import pytest
from tests.core.test_external_wait_hosting import WORKER, _reserve
from tests.core.test_external_waits_in_tasks import _session_id
from tests.core.test_external_waits_in_tasks_recovery import _Lookup, hosted

from cayu import Message, RunRequest
from cayu.budgets.base import BudgetLimit
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.budgets.run_limits import RunLimits
from cayu.context import StructuredOutputSpec
from cayu.deadlines import ExecutionDeadline
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.providers import (
    ModelStreamEvent,
    ProviderOperationAdapter,
    ProviderOperationCancellationSupport,
    ProviderOperationConnection,
    ProviderOperationMalformedError,
    ProviderOperationMode,
    ProviderOperationRecoveryMetadata,
    ProviderOperationSnapshot,
    ProviderOperationStartIdempotencySupport,
    ProviderOperationState,
    ProviderOperationStatus,
)
from cayu.runtime._checkpoint_store import _RuntimeCheckpointSessionStore
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime._external_wait_binding import load_prepared_continuation
from cayu.sessions._invocation_lifecycle import ReleaseInvocationCommand
from cayu.sessions.external_waits import ExternalWaitUnavailable
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tools.catalogue import STRUCTURED_OUTPUT_TOOL_NAME

_TASK = "job-1"
_SESSION = _session_id(_TASK)

#: What the first model step says. The last three ask for a structured output: "wrong" may be
#: repaired and "last wrong" may not.
_ANSWERS = {
    "final": ("Done.", {"finish_reason": "stop"}),
    "paused": ("Still looking.", {"finish_reason": "stop", "end_turn": False}),
    "filtered": ("Half an", {"finish_reason": "content_filter"}),
    "valid": ('{"answer":"OK"}', {"finish_reason": "stop"}),
    "wrong": ("{}", {"finish_reason": "stop"}),
    "last wrong": ("{}", {"finish_reason": "stop"}),
}
_CHECKED = ("valid", "wrong", "last wrong")

_PARKED = "parked"  # The answer it has reaches the wait, and the model isn't called.
_GOES_ON = "goes on"  # The model is called for the step that was asked for, and it is parked.
_LEFT = "left"  # Nothing is written, however often recovery is tried.

_ALL = ("person", "cancelled", "error")

#: How far the turn got, what its step said, what ended it, and what recovery does.
_CASES = [
    # The model's step was reserved, or not even that, and it wasn't called.
    *((reached, "final", ends, _LEFT) for reached in ("unreserved", "unsent") for ends in _ALL),
    # The model was called and its step has nothing stored.
    *(("asked", "final", ends, _LEFT) for ends in _ALL),
    # The step is stored complete, but not published yet.
    *(("stored", answer, ends, _PARKED) for answer in ("final", "valid") for ends in _ALL),
    *(("stored", answer, ends, _LEFT) for answer in ("filtered", "last wrong") for ends in _ALL),
    *(("stored", answer, "cancelled", _GOES_ON) for answer in ("paused", "wrong")),
    *(
        ("stored", answer, ends, _LEFT)
        for answer in ("paused", "wrong")
        for ends in ("person", "error")
    ),
    # The step is published, and its structured output isn't checked yet.
    *(("unchecked", "valid", ends, _PARKED) for ends in _ALL),
    *(("unchecked", "last wrong", ends, _LEFT) for ends in _ALL),
    ("unchecked", "wrong", "cancelled", _GOES_ON),
    ("unchecked", "wrong", "person", _LEFT),
    ("unchecked", "wrong", "error", _LEFT),
    # The step is published and only the parking is left.
    *(("published", answer, ends, _PARKED) for answer in ("final", "valid") for ends in _ALL),
    *(("published", "filtered", ends, _LEFT) for ends in _ALL),
    # Its structured output was wrong for the last time, which fails the turn by itself.
    ("published", "last wrong", "error", _LEFT),
    # The step is published, and the one it asked for wasn't dispatched or didn't answer.
    ("published", "paused", "cancelled", _GOES_ON),
    ("published", "paused", "person", _LEFT),
    ("published", "paused", "error", _LEFT),
    *(("published", "wrong", ends, _LEFT) for ends in _ALL),
    # It is parked already and its session wasn't released: whatever the step said.
    *(("parked", answer, ends, _PARKED) for answer in ("final", "filtered") for ends in _ALL),
    # A limit of its own ended it. Recovery has the same limit and counts what was used.
    *(("published", answer, "limit", _LEFT) for answer in ("final", "paused", "valid", "wrong")),
]


@pytest.mark.parametrize("closed_round", [False, True], ids=["first_step", "after_a_tool_round"])
@pytest.mark.parametrize(
    ("reached", "answer", "ends", "expected"),
    _CASES,
    ids=["-".join(case).replace(" ", "_") for case in _CASES],
)
def test_the_turns_stored_step_and_what_ended_it_decide(
    reached, answer, ends, expected, closed_round, tmp_path, request
):
    if closed_round and reached in {"unreserved", "unsent", "asked"} and ends == "cancelled":
        # The turn gave up the step that the closed round asked for, so it is asked for again.
        expected = _GOES_ON
    asyncio.run(
        asyncio.wait_for(
            _case(reached, answer, ends, expected, closed_round, tmp_path, request), 120
        )
    )


async def _case(reached, answer, ends, expected, closed_round, tmp_path, request):
    text, completed = _ANSWERS[answer]
    first = [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({**completed, "usage": {"input_tokens": 5, "output_tokens": 5}}),
    ]
    checked = answer in _CHECKED
    then = [
        ModelStreamEvent.text_delta(_ANSWERS["valid" if checked else "final"][0]),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]
    steps = [_lookup(), first, then] if closed_round else [first, then]
    if reached in {"unreserved", "unsent"}:
        steps.remove(first)
    provider = ScriptedModelProvider(steps, supports_native_structured_output=checked)
    spec = StructuredOutputSpec(
        json_schema={
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
        strategy="native",
        max_retries=0 if answer == "last wrong" else 2,
    )
    async with hosted("memory", tmp_path, request, provider=provider, tools=[_Lookup()]) as (
        clock,
        app,
        hosting,
        scope,
        _,
    ):
        correlation, registration = await _reserve(
            hosting, scope, key=_TASK, deadline=clock() + timedelta(days=30)
        )
        await hosting.register(registration, context=WORKER)
        turn = RunRequest(
            agent_name="root",
            session_id=_SESSION,
            messages=[Message.text("user", "Answer.")],
            structured_output=spec if checked else None,
            limits=RunLimits(max_total_tokens=1) if ends == "limit" else RunLimits(),
        )
        calls = await _run_until(
            reached, ends, app, hosting, registration, provider, turn, 1 + closed_round
        )

        async def ticket():
            wait = await app.session_store._read_external_wait(
                correlation.request.scope, correlation.request.correlation_key
            )
            return (await load_prepared_continuation(app.session_store, wait.continuation)).ticket

        async def stored():
            return (
                await app.session_store.load(_SESSION),
                len(await app.session_store.load_events(_SESSION)),
                await app.session_store.load_active_model_completion_stage(_SESSION),
            )

        assert (await ticket()).state == ("WAITING" if reached == "parked" else "ARMING")
        before, called = await stored(), len(calls)
        for poll in range(3):
            clock.advance(3600)
            recover = hosting.adapter.recover_to_wait(
                registration, context=WORKER, inactive_for_seconds=0
            )
            if expected == _LEFT:
                with pytest.raises(ExternalWaitUnavailable):
                    await recover
                assert await stored() == before
            else:
                await recover
                assert (await ticket()).state == "WAITING"
                # Only the first time has something to do. A failed session that was parked and
                # not released is released first, and taken over the second time.
                if poll > (reached == "parked" and ends == "error"):
                    assert await stored() == before
                before = await stored()
            assert len(calls) - called == (1 if expected == _GOES_ON else 0)


def _lookup():
    """A step whose tool call is answered before the step that the turn ends at."""
    return [
        ModelStreamEvent.tool_call(name="lookup", arguments={}, id="call-1"),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


async def _run_until(reached, ends, app, hosting, registration, provider, turn, step=1):
    """Run the turn, end it when its ``step`` got as far as ``reached``; return its model calls."""
    calls, stream = [], provider.stream
    stopped, release = asyncio.Event(), asyncio.Event()
    promoted = []
    promote = _RuntimeCheckpointSessionStore.promote_model_completion_stage
    prepare = InMemorySessionStore.prepare_model_completion_stage
    prepare_routed = InMemorySessionStore._prepare_model_completion_stage_with_failover
    dispatched = InMemorySessionStore.mark_model_completion_stage_dispatched
    reserved, sent = [], []
    apply = _RuntimeCheckpointSessionStore.apply_invocation_lifecycle_command
    park, emit = _ExternalExecutionToWait.park, RuntimeEventWriter.emit

    async def end_here():
        if ends == "limit":
            return
        if ends == "error":
            raise ConnectionError("the store is away")
        stopped.set()
        if reached == "stored":
            # Publishing isn't cancelled half way, so it fails once the turn was told to end.
            await release.wait()
            raise ConnectionError("the store is away")
        await asyncio.Event().wait()

    async def model(model_request):
        calls.append(model_request)
        if len(calls) == (step if reached == "asked" else step + 1):
            await end_here()
        async for event in stream(model_request):
            yield event

    async def before_publishing(self, *args, **kwargs):
        promoted.append(None)
        if len(promoted) == step:
            await end_here()
        return await promote(self, *args, **kwargs)

    def at_its_step(seen, then):
        async def before(self, *args, **kwargs):
            seen.append(None)
            if len(seen) == step:
                await end_here()
            return await then(self, *args, **kwargs)

        return before

    async def before_the_check(self, event, *args, **kwargs):
        if event.type is EventType.STRUCTURED_OUTPUT_VALIDATING:
            await end_here()
        return await emit(self, event, *args, **kwargs)

    async def around_parking(self, *args, **kwargs):
        if reached == "parked":
            await park(self, *args, **kwargs)
        await end_here()
        return await park(self, *args, **kwargs)

    async def no_release(self, command):
        if isinstance(command, ReleaseInvocationCommand):
            raise ConnectionError("the store is away")
        return await apply(self, command)

    provider.stream = model
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(_ExternalExecutionToWait, "park", around_parking)
        store = _RuntimeCheckpointSessionStore
        if reached == "stored":
            patched.setattr(store, "promote_model_completion_stage", before_publishing)
        elif reached == "unreserved":
            patched.setattr(
                InMemorySessionStore,
                "prepare_model_completion_stage",
                at_its_step(reserved, prepare),
            )
            patched.setattr(
                InMemorySessionStore,
                "_prepare_model_completion_stage_with_failover",
                at_its_step(reserved, prepare_routed),
            )
        elif reached == "unsent":
            patched.setattr(
                InMemorySessionStore,
                "mark_model_completion_stage_dispatched",
                at_its_step(sent, dispatched),
            )
        elif reached == "unchecked":
            patched.setattr(RuntimeEventWriter, "emit", before_the_check)
        elif reached == "parked":
            patched.setattr(store, "apply_invocation_lifecycle_command", no_release)
        run = asyncio.ensure_future(hosting.run_to_wait(turn, registration, context=WORKER))
        waiting = asyncio.ensure_future(stopped.wait())
        await asyncio.wait({run, waiting}, timeout=60, return_when=asyncio.FIRST_COMPLETED)
        waiting.cancel()
        if not run.done():
            if ends == "person":
                interrupt = asyncio.ensure_future(_interrupt(app))
                await asyncio.sleep(0)
                asyncio.get_running_loop().call_later(0.2, release.set)
                await asyncio.gather(interrupt, return_exceptions=True)
                await asyncio.wait({run}, timeout=5)
            run.cancel()
            release.set()
        [error] = await asyncio.gather(run, return_exceptions=True)
        assert isinstance(error, BaseException)
    provider.stream = _counting(calls, stream)
    return calls


def _counting(calls, stream):
    async def model(model_request):
        calls.append(model_request)
        async for event in stream(model_request):
            yield event

    return model


async def _interrupt(app):
    async for _ in app.interrupt_session(
        InterruptSessionRequest(session_id=_SESSION, reason="No longer needed.")
    ):
        pass


class _Background(ProviderOperationAdapter):
    """An operation that says nothing while it runs, and answers when asked later."""

    def __init__(self, *, starts, cancels, reply, lookups):
        self.connected, self.asked = asyncio.Event(), 0
        self.starts, self.cancels, self.cancelled = starts, cancels, False
        self.reply, self.lookups = reply, lookups

    def _connection(self, events):
        return ProviderOperationConnection(
            state=ProviderOperationState(operation_id="operation-1", stream_protocol="example-v1"),
            status=ProviderOperationStatus.IN_PROGRESS,
            events=events,
        )

    async def start(self, request):
        if self.lookups:
            self.lookups -= 1

            async def lookup():
                for cursor, event in enumerate(_lookup()):
                    yield event.model_copy(
                        update={
                            "recovery_metadata": ProviderOperationRecoveryMetadata(cursor=cursor)
                        }
                    )

            connection = self._connection(lookup())
            state = connection.state.model_copy(update={"operation_id": "operation-0"})
            return ProviderOperationConnection(
                state=state, status=connection.status, events=connection.events
            )
        if self.starts is not True:
            # Accepted, perhaps, and its id never arrives.
            self.connected.set()
            await asyncio.Event().wait()

        async def events():
            self.connected.set()
            await asyncio.Event().wait()
            yield

        return self._connection(events())

    @property
    def start_idempotency_support(self):
        support = ProviderOperationStartIdempotencySupport
        return support.EXACT if self.starts == "by key" else support.UNSUPPORTED

    async def recover_start(self, request):
        if self.reply != "completed":
            self.asked += 1
            self._fail()

        async def nothing():
            return
            yield

        return self._connection(nothing())

    def _fail(self):
        if self.reply == "malformed":
            raise ProviderOperationMalformedError("not an operation")
        raise ConnectionError("the provider is away")

    async def retrieve(self, state):
        self.asked += 1
        if self.reply in {"malformed", "away"}:
            self._fail()
        status = ProviderOperationStatus("cancelled" if self.cancelled else self.reply)
        done = status is ProviderOperationStatus.COMPLETED
        return ProviderOperationSnapshot(
            state=state, status=status, events=tuple(_final()) if done else ()
        )

    async def reconnect(self, state):
        raise ConnectionError("the provider is away")

    @property
    def cancellation_support(self):
        support = ProviderOperationCancellationSupport
        return support.SUPPORTED if self.cancels else support.UNSUPPORTED

    async def cancel(self, state):
        self.cancelled = self.cancels != "away"
        if self.cancels != "yes":
            raise ConnectionError("the provider is away")
        return ProviderOperationSnapshot(state=state, status=ProviderOperationStatus.CANCELLED)


def _final():
    return [
        ModelStreamEvent.text_delta("Done."),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


class _BackgroundProvider(ScriptedModelProvider):
    provider_operation_mode = ProviderOperationMode.BACKGROUND
    provider_operations = None


_ONCE = "once"  # The provider is asked one time, and its reply ends it: left from then on.
_EACH = "each"  # Only asking again can tell, so every poll asks and writes what it learnt.


@pytest.mark.parametrize("closed_round", [False, True], ids=["first_step", "after_a_tool_round"])
@pytest.mark.parametrize(
    ("starts", "cancels", "reply", "expected"),
    [
        # What the turn's own cancellation did to the operation.
        (True, "", "completed", _PARKED),
        (True, "yes", "completed", _LEFT),
        (True, "away", "completed", _PARKED),
        (True, "unconfirmed", "completed", _ONCE),
        # What the provider says of one that nobody cancelled.
        (True, "", "cancelled", _ONCE),
        (True, "", "expired", _ONCE),
        (True, "", "failed", _ONCE),
        (True, "", "malformed", _EACH),
        (True, "", "in_progress", _EACH),
        (True, "", "away", _EACH),
        # Its id never arrived, and the provider may find it by the key of its start.
        (False, "", "completed", _LEFT),
        ("by key", "", "completed", _PARKED),
        ("by key", "", "malformed", _EACH),
        ("by key", "", "away", _EACH),
        # Recovery doesn't take a native structured output from the provider.
        (True, "", "native", _LEFT),
        ("by key", "", "native", _LEFT),
    ],
)
def test_recovery_asks_the_provider_for_an_answer_that_only_it_has(
    starts, cancels, reply, expected, closed_round, tmp_path, request
):
    async def scenario():
        native = reply == "native"
        provider = _BackgroundProvider([], supports_native_structured_output=native)
        provider.provider_operations = background = _Background(
            starts=starts,
            cancels=cancels,
            reply="completed" if native else reply,
            lookups=int(closed_round),
        )
        async with hosted("memory", tmp_path, request, provider=provider, tools=[_Lookup()]) as (
            clock,
            app,
            hosting,
            scope,
            _,
        ):
            correlation, registration = await _reserve(
                hosting, scope, key=_TASK, deadline=clock() + timedelta(days=30)
            )
            await hosting.register(registration, context=WORKER)
            turn = RunRequest(
                agent_name="root",
                session_id=_SESSION,
                messages=[Message.text("user", "Answer.")],
                structured_output=(
                    StructuredOutputSpec(json_schema={"type": "object"}, strategy="native")
                    if native
                    else None
                ),
            )
            run = asyncio.ensure_future(hosting.run_to_wait(turn, registration, context=WORKER))
            await asyncio.wait_for(background.connected.wait(), 60)
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
            assert background.cancelled is (cancels in {"yes", "unconfirmed"})
            assert background.asked == 0

            async def stored():
                return (
                    await app.session_store.load(_SESSION),
                    len(await app.session_store.load_events(_SESSION)),
                )

            before = await stored()
            for poll in range(3):
                clock.advance(3600)
                recover = hosting.adapter.recover_to_wait(
                    registration, context=WORKER, inactive_for_seconds=0
                )
                if expected == _PARKED:
                    await recover
                else:
                    with pytest.raises(ExternalWaitUnavailable):
                        await recover
                after = await stored()
                assert after[0].status.value == "interrupted"
                if expected == _EACH:
                    assert after[1] > before[1]
                elif poll or expected == _LEFT:
                    assert after == before
                before = after
                assert background.asked == (
                    poll + 1 if expected == _EACH else 0 if expected == _LEFT else 1
                )
            wait = await app.session_store._read_external_wait(
                correlation.request.scope, correlation.request.correlation_key
            )
            prepared = await load_prepared_continuation(app.session_store, wait.continuation)
            assert prepared.ticket.state == ("WAITING" if expected == _PARKED else "ARMING")

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("answer", ["final", "paused"])
def test_a_spent_budget_is_tried_again_by_every_poll(answer, tmp_path, request):
    """A budget may be raised or start a new period, so its turn is not refused for good."""

    async def scenario():
        text, completed = _ANSWERS[answer]
        used = {"input_tokens": 1000, "output_tokens": 1000}
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.text_delta(text),
                    ModelStreamEvent.completed({**completed, "usage": used}),
                ]
            ]
        )
        async with hosted("memory", tmp_path, request, provider=provider) as (
            clock,
            app,
            hosting,
            scope,
            _,
        ):
            _, registration = await _reserve(
                hosting, scope, key=_TASK, deadline=clock() + timedelta(days=30)
            )
            await hosting.register(registration, context=WORKER)
            price = ModelPrice.fixed(
                provider_name="scripted",
                model="model",
                input_per_million=Decimal(1),
                output_per_million=Decimal(1),
            )
            turn = RunRequest(
                agent_name="root",
                session_id=_SESSION,
                messages=[Message.text("user", "Answer.")],
                budget_limits=(
                    BudgetLimit(
                        max_estimated_cost=Decimal("0.000001"),
                        pricing=PriceBook(prices=(price,)),
                    ),
                ),
            )
            with pytest.raises(ExternalWaitUnavailable):
                await hosting.run_to_wait(turn, registration, context=WORKER)
            for _ in range(3):
                before = len(await app.session_store.load_events(_SESSION))
                clock.advance(3600)
                with pytest.raises(ExternalWaitUnavailable):
                    await hosting.adapter.recover_to_wait(
                        registration, context=WORKER, inactive_for_seconds=0
                    )
                assert len(await app.session_store.load_events(_SESSION)) > before
                assert (await app.session_store.load(_SESSION)).status.value == "interrupted"
            assert len(provider.requests) == 1

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize(
    ("max_retries", "max_steps", "calls"),
    # The turn had two answers that were wrong, the second not judged yet. One that was
    # submitted through the tool isn't repaired after a recovery at all.
    [(1, 8, 2), (5, 2, 2), (2, 8, 3)],
    ids=["last_repair", "last_step", "one_repair_left"],
)
@pytest.mark.parametrize(
    ("strategy", "reached"), [("native", "stored"), ("native", "unchecked"), ("tool", "stored")]
)
def test_recovery_counts_the_repairs_and_steps_the_turn_had(
    strategy, reached, max_retries, max_steps, calls, tmp_path, request
):
    def wrong(number):
        said = (
            ModelStreamEvent.text_delta("{}")
            if strategy == "native"
            else ModelStreamEvent.tool_call(
                id=f"answer-{number}", name=STRUCTURED_OUTPUT_TOOL_NAME, arguments={"output": {}}
            )
        )
        return [said, ModelStreamEvent.completed({"finish_reason": "stop"})]

    async def scenario():
        provider = ScriptedModelProvider(
            [wrong(number) for number in range(5)],
            supports_native_structured_output=strategy == "native",
        )
        turn = RunRequest(
            agent_name="root",
            session_id=_SESSION,
            messages=[Message.text("user", "Answer.")],
            structured_output=StructuredOutputSpec(
                json_schema={"type": "object", "required": ["answer"]},
                strategy=strategy,
                max_retries=max_retries,
            ),
            max_steps=max_steps,
        )
        async with hosted("memory", tmp_path, request, provider=provider) as (
            clock,
            _app,
            hosting,
            scope,
            _,
        ):
            _, registration = await _reserve(
                hosting, scope, key=_TASK, deadline=clock() + timedelta(days=30)
            )
            await hosting.register(registration, context=WORKER)
            await _end_second_answer(reached, hosting, registration, turn)
            assert len(provider.requests) == 2
            for _ in range(3):
                clock.advance(3600)
                with pytest.raises(Exception) as refused:
                    await hosting.adapter.recover_to_wait(
                        registration, context=WORKER, inactive_for_seconds=0
                    )
                assert len(provider.requests) == (calls if strategy == "native" else 2)
            assert refused.type is ExternalWaitUnavailable

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("answer", ["final", "paused"])
def test_a_turn_whose_deadline_has_passed_is_left_alone(answer, tmp_path, request):
    async def scenario():
        text, completed = _ANSWERS[answer]
        provider = ScriptedModelProvider(
            [[ModelStreamEvent.text_delta(text), ModelStreamEvent.completed(completed)]]
        )
        async with hosted("memory", tmp_path, request, provider=provider) as (
            clock,
            app,
            hosting,
            scope,
            _,
        ):
            _, registration = await _reserve(
                hosting, scope, key=_TASK, deadline=clock() + timedelta(days=30)
            )
            await hosting.register(registration, context=WORKER)
            limit = ExecutionDeadline.after(3600)
            turn = RunRequest(
                agent_name="root",
                session_id=_SESSION,
                messages=[Message.text("user", "Answer.")],
                execution_deadline=limit,
            )
            calls = await _run_until(
                "published", "cancelled", app, hosting, registration, provider, turn
            )
            called = len(calls)
            before = await app.session_store.load(_SESSION)
            events = len(await app.session_store.load_events(_SESSION))
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(ExecutionDeadline, "remaining_seconds", _none_left)
                for _ in range(2):
                    clock.advance(3600)
                    with pytest.raises(ExternalWaitUnavailable, match="deadline"):
                        await hosting.adapter.recover_to_wait(
                            registration, context=WORKER, inactive_for_seconds=0
                        )
                    assert await app.session_store.load(_SESSION) == before
                    assert len(await app.session_store.load_events(_SESSION)) == events
            assert len(calls) == called

    asyncio.run(asyncio.wait_for(scenario(), 120))


def _none_left(deadline):
    return None if deadline.expires_at is None else 0.0


async def _end_second_answer(reached, hosting, registration, turn):
    """Cancel the turn when it is about to publish, or to check, its second answer."""
    seen, stopped, release = [], asyncio.Event(), asyncio.Event()
    promote = _RuntimeCheckpointSessionStore.promote_model_completion_stage
    emit = RuntimeEventWriter.emit

    async def at_the_second():
        seen.append(None)
        if len(seen) == 2:
            stopped.set()
            await release.wait()
            raise ConnectionError("the store is away")

    async def before_publishing(self, *args, **kwargs):
        await at_the_second()
        return await promote(self, *args, **kwargs)

    async def before_the_check(self, event, *args, **kwargs):
        if event.type is EventType.STRUCTURED_OUTPUT_VALIDATING:
            await at_the_second()
        return await emit(self, event, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patched:
        if reached == "stored":
            store = _RuntimeCheckpointSessionStore
            patched.setattr(store, "promote_model_completion_stage", before_publishing)
        else:
            patched.setattr(RuntimeEventWriter, "emit", before_the_check)
        run = asyncio.ensure_future(hosting.run_to_wait(turn, registration, context=WORKER))
        await asyncio.wait_for(stopped.wait(), 60)
        run.cancel()
        release.set()
        [error] = await asyncio.gather(run, return_exceptions=True)
        assert isinstance(error, BaseException)
