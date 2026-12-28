"""Which reply of a provider ends a turn whose answer only the provider has.

A turn is cancelled while its model call runs as a background operation. Recovery asks the
provider for the answer. Only what the provider says of the operation itself is final; a reply
that can't be read, or that this process couldn't save, leaves the next poll free to ask again.
"""

from __future__ import annotations

import asyncio
import inspect
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_external_wait_hosting import WORKER, _reserve
from tests.core.test_external_waits_in_tasks import _session_id
from tests.core.test_external_waits_in_tasks_recovery import hosted

from cayu import Message, RunRequest
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.providers import (
    ModelProviderError,
    ModelStreamDeadlineError,
    ModelStreamEvent,
    ProviderDeadlineKind,
    ProviderOperationAdapter,
    ProviderOperationConnection,
    ProviderOperationMalformedError,
    ProviderOperationMode,
    ProviderOperationRecoveryMetadata,
    ProviderOperationSnapshot,
    ProviderOperationStartIdempotencySupport,
    ProviderOperationState,
    ProviderOperationStatus,
    ProviderProgressKind,
    ProviderStreamDeadlineEvidence,
)
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._external_wait_binding import load_prepared_continuation
from cayu.sessions.external_waits import ExternalWaitUnavailable
from cayu.sessions.memory import InMemorySessionStore

_TASK = "job-1"
_SESSION = _session_id(_TASK)
_STATE = ProviderOperationState(operation_id="operation-1", stream_protocol="example-v1")
_OTHER = ProviderOperationState(operation_id="operation-2", stream_protocol="example-v1")

_FINAL = "final"  # Asked once, and never again.
_AGAIN = "again"  # Asked by every poll until it has an answer.


def _at(cursor, event):
    metadata = ProviderOperationRecoveryMetadata(cursor=cursor)
    return event.model_copy(update={"recovery_metadata": metadata})


def _error(status):
    cause = ModelProviderError("It failed.", provider="scripted", retryable=False)
    return ModelStreamEvent.error(
        "It failed.",
        cause=cause,
        provider_operation_status=None if status is None else ProviderOperationStatus(status),
    )


_CITATION = ModelStreamEvent.citation(
    {
        "citation_type": "url_citation",
        "url": "https://example.com/",
        "title": "A page",
        "start_index": 0,
        "end_index": 900,
    }
)
_DEADLINE = ModelStreamDeadlineError(
    provider="scripted",
    evidence=ProviderStreamDeadlineEvidence(
        deadline_kind=ProviderDeadlineKind.SEMANTIC_IDLE,
        configured_timeout_s=0.01,
        elapsed_s=0.02,
        last_progress_kind=ProviderProgressKind.RESPONSE_IDENTITY,
        last_progress_elapsed_s=0.005,
        last_progress_at=datetime.now(UTC),
    ),
    recovery_disposition="reattach_exact_operation",
)
_TEXT = ModelStreamEvent.text_delta("Do")
_COMPLETED = ModelStreamEvent.completed({"finish_reason": "stop"})

#: What the provider's stream says after the text that was saved before the turn ended.
_STREAMS = {
    "says it failed": ([_at(1, _error("failed"))], _FINAL),
    "says it was cancelled": ([_at(1, _error("cancelled"))], _FINAL),
    "says it expired": ([_at(1, _error("expired"))], _FINAL),
    # The error is saved as the end of the output, whatever its status.
    "says it is unavailable": ([_at(1, _error("unavailable"))], _FINAL),
    "sends an error": ([_at(1, _error(None))], _FINAL),
    "sends an error and goes on": ([_at(1, _error("in_progress"))], _AGAIN),
    "sends something else": (["not an event"], _AGAIN),
    "skips an event": ([_at(7, ModelStreamEvent.text_delta("ne."))], _AGAIN),
    "cites text it never sent": ([_at(1, _CITATION)], _AGAIN),
    "is cut off": ([ConnectionError("the provider is away")], _AGAIN),
    "is cut off in an event": ([ProviderOperationMalformedError("half an event")], _AGAIN),
    "ends early": ([], _AGAIN),
    "says nothing for too long": ([_DEADLINE], _AGAIN),
}

#: What the provider says of the operation, with or without a stream.
_REPLIES = {
    "failed": (ProviderOperationStatus.FAILED, _FINAL),
    "cancelled": (ProviderOperationStatus.CANCELLED, _FINAL),
    "expired": (ProviderOperationStatus.EXPIRED, _FINAL),
    "unavailable": (ProviderOperationStatus.UNAVAILABLE, _AGAIN),
    "completed without an answer": (ProviderOperationStatus.COMPLETED, _AGAIN),
    "another operation": (_OTHER, _AGAIN),
    "not a reply": ("not a reply", _AGAIN),
    "malformed": (ProviderOperationMalformedError("not an operation"), _AGAIN),
    "away": (ConnectionError("the provider is away"), _AGAIN),
}

#: The same for a whole answer that has something wrong in it.
_SNAPSHOTS = {
    "failed, with an error": ("failed", [_error(None)], _FINAL),
    "failed, and unreadable": ("failed", [_CITATION], _FINAL),
    "completed, with an error": ("completed", [_error(None)], _AGAIN),
    "completed, and unreadable": ("completed", [_CITATION], _AGAIN),
}


class _Operations(ProviderOperationAdapter):
    """Runs one operation that is cut off; ``reply`` is what it says when it is asked."""

    def __init__(self, *, saved, by_key=False):
        self.saved, self.by_key = saved, by_key
        self.running, self.asked, self.reply = asyncio.Event(), 0, None
        self.looked_up = 0
        self.stream = [_TEXT, ModelStreamEvent.text_delta("ne."), _COMPLETED]

    @property
    def start_idempotency_support(self):
        support = ProviderOperationStartIdempotencySupport
        return support.EXACT if self.by_key else support.UNSUPPORTED

    async def start(self, request):
        if self.by_key:
            self.running.set()
            await asyncio.Event().wait()

        async def events():
            if self.saved:
                yield _at(0, _TEXT)
            self.running.set()
            await asyncio.Event().wait()

        return self._connection(events())

    def _connection(self, events, *, state=_STATE, status=ProviderOperationStatus.IN_PROGRESS):
        return ProviderOperationConnection(state=state, status=status, events=events)

    async def _play(self, events):
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event

    async def reconnect(self, state):
        self.asked += 1
        reply = self.reply
        if reply is None:
            events = [_at(cursor, event) for cursor, event in enumerate(self.stream)]
            rest = events[state.recovery_metadata.cursor + 1 :]
            return self._connection(self._play(rest), state=state)
        if isinstance(reply, list):
            return self._connection(self._play(reply), state=state)
        return self._plain(reply, state, self._connection, {"events": self._play([])})

    async def retrieve(self, state):
        self.asked += 1
        reply = self.reply
        if reply is None:
            reply = ("completed", [ModelStreamEvent.text_delta("Done."), _COMPLETED])
        if isinstance(reply, tuple):
            status, events = reply
            return ProviderOperationSnapshot(
                state=state, status=ProviderOperationStatus(status), events=tuple(events)
            )
        return self._plain(reply, state, ProviderOperationSnapshot, {})

    async def recover_start(self, request):
        self.looked_up += 1
        if self.reply is None:
            return self._connection(self._play([]))
        self.asked += 1
        return self._plain(self.reply, _STATE, self._connection, {"events": self._play([])})

    @staticmethod
    def _plain(reply, state, build, given):
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, ProviderOperationStatus):
            return build(**given, state=state, status=reply)
        if isinstance(reply, ProviderOperationState):
            return build(**given, state=reply, status=ProviderOperationStatus.IN_PROGRESS)
        return reply


class _Provider(ScriptedModelProvider):
    provider_operation_mode = ProviderOperationMode.BACKGROUND
    provider_operations = None


class _Turn:
    """A turn that was cancelled while its operation ran, and the polls that recover it."""

    def __init__(self, clock, app, hosting, correlation, registration, operations):
        self.clock, self.app, self.hosting = clock, app, hosting
        self.correlation, self.registration = correlation, registration
        self.operations = operations

    async def poll(self):
        self.clock.advance(3600)
        await self.hosting.adapter.recover_to_wait(
            self.registration, context=WORKER, inactive_for_seconds=0
        )

    async def refused(self):
        with pytest.raises(ExternalWaitUnavailable):
            await self.poll()

    async def stored(self):
        store = self.app.session_store
        return await store.load(_SESSION), len(await store.load_events(_SESSION))

    async def parked(self):
        store = self.app.session_store
        wait = await store._read_external_wait(
            self.correlation.request.scope, self.correlation.request.correlation_key
        )
        prepared = await load_prepared_continuation(store, wait.continuation)
        return prepared.ticket.state == "WAITING"

    async def answer(self):
        snapshot = await self.app.session_store.load_transcript_snapshot(_SESSION)
        return "".join(part.text for part in snapshot.records[-1].message.content)


async def _with_turn(tmp_path, request, operations, act, *, backend="memory"):
    provider = _Provider([])
    provider.provider_operations = operations
    async with hosted(backend, tmp_path, request, provider=provider) as (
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
            agent_name="root", session_id=_SESSION, messages=[Message.text("user", "Answer.")]
        )
        run = asyncio.ensure_future(hosting.run_to_wait(turn, registration, context=WORKER))
        await asyncio.wait_for(operations.running.wait(), 60)
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        return await act(_Turn(clock, app, hosting, correlation, registration, operations))


async def _asked_three_times(turn, reply, expected):
    """Poll with ``reply`` three times, and then with a provider that has the answer."""
    turn.operations.reply = reply
    before = await turn.stored()
    for poll in range(3):
        await turn.refused()
        after = await turn.stored()
        assert after[0].status.value == "interrupted"
        if expected == _FINAL:
            assert turn.operations.asked == 1
            assert poll == 0 or after == before
        else:
            assert turn.operations.asked == poll + 1
            assert after[1] > before[1]
        before = after
    turn.operations.reply = None
    if expected == _FINAL:
        await turn.refused()
        assert turn.operations.asked == 1
        assert await turn.stored() == before
        assert not await turn.parked()
    else:
        await turn.poll()
        assert await turn.parked()
        assert await turn.answer() == "Done."


def _run(scenario):
    return asyncio.run(asyncio.wait_for(scenario, 300))


@pytest.mark.parametrize("said", list(_STREAMS))
def test_what_the_rest_of_the_stream_says_decides(said, tmp_path, request):
    events, expected = _STREAMS[said]
    if said == "sends an error and goes on":

        async def act(turn):
            turn.operations.reply = list(events)
            turn.operations.stream.insert(1, _error("in_progress"))
            await turn.refused()
            # The error is saved and passed: the next poll goes on after it.
            turn.operations.reply = None
            await turn.poll()
            assert await turn.parked() and await turn.answer() == "Done."

    else:

        async def act(turn):
            await _asked_three_times(turn, list(events), expected)

    _run(_with_turn(tmp_path, request, _Operations(saved=True), act))


@pytest.mark.parametrize("saved", [True, False], ids=["stream", "whole"])
@pytest.mark.parametrize("said", list(_REPLIES))
def test_what_the_provider_says_of_the_operation_decides(said, saved, tmp_path, request):
    reply, expected = _REPLIES[said]

    async def act(turn):
        await _asked_three_times(turn, reply, expected)

    _run(_with_turn(tmp_path, request, _Operations(saved=saved), act))


@pytest.mark.parametrize("said", list(_SNAPSHOTS))
def test_an_error_inside_an_answer_is_not_the_operations_end(said, tmp_path, request):
    status, events, expected = _SNAPSHOTS[said]

    async def act(turn):
        await _asked_three_times(turn, (status, events), expected)

    _run(_with_turn(tmp_path, request, _Operations(saved=False), act))


@pytest.mark.parametrize("said", ["not a reply", "malformed", "away"])
def test_a_start_that_nobody_could_look_up_is_looked_up_again(said, tmp_path, request):
    reply, expected = _REPLIES[said]

    async def act(turn):
        turn.operations.reply = reply
        for poll in range(3):
            await turn.refused()
            assert turn.operations.asked == poll + 1
        turn.operations.reply = None
        await turn.poll()
        assert await turn.parked() and await turn.answer() == "Done."

    assert expected == _AGAIN
    _run(_with_turn(tmp_path, request, _Operations(saved=False, by_key=True), act))


def test_a_process_that_cant_look_a_start_up_leaves_it_to_one_that_can(tmp_path, request):
    async def act(turn):
        turn.operations.by_key = False
        for _ in range(3):
            await turn.refused()
        assert turn.operations.looked_up == 0
        turn.operations.by_key = True
        await turn.poll()
        assert await turn.parked() and await turn.answer() == "Done."

    _run(_with_turn(tmp_path, request, _Operations(saved=False, by_key=True), act))


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_an_answer_that_could_not_be_saved_once_is_asked_for_again(backend, tmp_path, request):
    async def act(turn):
        store = type(turn.app.session_store)
        save = store.publish_session_operation_guarded
        failed = []

        async def fails_once(self, *args, **kwargs):
            if not failed:
                failed.append(None)
                raise ConnectionError("the store is away")
            return await save(self, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(store, "publish_session_operation_guarded", fails_once)
            await turn.refused()
        [note] = [
            event.payload
            for event in await turn.app.session_store.load_events(_SESSION)
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        ]
        assert failed and note["status"] == note["recovery_reason"] == "unavailable"
        await turn.poll()
        assert turn.operations.asked == 2
        assert await turn.parked() and await turn.answer() == "Done."

    _run(_with_turn(tmp_path, request, _Operations(saved=True), act, backend=backend))


@pytest.mark.parametrize("status", ["failed", "cancelled", "expired", "unavailable", None])
def test_an_error_that_was_saved_ends_it_without_recoverys_own_note(status, tmp_path, request):
    """The process dies between the provider's last word and what recovery writes of it."""

    async def act(turn):
        emit = RuntimeEventWriter.emit

        async def dies(self, event, *args, **kwargs):
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED:
                raise ConnectionError("the store is away")
            return await emit(self, event, *args, **kwargs)

        turn.operations.reply = [_at(1, _error(status))]
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(RuntimeEventWriter, "emit", dies)
            with pytest.raises(Exception):
                await turn.poll()
        before = await turn.stored()
        turn.operations.reply = None
        for _ in range(3):
            await turn.refused()
            assert await turn.stored() == before
        assert turn.operations.asked == 1

    _run(_with_turn(tmp_path, request, _Operations(saved=True), act))


@pytest.mark.parametrize("applied", [False, True], ids=["not_written", "written_but_unknown"])
@pytest.mark.parametrize("path", ["stream", "whole", "by_key"])
def test_no_failed_write_after_the_answer_came_loses_it(path, applied, tmp_path, request):
    """Fail each write in turn, from the provider's answer until that answer is published."""
    failed = []
    for number in range(1, 1000):
        operations = _Operations(saved=path == "stream", by_key=path == "by_key")
        name = _run(
            _with_turn(tmp_path, request, operations, _failing(number, operations, applied))
        )
        if name is None:
            break
        failed.append(name)
        if name == "promote_model_completion_stage":
            break
    assert "complete_model_completion_stage" in failed
    assert failed[-1] == "promote_model_completion_stage"
    if path == "stream":
        assert "publish_session_operation_guarded" in failed


_READS = ("load", "_load", "query", "_query", "read", "_read", "get", "_get", "list", "_list")


def _failing(number, operations, applied):
    async def act(turn):
        inside: ContextVar[bool] = ContextVar("inside", default=False)
        seen: list[str] = []

        def failing(name, method):
            async def call(self, *args, **kwargs):
                if inside.get() or not (operations.asked or operations.looked_up):
                    return await method(self, *args, **kwargs)
                seen.append(name)
                if len(seen) == number and not applied:
                    raise ConnectionError("the store is away")
                token = inside.set(True)
                try:
                    result = await method(self, *args, **kwargs)
                finally:
                    inside.reset(token)
                if len(seen) == number:
                    raise ConnectionError("the store is away")
                return result

            return call

        with pytest.MonkeyPatch.context() as patched:
            for name, method in inspect.getmembers(
                InMemorySessionStore, inspect.iscoroutinefunction
            ):
                if name.startswith(_READS):
                    continue
                patched.setattr(InMemorySessionStore, name, failing(name, method))
            try:
                await turn.poll()
            except Exception:
                assert len(seen) >= number
        for _ in range(3):
            if await turn.parked():
                break
            try:
                await turn.poll()
            except ExternalWaitUnavailable:
                continue
        assert await turn.parked(), (number, seen[number - 1])
        assert await turn.answer() == "Done.", (number, seen[number - 1])
        return seen[number - 1] if len(seen) >= number else None

    return act
