"""A recovery that owns its session publishes the pause it wrote without waiting for it."""

import asyncio
import contextlib

import pytest
from tests.core.test_decided_approval_review import (
    SESSION,
    _app,
    _asked,
    _copies_after_each_write,
)

from cayu import EventType
from cayu.runtime import _session_control
from cayu.runtime._abandoned_session_recovery import _abandoned_execution
from cayu.sessions import IncompleteSessionRecoveryRequest, SessionRunFenced, SessionStatus
from cayu.sessions.recovery import _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY
from cayu.sessions.requests import InterruptSessionRequest


async def _died_after_resuming(path):
    """What a process left that died right after it took up an approval's decision."""

    app = _app(path)
    action = await _asked(app)
    for copy in await _copies_after_each_write(path, app, action, "approve"):
        app = _app(copy)
        types = {event.type for event in await app.session_store.load_events(SESSION)}
        await app.aclose()
        if EventType.SESSION_RESUMED in types and EventType.TOOL_CALL_APPROVED not in types:
            return copy
    raise AssertionError("No write left the session like this.")


def _between_the_status_and_the_event(app, rival):
    """Run ``rival`` once this app has stored a status of interrupted, before its event."""

    finalization, seen = app._session_finalization, []

    def then_rival(name):
        write = getattr(finalization, name)

        async def write_then_rival(**options):
            result = await write(**options)
            if options.get("to_status") is SessionStatus.INTERRUPTED and not seen:
                seen.append(len(await app.session_store.load_events(SESSION)))
                await rival()
            return result

        setattr(finalization, name, write_then_rival)

    then_rival("_transition_status_under_terminal_finalization_claim")
    then_rival("publish_sibling_interaction_transition")
    return seen


async def _nobody(other):
    pass


async def _a_person_stops_it(other):
    request = InterruptSessionRequest(session_id=SESSION, reason="Stopped.")
    async for _ in other.interrupt_session(request):
        pass


async def _another_worker_recovers_it(other):
    with _abandoned_execution(await other.session_store.load(SESSION)):
        await other.recover_incomplete_session(IncompleteSessionRecoveryRequest(session_id=SESSION))


async def _its_run_is_given_up(other):
    await other._session_finalization.finalize_abandoned_session_by_id(SESSION)


async def _the_claim_passes_on(other):
    def pass_on(session, checkpoint):
        claim = {**checkpoint[_INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY], "claim_id": "another"}
        return {**checkpoint, _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY: claim}

    await other._runtime_session_store.transform_checkpoint(SESSION, pass_on)


async def _the_claim_lapses(other):
    def lapse(session, checkpoint):
        claim = {
            **checkpoint[_INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY],
            "claimed_at": "2020-01-01T00:00:00+00:00",
            "claim_expires_at": "2020-01-01T00:01:00+00:00",
        }
        return {**checkpoint, _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY: claim}

    await other._runtime_session_store.transform_checkpoint(SESSION, lapse)


@pytest.mark.parametrize("same_process", [False, True], ids=["another-process", "same-process"])
@pytest.mark.parametrize(
    ("rival", "raises", "looks"),
    [
        (_nobody, None, 1),
        # Whoever could write the event is refused, or leaves it, while the claim is held.
        (_a_person_stops_it, SessionRunFenced, 1),
        (_another_worker_recovers_it, None, 1),
        (_its_run_is_given_up, None, 1),
        # Without the claim somebody else may be writing it.
        (_the_claim_passes_on, None, _session_control.INTERRUPTED_EVENT_WAIT_ATTEMPTS),
        (_the_claim_lapses, None, _session_control.INTERRUPTED_EVENT_WAIT_ATTEMPTS),
    ],
)
def test_a_recovery_waits_for_its_event_only_without_its_claim(
    tmp_path, rival, raises, looks, same_process
):
    async def scenario():
        path = await _died_after_resuming(tmp_path / "sessions.sqlite")
        app = _app(path)
        other = app if same_process else _app(path)

        async def act():
            with pytest.raises(raises) if raises else contextlib.nullcontext():
                await rival(other)

        looked = []
        control = app._session_control
        wait, look = control.wait_for_interrupted_event, control.latest_interrupted_event

        async def waited(session_id, **options):
            async def counted(*args, **kwargs):
                looked.append(await look(*args, **kwargs))
                return looked[-1]

            control.latest_interrupted_event = counted
            try:
                return await wait(session_id, **options)
            finally:
                control.latest_interrupted_event = look

        control.wait_for_interrupted_event = waited
        acted = _between_the_status_and_the_event(app, act)
        before = len(await app.session_store.load_events(SESSION))
        with (
            _abandoned_execution(await app.session_store.load(SESSION)),
            contextlib.suppress(Exception) if looks > 1 else contextlib.nullcontext(),
        ):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=SESSION)
            )
        assert acted and looked == [None] * looks
        events = (await app.session_store.load_events(SESSION))[before:]
        stops = [event for event in events if event.type is EventType.SESSION_INTERRUPTED]
        # One pause, written by the recovery and by nobody else.
        assert [stop.payload["interruption_type"] for stop in stops] == ["tool_approval_required"]
        await app.aclose()
        if other is not app:
            await other.aclose()

    asyncio.run(scenario())
