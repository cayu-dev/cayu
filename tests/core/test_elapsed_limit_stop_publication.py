"""An elapsed-time cut owes its terminal events even if the consumer disconnects."""

from contextlib import aclosing

import pytest
from tests.core.test_run_limit_elapsed_in_flight import (
    SlowStepProvider,
    app_with,
    only,
    run_on_virtual_clock,
    text_answer,
)

from cayu import EventType, Message, RunRequest, SessionStatus
from cayu.budgets.run_limits import RunLimits


@pytest.mark.parametrize("early_close", [False, True])
def test_elapsed_limit_settles_after_model_cancellation(monkeypatch, early_close):
    async def scenario(loop):
        provider = SlowStepProvider([text_answer()], delays=[300])
        async with app_with(provider) as app:
            request = RunRequest(
                agent_name="reviewer",
                session_id="elapsed-stop",
                messages=[Message.text("user", "Review the fix")],
                limits=RunLimits(max_elapsed_seconds=60),
                max_steps=None,
            )
            async with aclosing(app.run(request)) as stream:
                async for event in stream:
                    if early_close and event.type is EventType.INTERACTION_INTERRUPTED:
                        break
            assert provider.cancelled == 1
            assert await app.drain_recovery_cleanups(timeout_s=5)
            assert await app.drain_environment_cleanups(timeout_s=5)
            store = app.session_store
            assert (await store.load(request.session_id)).status is SessionStatus.INTERRUPTED
            events = await store.load_events(request.session_id)
            assert only(events, EventType.INTERACTION_INTERRUPTED)
            assert (
                only(events, EventType.SESSION_LIMIT_REACHED).payload["limit"] == "elapsed_seconds"
            )
            assert only(events, EventType.SESSION_INTERRUPTED).payload["limit"] == "elapsed_seconds"
            assert only(events, EventType.TURN_COMPLETED)

    run_on_virtual_clock(monkeypatch, scenario)
