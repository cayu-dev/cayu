"""An open sleep owns its tool round until its wake becomes due."""

import asyncio

import pytest
from tests.core.test_external_wait_hosting import WORKER, _delivery, _reserve
from tests.core.test_external_waits_in_tasks_recovery import hosted
from tests.core.test_sleep_until import _sleep_then_answer, _StableScriptedProvider

from cayu import Message, RunRequest, SessionStatus
from cayu.external_wait_host import ExternalWaitHost
from cayu.sessions.external_waits import ExternalWaitUnavailable
from cayu.tasks import SessionWakeOutcome, deliver_session_wake
from cayu.tools import SleepUntilTool


@pytest.mark.parametrize("poll", [False, True])
def test_external_wait_polling_cannot_take_over_a_pending_wake(tmp_path, request, poll):
    async def scenario():
        provider = _StableScriptedProvider(
            response_factory=_sleep_then_answer({"duration_seconds": 300})
        )
        async with hosted(
            "memory", tmp_path, request, provider=provider, tools=[SleepUntilTool()]
        ) as (clock, app, hosting, scope, _):
            correlation, registration = await _reserve(hosting, scope)
            await hosting.register(registration, context=WORKER)
            with pytest.raises(ExternalWaitUnavailable, match="wait-boundary recovery"):
                await hosting.run_to_wait(
                    RunRequest(
                        agent_name="root",
                        session_id="parent",
                        messages=[Message.text("user", "wait")],
                    ),
                    registration,
                    context=WORKER,
                )
            store = app.session_store
            before = await store.load("parent")
            assert before.status is SessionStatus.INTERRUPTED
            wake = (await store.load_checkpoint("parent"))["pending_wake"]["continuation"]
            assert len(provider.requests) == 1
            await hosting.waits.deliver(_delivery(correlation), context=WORKER)
            clock.advance(90)
            if poll:
                host = ExternalWaitHost(hosting.adapter, context=WORKER)
                await host.service_once(scope=scope, source="renderer")
            after = await store.load("parent")
            clock.advance(210)
            outcome = await deliver_session_wake(app, session_id="parent", wake_id=wake["input_id"])
            assert outcome is SessionWakeOutcome.CONTINUED, (
                after.status,
                after.run_epoch,
                len(provider.requests),
            )
            assert after == before
            assert len(provider.requests) == 2

    asyncio.run(scenario())
