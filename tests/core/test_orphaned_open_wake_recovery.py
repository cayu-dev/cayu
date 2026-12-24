"""Crash after the wake-open publication but before the interruption and first wake task."""

import asyncio
import os

import pytest
from tests.core.test_sleep_until import _Clock, _sleep_then_answer, _StableScriptedProvider
from tests.runtime.test_orphaned_session_reconciliation import _orphan, _request, _slot

from cayu import AgentSpec, CayuApp, EventType, SessionStatus
from cayu.storage import open_application_stores
from cayu.tasks import (
    SessionWakeOutcome,
    deliver_session_wake,
    reconcile_session_wakes,
    session_wake_attempts,
)
from cayu.tools import SleepUntilTool


def _app(stores, clock, registered):
    app = CayuApp(
        session_store=stores.session_store,
        task_store=stores.task_store,
        clock=clock,
        enable_logging=False,
    )
    app.register_provider(
        _StableScriptedProvider(response_factory=_sleep_then_answer({"duration_seconds": 30})),
        default=True,
    )
    app.register_agent(AgentSpec(name="scanner", model="fake-model"), tools=[SleepUntilTool()])
    if registered:
        slot = _slot()
        app.register_environment_factory(slot.environment.spec, slot)
    return app


def _die_on_wake():
    async def run():
        stores = open_application_stores(
            os.environ["CAYU_ORPHAN_TEST_DATABASE_URL"],
            sqlite_path=os.environ["CAYU_ORPHAN_TEST_STORE"],
            event_watchers=False,
        )
        app = _app(stores, _Clock(), True)
        publish = stores.session_store.publish_runtime_publication

        async def die_after_open(*args, **kwargs):
            result = await publish(*args, **kwargs)
            if kwargs["request"].kind == "wake-open":
                os._exit(137)
            return result

        stores.session_store.publish_runtime_publication = die_after_open
        async for _ in app.run(_request("sleep")):
            pass
        raise AssertionError("No wake opened")

    asyncio.run(run())


@pytest.mark.parametrize("registered", [True, False])
def test_orphaned_wake_rejoins_wake_reconciliation(tmp_path, registered):
    path = tmp_path / "sleep.db"
    url = f"sqlite:///{path}"
    _orphan(path, "sleep", database_url=url, entry="_die_on_wake", module=__name__)

    async def scenario():
        stores = open_application_stores(url, sqlite_path=path, event_watchers=False)
        sessions = stores.session_store
        clock = _Clock()
        observer = _app(stores, clock, registered)
        try:
            assert (await sessions.load("sleep")).status is SessionStatus.RUNNING
            assert (await sessions._inspect_session_execution_owner("sleep")).state == "owner_lost"
            wake = (await sessions.load_checkpoint("sleep"))["pending_wake"]
            assert not await session_wake_attempts(observer, wake["continuation"]["input_id"])
            results = [await observer.reconcile_orphaned_sessions() for _ in range(2)]
            await reconcile_session_wakes(observer)
            assert (await sessions.load_checkpoint("sleep"))["pending_wake"] == wake
            assert (await sessions.load("sleep")).status is SessionStatus.INTERRUPTED, [
                [r.message for r in page] for page in results
            ]
            assert len(await session_wake_attempts(observer, wake["continuation"]["input_id"])) == 1
            [stop] = [
                e
                for e in await sessions.load_events("sleep")
                if e.type is EventType.SESSION_INTERRUPTED
            ]
            assert stop.payload["interruption_type"] == "wake_scheduled"
            clock.advance(31)
            worker = _app(stores, clock, True)
            try:
                assert (
                    await deliver_session_wake(
                        worker, session_id="sleep", wake_id=wake["continuation"]["input_id"]
                    )
                    is SessionWakeOutcome.CONTINUED
                )
            finally:
                await worker.aclose()
        finally:
            await observer.aclose()
            await stores.close()

    asyncio.run(scenario())
