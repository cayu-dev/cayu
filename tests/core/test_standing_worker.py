"""Exercise the standing worker as one process with independent claim queues."""

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from cayu import AgentSpec, CayuApp
from cayu.providers import DEMO_MODEL, DemoModelProvider, ModelStreamEvent
from cayu.standing import StandingEventStatus, StandingScope, register_standing_agent
from cayu.standing_worker import run_standing_worker
from cayu.storage import SQLiteTaskStore, open_application_stores
from cayu.tasks import SESSION_WAKE_TASK_TYPE, TaskQuery, TaskStatus
from cayu.tools.sleep_until import SleepUntilTool


def build(path, observe=None):
    stores = open_application_stores(None, sqlite_path=path)
    app = CayuApp(
        session_store=stores.session_store,
        task_store=stores.task_store,
        task_step_store=stores.task_step_store,
        owned_resources=(stores,),
        enable_logging=False,
    )
    app.register_provider(
        DemoModelProvider(
            [
                ModelStreamEvent.tool_call(name="sleep_until", arguments={"duration_seconds": 1}),
                "Awake.",
            ]
        ),
        default=True,
    )
    scope = StandingScope(f"{path}/tasks", f"{path}/sessions", "operator", "team")
    agents = []
    for name in ("editor", "writer", "reader", "other"):
        app.register_agent(AgentSpec(name=name, model=DEMO_MODEL), tools=[SleepUntilTool()])
        agents.append(
            register_standing_agent(app, name, scope=scope, defer_seconds=1, on_outcome=observe)
        )
    return app, agents


def test_three_inboxes_and_real_wakes_across_worker_restart(tmp_path):
    async def scenario():
        path = tmp_path / "team.db"
        admitted = set()
        peers = asyncio.Event()
        paused = asyncio.Event()

        async def observe(event):
            if event.status == StandingEventStatus.ADMITTED:
                admitted.add(event.agent_name)
                if len(admitted) == 3:
                    peers.set()
                # A slow inbox cannot occupy the only slot for its peers.
                if event.agent_name == "editor":
                    await peers.wait()
                    paused.set()

        app, agents = build(path, observe)
        async with app, asyncio.timeout(60):
            tasks = app.task_store
            assert tasks is not None
            entries = [
                await agent.enqueue(app, thread_key="draft", event_id="open", text="Read")
                for agent in agents
            ]
            # An earlier process started the first task but never elected a delivery.
            past = datetime.now(UTC) - timedelta(hours=1)
            peer = SQLiteTaskStore(path, ownership_clock=lambda: past)
            try:
                claim = await peer.claim_task("gone", agents[0].query)
                assert claim and claim.id == entries[0].id
                await peer.mark_claimed_task_execution_started(
                    claim.id, "gone", claim_generation=claim.claim_generation
                )
            finally:
                await peer.close()
            stop = asyncio.Event()
            async with asyncio.TaskGroup() as group:
                worker = group.create_task(
                    run_standing_worker(app, agents[:3], stop=stop, reconcile_abandoned_after_s=0)
                )
                await paused.wait()
                stop.set()
            assert worker.result() >= 3
            assert (await tasks.load_task(entries[0].id)).restart_count == 1
            wakes = await tasks.list_tasks(TaskQuery(type=SESSION_WAKE_TASK_TYPE))
            assert len(wakes) == 3 and all(w.status == TaskStatus.PENDING for w in wakes)

        app, agents = build(path)
        async with app, asyncio.timeout(60):
            tasks = app.task_store
            assert tasks is not None
            stop = asyncio.Event()
            async with asyncio.TaskGroup() as group:
                group.create_task(
                    run_standing_worker(app, agents[:3], stop=stop, session_wakes=True)
                )
                for agent, entry in zip(agents[:3], entries[:3], strict=True):
                    while (row := await tasks.load_task(entry.id)).status != TaskStatus.COMPLETED:
                        assert row.status in (TaskStatus.PENDING, TaskStatus.CLAIMED)
                        await asyncio.sleep(0.05)
                    assert row.result["session_id"] == agent.session_id("draft")
                    assert row.result["completion_event_id"]
                stop.set()
            assert (await tasks.load_task(entries[-1].id)).status == TaskStatus.PENDING
            finished = await tasks.list_tasks(TaskQuery(type=SESSION_WAKE_TASK_TYPE))
            assert {w.id for w in finished} == {w.id for w in wakes}
            assert all(w.status == TaskStatus.COMPLETED for w in finished)

    asyncio.run(scenario())


def test_due_wake_finishes_while_another_resumed_turn_is_blocked(tmp_path):
    async def scenario():
        path = tmp_path / "team.db"
        sleeping = set()
        ready = asyncio.Event()
        wake_query = TaskQuery(type=SESSION_WAKE_TASK_TYPE)

        def observe(event):
            if event.status == StandingEventStatus.ADMITTED:
                sleeping.add(event.agent_name)
                if len(sleeping) == 2:
                    ready.set()

        app, agents = build(path, observe)
        async with app, asyncio.timeout(60):
            entries = [
                await agent.enqueue(app, thread_key="draft", event_id="open", text="Read")
                for agent in agents[:2]
            ]
            stop = asyncio.Event()
            async with asyncio.TaskGroup() as group:
                group.create_task(run_standing_worker(app, agents[:2], stop=stop))
                await ready.wait()
                stop.set()
            assert app.task_store is not None
            wakes = await app.task_store.list_tasks(wake_query)
            deadlines = [w.available_at for w in wakes if w.available_at is not None]
            assert len(wakes) == len(deadlines) == 2
            await asyncio.sleep(max(0, (max(deadlines) - datetime.now(UTC)).total_seconds()))

        blocked = asyncio.Event()
        release = asyncio.Event()
        stream = DemoModelProvider.stream

        async def hold_first(provider, request):
            # Both sleeps are due. Let claim order decide which continuation stalls.
            if not blocked.is_set():
                blocked.set()
                await release.wait()
            async for event in stream(provider, request):
                yield event

        app, agents = build(path)
        async with app, asyncio.timeout(60):
            tasks = app.task_store
            assert tasks is not None
            stop = asyncio.Event()

            async def wait_for_completions(count):
                # The wake and its standing task commit independently.
                while True:
                    rows = [await tasks.load_task(entry.id) for entry in entries]
                    attempts = await tasks.list_tasks(wake_query)
                    done = [row for row in rows if row and row.status == TaskStatus.COMPLETED]
                    closed = [w for w in attempts if w.status == TaskStatus.COMPLETED]
                    if len(done) == len(closed) == count:
                        return done, closed
                    await asyncio.sleep(0.05)

            with patch.object(DemoModelProvider, "stream", hold_first):
                async with asyncio.TaskGroup() as group:
                    group.create_task(
                        run_standing_worker(app, iter(agents[:2]), stop=stop, session_wakes=True)
                    )
                    try:
                        await blocked.wait()
                        (finished,), (other,) = await wait_for_completions(1)
                        assert finished.result and finished.result["completion_event_id"]
                        assert other.input["session_id"] == finished.result["session_id"]
                    finally:
                        release.set()
                    await wait_for_completions(2)
                    stop.set()
            settled = await tasks.list_tasks(wake_query)
            assert {w.id for w in settled} == {w.id for w in wakes}
            assert all(w.status == TaskStatus.COMPLETED for w in settled)

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel_child", [False, True])
def test_worker_ownership_and_cancellation_join_every_queue(tmp_path, cancel_child):
    async def scenario():
        app, agents = build(tmp_path / "team.db")
        live = {}
        started = asyncio.Event()
        ids = set()

        async def serve(app, store, handler, *, worker_id, query, stop, **options):
            assert options["concurrency"] == (2 if query.type == SESSION_WAKE_TASK_TYPE else 1)
            assert query in [
                agents[0].query,
                agents[1].query,
                TaskQuery(type=SESSION_WAKE_TASK_TYPE),
            ]
            assert worker_id not in ids
            ids.add(worker_id)
            live[query.type] = asyncio.current_task()
            try:
                if len(live) == 3:
                    started.set()
                await stop.wait()
                return 1
            finally:
                del live[query.type]

        async with app, asyncio.timeout(10):
            with (
                patch("cayu.standing_worker.worker_run_reference", return_value="hosted-run"),
                patch("cayu.standing_worker.run_task_worker", side_effect=serve),
            ):
                stop = asyncio.Event()
                worker = asyncio.create_task(
                    run_standing_worker(app, agents[:2], stop=stop, session_wakes=True)
                )
                await started.wait()
                if cancel_child:
                    live[SESSION_WAKE_TASK_TYPE].cancel()
                else:
                    worker.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await worker
                assert not live
                started.clear()
                worker = asyncio.create_task(
                    run_standing_worker(app, agents[:2], stop=stop, session_wakes=True)
                )
                await started.wait()
                stop.set()
                assert await worker == 3
                assert len(ids) == 6 and not live

    asyncio.run(scenario())


def test_refuse_overlapping_or_mutated_queues_before_claim(tmp_path):
    async def scenario():
        app, agents = build(tmp_path / "team.db")
        async with app:
            stop = asyncio.Event()
            with patch("cayu.standing_worker.run_task_worker") as serve:
                with pytest.raises(ValueError, match="distinct"):
                    await run_standing_worker(app, [agents[0], agents[0]], stop=stop)
                agents[1].query.type = None
                with pytest.raises(ValueError, match="registration"):
                    await run_standing_worker(app, agents, stop=stop)
                serve.assert_not_called()

    asyncio.run(scenario())
