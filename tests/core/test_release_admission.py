"""Release selection fences every process before it starts a worker step."""

import asyncio
import multiprocessing
from datetime import UTC, datetime, timedelta

import pytest

from cayu import CayuApp
from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed
from cayu.runtime.release_admission import ReleaseAdmission
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus
from cayu.tasks.worker import complete_managed_task, run_task_worker


@pytest.fixture(params=["sqlite", "postgres"])
def releases(request, tmp_path):
    database = (
        str(tmp_path / "release.db")
        if request.param == "sqlite"
        else request.getfixturevalue("postgres_dsn")
    )

    def gate(name):
        return ReleaseAdmission(
            database, backend=request.param, scope="example", release=name, process=name + "-worker"
        )

    old, new = gate("old"), gate("new")
    old.initialize()
    old.accept(revision=old.status().revision)
    return old, new


def _process(gate, pipe):
    async def main():
        app = CayuApp(release_admission=gate, enable_logging=False)

        async def work():
            pipe.send("inside")
            await asyncio.to_thread(pipe.recv)
            await app.recover_abandoned_sessions()

        try:
            await app._run_worker_step(work)
        except ApplicationAdmissionsSealed:
            pipe.send("refused")
        else:
            pipe.send("finished")
        await app.aclose()

    asyncio.run(main())


@pytest.mark.parametrize("order", ["admit", "drain", "crash"])
def test_admission_races_a_drain_across_processes(releases, order):
    old, new = releases
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_process, args=(old, child))
    before = old.status().revision
    if order == "drain":
        old.drain(revision=before)
    worker.start()
    try:
        assert parent.poll(60)
        if order == "drain":
            assert parent.recv() == "refused"
        else:
            assert parent.recv() == "inside"
            old.drain(revision=before)
            status = old.status()
            assert status.state == "draining"
            [holder] = status.holders
            assert holder.operation == "_run_worker_step"
            new.accept(revision=status.revision)
            assert not new.status().holders
            if order == "crash":
                worker.kill()
                worker.join(10)
                assert worker.exitcode is not None
                with pytest.raises(ValueError):
                    old.reconcile(holder, process_stopped=False)
                assert old.status().holders == (holder,)
                old.reconcile(holder, process_stopped=True)
            else:
                parent.send("continue")
                assert parent.poll(60) and parent.recv() == "finished"
        worker.join(30)
        assert worker.exitcode is not None
        if order != "crash":
            assert worker.exitcode == 0
        assert old.status().state == "finished"
        with pytest.raises(ValueError):
            old.accept(revision=before)
        old.accept(revision=old.status().revision)
        assert old.status().state == "accepting"
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join(10)
        parent.close()
        child.close()


def test_old_worker_does_not_claim_a_second_task_or_service_wakeups(releases):
    old, _new = releases

    async def run():
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, release_admission=old, enable_logging=False)
        await store.create_task(TaskCreate(task_id="first", type="work"))
        calls = []

        async def handle(app, task, worker_id):
            calls.append(task.id)
            old.drain(revision=old.status().revision)
            await store.create_task(TaskCreate(task_id="queued", type="work"))
            await store.create_task(
                TaskCreate(
                    task_id="timer",
                    type="work",
                    available_at=datetime.now(UTC) + timedelta(hours=1),
                )
            )
            await complete_managed_task(store, task, worker_id, {"done": True})

        async def worker():
            return await asyncio.wait_for(
                run_task_worker(
                    app, store, handle, worker_id="owner", max_tasks=2, poll_interval_s=0.02
                ),
                15,
            )

        try:
            assert await worker() == 1
            assert calls == ["first"]
            assert (await store.load_task("first")).status == TaskStatus.COMPLETED
            queued = await store.load_task("queued")
            assert queued.status == TaskStatus.PENDING
            timer = await store.load_task("timer")
            wake = await store.next_task_schedule_wakeup()
            assert await worker() == 0
            await app.recover_persisted_event_side_effects()
            with pytest.raises(ApplicationAdmissionsSealed):
                await app.recover_abandoned_sessions()
            with pytest.raises(ApplicationAdmissionsSealed):
                await anext(app.run(None))
            assert await store.load_task("queued") == queued
            assert await store.load_task("timer") == timer
            after = await store.next_task_schedule_wakeup()
            assert after.model_copy(update={"as_of": wake.as_of}) == wake
            assert old.status().state == "finished"
        finally:
            await app.aclose()

    asyncio.run(run())


def test_live_stream_finishes_after_switch_and_old_process_refuses_another(releases):
    from tests.core.test_application_shutdown import _app, _consume, _GatedProvider

    old, new = releases

    async def run():
        provider = _GatedProvider()
        app = _app(provider, release_admission=old)
        pending = asyncio.create_task(_consume(app, "first"))
        try:
            await asyncio.wait_for(provider.started.wait(), 30)
            new.accept(revision=old.status().revision)
            assert [work.operation for work in old.status().holders] == ["run"]
            with pytest.raises(ApplicationAdmissionsSealed):
                await _consume(app, "second")
            assert await app.session_store.load("second") is None
            provider.release.set()
            assert await pending
            assert old.status().state == "finished"
            assert new.status().state == "accepting"
        finally:
            provider.release.set()
            await asyncio.gather(pending, return_exceptions=True)
            await app.aclose()

    asyncio.run(run())


def test_cancelling_during_the_admission_commit_retires_the_ticket(releases, monkeypatch):
    import threading

    from tests.core.test_application_lifecycle import _Owner

    from cayu.runtime.application_lifecycle import ApplicationAdmission

    old, _new = releases
    admitted = threading.Event()
    resume = threading.Event()
    acquire = old._acquire

    def paused(holder):
        result = acquire(holder)
        admitted.set()
        assert resume.wait(15)
        return result

    monkeypatch.setattr(old, "_acquire", paused)

    async def run():
        owner = _Owner()
        owner._admission = ApplicationAdmission(old)
        task = asyncio.create_task(owner.work())
        try:
            assert await asyncio.to_thread(admitted.wait, 10)
            old.drain(revision=old.status().revision)
            task.cancel()
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert owner.calls == []
        assert old.status().state == "finished"
        assert not owner._admission.in_flight

    asyncio.run(run())


def test_child_keeps_its_ticket_after_the_parent_returns(releases):
    from tests.core.test_application_lifecycle import _Owner

    from cayu.runtime.application_lifecycle import ApplicationAdmission, _admitted_entrance

    old, _new = releases

    class Parent(_Owner):
        @_admitted_entrance
        async def spawn(self, release):
            child = asyncio.create_task(self.work(release))
            await asyncio.sleep(0)
            assert self.calls == ["work"]
            return child

    async def run():
        owner = Parent()
        owner._admission = ApplicationAdmission(old)
        release = asyncio.Event()
        child = await owner.spawn(release)
        old.drain(revision=old.status().revision)
        assert old.status().state == "draining"
        release.set()
        assert await child == "done"
        assert old.status().state == "finished"

    asyncio.run(run())


def test_dispatch_directly_refuses_before_claiming(releases, monkeypatch):
    from cayu.tasks.dispatch import TaskStoreDispatcher

    old, _new = releases
    old.drain(revision=old.status().revision)

    async def run():
        store = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(store)
        app = CayuApp(task_store=store, release_admission=old, enable_logging=False)

        async def forbidden(*args, **kwargs):
            pytest.fail("A drained dispatcher must not poll the queue.")

        monkeypatch.setattr(store, "claim_task", forbidden)
        try:
            with pytest.raises(ApplicationAdmissionsSealed):
                await dispatcher.process_next(app, worker_id="worker")
        finally:
            await app.aclose()

    asyncio.run(run())


def test_lost_ticket_cleanup_preserves_result_and_can_retry(releases, monkeypatch):
    old, _new = releases

    async def run():
        app = CayuApp(release_admission=old, enable_logging=False)

        def fail(holder):
            raise ConnectionError("unavailable")

        try:
            with monkeypatch.context() as patch:
                patch.setattr(old, "_finish", fail)
                assert await app._run_worker_step(lambda: asyncio.sleep(0, result=42)) == 42
                assert len(old._pending) == 1
            old.retry_cleanup()
            assert not old.status().holders
        finally:
            await app.aclose()

    asyncio.run(run())


def test_a_kept_claim_holds_its_ticket_before_its_task_runs(releases):
    from cayu.runtime.application_lifecycle import _retain_release_for_cleanup

    old, _new = releases

    async def run():
        app = CayuApp(release_admission=old, enable_logging=False)

        async def handoff():
            return _retain_release_for_cleanup(app, asyncio.sleep(0))

        try:
            cleanup = await app._run_worker_step(handoff)
            old.drain(revision=old.status().revision)
            assert old.status().state == "draining"
            await cleanup
            assert old.status().state == "finished"
        finally:
            await app.aclose()

    asyncio.run(run())


def test_a_drain_after_verified_claim_allows_the_handler_to_finish(releases, monkeypatch):
    from tests.core.test_task_worker_verified_contracts import (
        RecordingVerifier,
        _accepted_decision,
        _app,
        _contract,
        _Resolver,
        _run,
        _StaticHandler,
        _task_result,
    )

    old, _new = releases

    async def run():
        app, store, _provider = await _app()
        app._admission.release_admission = old
        contract = _contract()
        await store.publish_work_contract(contract)
        await store.create_task(
            TaskCreate(task_id="selected", type="bid", work_contract=contract.reference())
        )
        app.register_completion_verifier(contract.verifier, RecordingVerifier(_accepted_decision()))
        app.register_completion_result_resolver(contract.result_resolver, _Resolver(_task_result()))
        app.register_verified_task_handler(contract.contract_id, _StaticHandler())
        claim = store.claim_task

        async def drain(self, *args, **kwargs):
            task = await claim(*args, **kwargs)
            if task is not None:
                old.drain(revision=old.status().revision)
            return task

        monkeypatch.setattr(type(store), "claim_task", drain)
        try:
            assert await _run(app, store, []) == 1
            assert (await store.load_task("selected")).status == TaskStatus.COMPLETED
            assert old.status().state == "finished"
        finally:
            await app.aclose()

    asyncio.run(run())


def test_refused_connections_never_multiply_admission_retries(releases, monkeypatch):
    from cayu.runtime.release_admission import ReleaseHolder

    gate, _ = releases
    calls = 0

    def refused():
        nonlocal calls
        calls += 1
        raise ConnectionError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(gate, "_connect", refused)
        for i in range(20):
            with pytest.raises(ConnectionError):
                gate._acquire(ReleaseHolder(str(i), "worker", "claim"))
        assert calls == 20
        assert not gate._pending
    assert not gate.status().holders


def test_lost_commit_reply_retries_on_the_next_connection(releases, monkeypatch):
    from contextlib import contextmanager

    from cayu.runtime.release_admission import ReleaseHolder

    gate, _ = releases
    transaction = gate._transaction
    holder = ReleaseHolder("ticket", "worker", "claim")

    @contextmanager
    def lost():
        with transaction() as state:
            yield state
        raise ConnectionError("lost commit reply")

    def refused(holder):
        raise ConnectionError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(gate, "_transaction", lost)
        patch.setattr(gate, "_finish", refused)
        with pytest.raises(ConnectionError, match="lost commit"):
            gate._acquire(holder)
        assert gate._pending == {holder}
    assert not gate.status().holders
    assert not gate._pending


def test_cancelled_verified_claim_retains_admission_until_the_child_finishes(releases, monkeypatch):
    from tests.core.test_task_worker_verified_contracts import _app, _StaticHandler

    from cayu.runtime._durable_worker_loop import DurableWorkerStep
    from cayu.verification.verified_task_worker import VerifiedTaskWorker

    gate, _ = releases

    async def run():
        app, store, _provider = await _app()
        app._admission.release_admission = gate
        worker = VerifiedTaskWorker(
            app, _StaticHandler(), worker_id="worker", callback_timeout_seconds=0.1
        )
        started = asyncio.Event()
        finish = asyncio.Event()

        async def callback(task):
            started.set()
            try:
                await finish.wait()
            except asyncio.CancelledError:
                await finish.wait()
            return DurableWorkerStep(handled=1)

        monkeypatch.setattr(worker, "_run_claimed_task", callback)
        task = await store.create_task(TaskCreate(type="example"))
        parent = asyncio.create_task(app._run_worker_step(lambda: worker._run_claimed(task)))
        try:
            await asyncio.wait_for(started.wait(), timeout=10)
            gate.drain(revision=gate.status().revision)
            parent.cancel()
            with pytest.raises(asyncio.CancelledError):
                await parent
            assert app._admission.in_flight == 1
            assert gate.status().state == "draining"
            finish.set()
            assert await app._admission.wait_idle(10)
            assert gate.status().state == "finished"
        finally:
            finish.set()
            await worker.aclose()
            await app.aclose()

    asyncio.run(run())


def test_cancelled_watcher_keeps_ticket_through_publication(releases):
    import threading

    from tests.core.test_event_watcher_leases import event_app

    from cayu.observability.watchers import (
        EventWatcher,
        EventWatcherDeliveryStatus,
        InMemoryEventWatcherStore,
    )
    from cayu.sessions.event_queries import EventQuery

    gate, _ = releases

    async def run():
        store = InMemoryEventWatcherStore()
        app = await event_app(store)
        app._admission.release_admission = gate
        started, finish = threading.Event(), threading.Event()

        def handler(context):
            started.set()
            assert finish.wait(45)

        watcher = EventWatcher(name="retained", query=EventQuery(), handler=handler)
        parent = asyncio.create_task(app.run_event_watchers([watcher]))
        try:
            assert await asyncio.to_thread(started.wait, 30)
            gate.drain(revision=gate.status().revision)
            parent.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(parent, 10)
            assert gate.status().state == "draining"
            finish.set()
            assert await app.drain_event_watchers(timeout_s=15)
            assert (
                await store.load_state(watcher.name)
            ).delivery_status is EventWatcherDeliveryStatus.FAILED
            assert gate.status().state == "finished"
        finally:
            finish.set()
            await app.aclose()

    asyncio.run(run())


def test_cancellation_during_ticket_retirement_preserves_retry_owner(releases, monkeypatch):
    import threading

    from cayu.tasks._execution_settlement import (
        TaskExecutionSettlement,
        TaskExecutionSettlementPending,
        pending_task_execution_settlements,
    )

    gate, _ = releases
    started, finish = threading.Event(), threading.Event()
    retire = gate._finish

    def hold(holder):
        started.set()
        assert finish.wait(30)
        retire(holder)

    monkeypatch.setattr(gate, "_finish", hold)

    async def run():
        app = CayuApp(release_admission=gate, enable_logging=False)
        settlement = TaskExecutionSettlement(InMemoryTaskStore())

        async def pending():
            raise TaskExecutionSettlementPending(settlement)

        worker = asyncio.create_task(app._run_worker_step(pending))
        try:
            assert await asyncio.to_thread(started.wait, 15)
            worker.cancel()
            finish.set()
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await worker
            assert pending_task_execution_settlements(cancelled.value) == [settlement]
            assert not gate.status().holders
        finally:
            finish.set()
            await app.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["mounted", "standalone"])
def test_replacement_server_can_start_before_selection(releases, mode):
    from fastapi.testclient import TestClient
    from tests.server.test_startup_recovery_server import _server

    old, replacement = releases
    app = CayuApp(release_admission=replacement, enable_logging=False)
    server, _ = _server(app, mode)

    async def try_work():
        return await app._run_worker_step(lambda: asyncio.sleep(0, result="accepted"))

    with TestClient(server) as client:
        with pytest.raises(ApplicationAdmissionsSealed):
            client.portal.call(try_work)
        replacement.accept(revision=old.status().revision)
        assert client.portal.call(try_work) == "accepted"
    assert not replacement.status().holders


def test_periodic_recovery_survives_an_unselected_start(releases, monkeypatch):
    from cayu.runtime.orphaned_sessions import run_orphaned_session_reconciliation

    old, replacement = releases

    async def run():
        app = CayuApp(release_admission=replacement, enable_logging=False)
        stop = asyncio.Event()
        refused = asyncio.Event()
        reconcile = app.reconcile_orphaned_sessions
        reads = []

        async def observe(**options):
            try:
                return await reconcile(**options)
            except ApplicationAdmissionsSealed:
                refused.set()
                raise

        async def decisions():
            reads.append(replacement.status().state)
            stop.set()
            return []

        monkeypatch.setattr(app, "reconcile_orphaned_sessions", observe)
        monkeypatch.setattr(app._runtime_session_store, "list_decided_approvals", decisions)
        loop = asyncio.create_task(
            run_orphaned_session_reconciliation(app, stop, interval_seconds=0.01)
        )
        try:
            await asyncio.wait_for(refused.wait(), 15)
            assert not reads
            replacement.accept(revision=old.status().revision)
            await asyncio.wait_for(loop, 15)
            assert reads == ["accepting"]
        finally:
            stop.set()
            await loop
            await app.aclose()

    asyncio.run(run())


def test_startup_lease_retry_waits_for_reselection_without_losing_the_page(releases, monkeypatch):
    from cayu import RunRequest, SessionStatus
    from cayu.server import _application as server
    from cayu.sessions import InMemorySessionStore
    from cayu.sessions.records import SessionIdentity
    from cayu.sessions.recovery import RecoveryPlanRequest, RecoveryPlanSelection

    gate, _ = releases

    async def run():
        store = InMemorySessionStore()
        for name in ("waiting", "changed", "during-plan"):
            session = await store.create(
                RunRequest(agent_name="assistant", session_id=name, messages=[]),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
            await store.update_status(session.id, SessionStatus.RUNNING)
        app = CayuApp(release_admission=gate, session_store=store, enable_logging=False)
        original_plan = app.plan_recovery
        original_execute = app.execute_recovery
        left_intact = []
        refused = asyncio.Event()
        attempts = []
        pages = []
        step = app._run_worker_step

        async def observe(action):
            try:
                return await step(action)
            except ApplicationAdmissionsSealed:
                refused.set()
                raise

        async def delay(app, sessions, statuses):
            if sessions:
                attempts.append(tuple(sessions))
            return sessions, 0

        async def plan(request):
            pages.append(request.selection.session_ids)
            await store.update_status("during-plan", SessionStatus.INTERRUPTING)
            return await original_plan(request)

        async def execute(request):
            by_id = {item.item_id: item.session_id for item in request.plan.items}
            left_intact.extend(
                by_id[decision.item_id]
                for decision in request.decisions
                if decision.action.value == "leave_intact"
            )
            return await original_execute(request)

        monkeypatch.setattr(server, "_startup_execution_owner_retry_delay", delay)
        monkeypatch.setattr(app, "_run_worker_step", observe)
        monkeypatch.setattr(app, "plan_recovery", plan)
        monkeypatch.setattr(app, "execute_recovery", execute)
        request = RecoveryPlanRequest(
            selection=RecoveryPlanSelection(statuses={SessionStatus.RUNNING})
        )
        gate.drain(revision=gate.status().revision)
        retry = asyncio.create_task(
            server._retry_execution_owner_deferred_startup_recovery(
                app, request, ["waiting", "changed", "during-plan"]
            )
        )
        try:
            await asyncio.wait_for(refused.wait(), 15)
            assert not pages
            await store.update_status("changed", SessionStatus.INTERRUPTING)
            gate.accept(revision=gate.status().revision)
            await asyncio.wait_for(retry, 15)
            assert attempts == [("waiting", "changed", "during-plan")]
            assert pages == [("waiting", "during-plan")]
            assert left_intact == ["during-plan"]
            for name in ("changed", "during-plan"):
                assert (await store.load(name)).status == SessionStatus.INTERRUPTING
        finally:
            if not retry.done():
                retry.cancel()
            await asyncio.gather(retry, return_exceptions=True)
            await app.aclose()

    asyncio.run(run())


def test_admission_outage_preserves_shutdown_cancellation(releases, monkeypatch):
    import threading

    gate, _ = releases
    entered = threading.Event()
    resume = threading.Event()

    def offline(holder):
        entered.set()
        assert resume.wait(15)
        raise ConnectionError("offline")

    monkeypatch.setattr(gate, "_acquire", offline)

    async def run():
        app = CayuApp(release_admission=gate, enable_logging=False)
        task = asyncio.create_task(app.reconcile_orphaned_sessions(inactive_for_seconds=0))
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            task.cancel()
            resume.set()
            with pytest.raises(asyncio.CancelledError) as caught:
                await task
            assert isinstance(caught.value.__cause__, ConnectionError)
        finally:
            resume.set()
            await app.aclose()

    asyncio.run(run())


def test_timed_out_watcher_write_stays_counted_until_it_settles(releases):
    from tests.core.test_event_watcher_leases import event_app

    from cayu.observability.watchers import (
        EventWatcher,
        EventWatcherDeliveryStatus,
        InMemoryEventWatcherStore,
    )
    from cayu.sessions.event_queries import EventQuery

    gate, _ = releases

    async def run():
        finish = asyncio.Event()

        class SlowStore(InMemoryEventWatcherStore):
            async def mark_success(self, claim):
                try:
                    await finish.wait()
                except asyncio.CancelledError:
                    await finish.wait()
                return await super().mark_success(claim)

        store = SlowStore()
        app = await event_app(store)
        app._admission.release_admission = gate
        watcher = EventWatcher(
            name="late", query=EventQuery(), handler=lambda context: None, lease_seconds=1.5
        )
        try:
            result = await app.run_event_watchers([watcher])
            assert result[0].deliveries[0].status is EventWatcherDeliveryStatus.PUBLICATION_FAILED
            gate.drain(revision=gate.status().revision)
            assert not await app.drain_event_watchers(timeout_s=0.05)
            assert gate.status().state == "draining"
            finish.set()
            assert await app.drain_event_watchers(timeout_s=15)
            assert gate.status().state == "finished"
            assert (await store.load_state(watcher.name)).cursor_sequence == 1
        finally:
            finish.set()
            await app.aclose()

    asyncio.run(run())


def test_one_refusal_drains_the_worker_pool_even_if_reselected(releases, monkeypatch):
    gate, _ = releases

    async def run():
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, release_admission=gate, enable_logging=False)
        await store.create_task(TaskCreate(task_id="first", type="work"))
        await store.create_task(TaskCreate(task_id="second", type="work"))
        paused = asyncio.Event()
        refused = asyncio.Event()
        handled = []
        step = app._run_worker_step

        async def observe(action):
            try:
                return await step(action)
            except ApplicationAdmissionsSealed:
                refused.set()
                raise

        monkeypatch.setattr(app, "_run_worker_step", observe)

        async def handle(app, task, worker_id):
            handled.append(task.id)
            if len(handled) == 1:
                await asyncio.wait_for(paused.wait(), 15)
            elif len(handled) == 2:
                revision = gate.drain(revision=gate.status().revision)
                paused.set()
                await asyncio.wait_for(refused.wait(), 15)
                gate.accept(revision=revision)
                await store.create_task(TaskCreate(task_id="later", type="work"))
            await complete_managed_task(store, task, worker_id, {"done": True})

        try:
            count = await asyncio.wait_for(
                run_task_worker(
                    app,
                    store,
                    handle,
                    worker_id="pool",
                    concurrency=2,
                    max_tasks=3,
                    poll_interval_s=0.02,
                ),
                30,
            )
            assert sorted(handled) == ["first", "second"]
            assert count == 2
        finally:
            await app.aclose()

    asyncio.run(run())
