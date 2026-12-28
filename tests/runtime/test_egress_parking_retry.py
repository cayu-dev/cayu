"""A retried finalization hands its sandbox to the adoption handler, as the first one does."""

import asyncio
import functools

import pytest
from tests.core.test_context_view_admission import _ownership, _selection
from tests.core.test_context_views import _manifest_for_store, _replace_manifest
from tests.core.test_execution_profiles import (
    RecordingExecutionProfilePolicy,
    _adoption_handoff_factory,
    _AdoptionHandoffAdapter,
    _collect,
    _completed_provider,
    _OwnedEnvironmentAdoptionHandler,
)
from tests.core.test_prepared_admission_public import native_stores as native_stores
from tests.core.test_producer_queued_answer import (
    assert_still_queued,
    disposition,
    queue_behind_answer,
)
from tests.core.test_producer_unsaved_workspace import ENVIRONMENT, answering_producer

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.approvals import ResolutionActor, ResolutionActorSource
from cayu.egress import transitions
from cayu.egress.runtime import _EgressTeardownBinding
from cayu.environments import EnvironmentSpec
from cayu.environments.bindings import BoundWorkspace, SyncBinding, WorkspaceBinding
from cayu.environments.factory import EnvironmentFactoryRequest
from cayu.events import EventType
from cayu.runtime import _egress_allocation_parking as egress_parking
from cayu.runtime._egress_allocation_parking import EgressAllocationParking
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.runtime.session_closure import SessionClosureChildPolicy
from cayu.sessions import InMemorySessionStore
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.workspaces import LocalWorkspace

SESSION = "parked-on-retry"


class FailingSource(LocalWorkspace):
    """A source that refuses its first writes, and holds the next ones while ``slow`` is set."""

    failures = 1
    slow = False

    async def _write(self):
        if self.failures:
            self.failures -= 1
            raise OSError("The source is unavailable.")
        if self.slow:
            self.copying.set()
            await self.copied.wait()
            if self.failures:
                await self._write()

    def hold_writes(self):
        self.slow = True
        self.copying, self.copied = asyncio.Event(), asyncio.Event()

    async def write_bytes(self, *args, **kwargs):
        await self._write()
        return await super().write_bytes(*args, **kwargs)

    async def create_bytes(self, *args, **kwargs):
        await self._write()
        return await super().create_bytes(*args, **kwargs)


class Sandbox:
    """A real egress factory that copies ``target`` back to a failing ``source``."""

    def __init__(self, tmp_path, *, sync_back, failures=1):
        for name in ("source", "target"):
            (tmp_path / name).mkdir()
        self.target = tmp_path / "target"
        self.source = tmp_path / "source"
        self.workspace = FailingSource(self.source, workspace_id="source")
        self.workspace.failures = failures
        self.adapter = _AdoptionHandoffAdapter()
        self.binding = SyncBinding(
            target_workspace=LocalWorkspace(self.target, workspace_id="target"),
            sync_back=sync_back,
        )
        self.current = self.factory(1)
        self.next = self.factory(2)
        self.handler = _OwnedEnvironmentAdoptionHandler(target_factory=self.next)
        self.runners = []
        create = self.adapter.create_runner

        async def create_runner(request):
            self.runners.append(await create(request))
            return self.runners[-1]

        self.adapter.create_runner = create_runner

    def factory(self, generation):
        factory = _adoption_handoff_factory(
            adapter=self.adapter, generation=generation, allow_post=generation > 1
        )
        factory._inner_binding = self.binding
        factory._workspace_factory = lambda runner: self.workspace
        return factory

    def edit(self):
        (self.target / "edit.txt").write_text("edited")

    @property
    def saved(self):
        return (self.source / "edit.txt").exists()

    def parked(self):
        return dict(transitions._PARKED_EGRESS_ALLOCATIONS.get(id(self.handler), (None, {}))[1])


def application(sandbox, store, factory, provider, **options):
    app = CayuApp(
        session_store=store,
        egress_authority_adoption_handler=sandbox.handler,
        enable_logging=False,
        **options,
    )
    app.register_provider(provider, default=True)
    app.register_environment_factory(EnvironmentSpec(name="egress"), factory, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    return app


def edited_session(sandbox, store, **request):
    """An app, and a session of it whose model call edits the sandbox's workspace."""
    provider = _completed_provider()
    stream = provider.stream

    def edit_then_stream(*args, **kwargs):
        sandbox.edit()
        return stream(*args, **kwargs)

    provider.stream = edit_then_stream
    app = application(sandbox, store, sandbox.current, provider)
    return app, _collect(
        app.run(
            RunRequest(
                agent_name="assistant",
                session_id=SESSION,
                messages=[Message.text("user", "initial")],
                **request,
            )
        )
    )


async def failed_first_attempt(sandbox, store, **request):
    """Run a session whose copy-back fails, which keeps its environment for a retry."""
    app, session = edited_session(sandbox, store, **request)
    await session
    assert not sandbox.saved and sandbox.parked() == {}
    return app


def retry(app):
    return app._environment_lifecycle.drain_retained_cleanups(timeout_s=20)


async def adopt(sandbox, store):
    """Resume the session in the next generation, which adopts its parked sandbox."""
    candidate = application(
        sandbox,
        store,
        sandbox.next,
        _completed_provider(),
        execution_profile_policy=RecordingExecutionProfilePolicy(
            ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.ADOPT,
                reason="Authorize generation two on the retained allocation.",
                authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
            )
        ),
    )
    events = await _collect(
        candidate.resume(
            ResumeRequest(
                session_id=SESSION,
                messages=[Message.text("user", "use generation two")],
                profile_adoption=ExecutionProfileAdoptionIntent(
                    idempotency_key="adopt-after-retry",
                    reason="Adopt the exact retained allocation.",
                    requested_by=ResolutionActor(
                        subject="deployment-controller", source=ResolutionActorSource.SYSTEM
                    ),
                ),
            )
        )
    )
    return candidate, events


def test_retry_parks_the_sandbox_for_the_next_adoption(tmp_path):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always")
        store = InMemorySessionStore()
        app = await failed_first_attempt(sandbox, store)
        assert await retry(app)
        assert sandbox.saved
        (allocation,) = sandbox.parked().values()
        assert allocation.ready and not sandbox.runners[0].closed

        candidate, events = await adopt(sandbox, store)
        assert EventType.SESSION_COMPLETED in {event.type for event in events}
        assert sandbox.adapter.create_calls == sandbox.adapter.cutover_calls == 1
        # That turn parked the same sandbox again, and discarding it ends it.
        assert await candidate.discard_parked_egress_allocations(SESSION)
        assert sandbox.runners[0].closed and sandbox.parked() == {}

    asyncio.run(run())


@pytest.mark.parametrize("drain", ["discard", "shutdown"])
def test_a_sandbox_parked_by_a_retry_can_be_released(tmp_path, drain):
    async def run():
        # The second failure is a retry's own, which must give its reservation back too.
        sandbox = Sandbox(tmp_path, sync_back="always", failures=2)
        app = await failed_first_attempt(sandbox, InMemorySessionStore())
        with_error = await asyncio.gather(retry(app), return_exceptions=True)
        assert with_error != [True] and sandbox.parked() == {} and not sandbox.saved
        if drain == "discard":
            assert await retry(app)
            assert await app.discard_parked_egress_allocations(SESSION)
        else:
            assert await app.drain_environment_cleanups(timeout_s=20)
        assert sandbox.saved
        assert sandbox.runners[0].closed and sandbox.parked() == {}

    asyncio.run(run())


def test_a_retry_without_capacity_leaves_the_sandbox_for_a_later_one(tmp_path):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always")
        app = await failed_first_attempt(sandbox, InMemorySessionStore())
        lifecycle = app._environment_lifecycle
        other = await sandbox.current.create(
            EnvironmentFactoryRequest(
                session_id="other", agent_name="assistant", environment_name="egress"
            )
        )
        transitions._park_egress_authority_allocation(
            sandbox.handler,
            session_id="other",
            environment_name="egress",
            fingerprint="b" * 64,
            factory_result=other,
            max_parked_allocations=1,
        )
        (owner,) = lifecycle._active_environment_setups.values()
        owner.egress_parking._max_parked_allocations = 1
        refused = await asyncio.gather(retry(app), return_exceptions=True)
        assert refused != [True]
        # Nothing was copied or parked, and its owner still has it.
        assert not sandbox.saved and not sandbox.runners[0].closed
        assert list(sandbox.parked()) == [("other", "egress")]
        assert list(lifecycle._active_environment_setups.values()) == [owner]
        assert await app.discard_parked_egress_allocations("other")
        assert await retry(app)
        assert sandbox.saved and list(sandbox.parked()) == [(SESSION, "egress")]
        assert await app.discard_parked_egress_allocations(SESSION)

    asyncio.run(run())


def fail_once_after_parking(monkeypatch):
    """Interrupt what the egress binding records once its sandbox is parked or closed."""
    emit = _EgressTeardownBinding._emit_revoked
    interrupted = []

    async def interrupt_once(binding):
        if not interrupted:
            interrupted.append(binding)
            raise asyncio.CancelledError
        await emit(binding)

    monkeypatch.setattr(_EgressTeardownBinding, "_emit_revoked", interrupt_once)


async def parking_of(sandbox):
    """A bound sandbox and its parking, without a session."""
    result = await sandbox.current.create(
        EnvironmentFactoryRequest(
            session_id=SESSION, agent_name="assistant", environment_name="egress"
        )
    )
    binding, runner = result.environment.binding, result.environment.runner
    bound = await binding.bind(sandbox.workspace, runner, session_id=SESSION)
    parking = EgressAllocationParking(
        sandbox.handler,
        session_id=SESSION,
        environment_name="egress",
        fingerprint="a" * 64,
        factory_result=result,
        max_parked_allocations=1,
    )
    return binding, runner, bound, parking


def test_a_retry_does_not_wait_for_a_discard_of_an_earlier_event_loop(tmp_path, monkeypatch):
    sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
    ended = []

    async def never():
        await asyncio.Event().wait()

    async def leave_one_running():
        ended.append(asyncio.create_task(never()))
        await asyncio.sleep(0)

    asyncio.run(leave_one_running())
    reserve = egress_parking._reserve_egress_authority_allocation_parking

    def reserve_discarded(*args, **kwargs):
        reservation = reserve(*args, **kwargs)
        reservation.release_task = ended[0]
        return reservation

    async def run():
        *_, parking = await parking_of(sandbox)

        async def refuse():
            raise RuntimeError("reached the binding")

        with pytest.raises(RuntimeError, match="reached the binding"):
            await parking.finalize(refuse)

    monkeypatch.setattr(
        egress_parking, "_reserve_egress_authority_allocation_parking", reserve_discarded
    )
    asyncio.run(run())


def drain_for(app, call):
    """One of the two public ways to discard a parked sandbox, as a function of its timeout."""
    if call == "drain":
        return lambda timeout_s: app.drain_environment_cleanups(timeout_s=timeout_s)
    return lambda timeout_s: app.discard_parked_egress_allocations(SESSION, timeout_s=timeout_s)


async def drain_until_copying(app, sandbox):
    """Time a drain out while the retry that it started is still copying."""
    while not sandbox.workspace.copying.is_set():
        assert not await app.drain_environment_cleanups(timeout_s=0.3)


def assert_released(app, sandbox):
    """Nothing keeps the sandbox, its environment or the session's run any more."""
    lifecycle = app._environment_lifecycle
    assert sandbox.runners[0].closed and sandbox.parked() == {}
    assert not lifecycle._active_environment_setups
    assert not lifecycle._deferred_run_fence_release_tasks


@pytest.mark.parametrize("call", ["drain", "discard"])
def test_a_later_drain_waits_for_a_retry_that_outlasted_the_first(tmp_path, call):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always")
        app = await failed_first_attempt(sandbox, InMemorySessionStore())
        sandbox.workspace.hold_writes()
        drain = drain_for(app, call)
        # The first drain starts the retry, which outlasts it and every drain until it ends.
        await drain_until_copying(app, sandbox)
        for _ in range(2):
            started = asyncio.get_running_loop().time()
            assert not await drain(0.2)
            assert asyncio.get_running_loop().time() - started < 5
            (reservation,) = sandbox.parked().values()
            assert not reservation.draining and not sandbox.runners[0].closed
        waiting = asyncio.create_task(drain(20))
        await asyncio.sleep(0.05)
        sandbox.workspace.copied.set()
        assert await waiting
        assert sandbox.saved
        assert await app.drain_environment_cleanups(timeout_s=20)
        assert_released(app, sandbox)

    asyncio.run(run())


@pytest.mark.parametrize("failures", [0, 1, 2])
@pytest.mark.parametrize("call", ["drain", "discard"])
def test_a_drain_waits_for_a_first_attempt(tmp_path, call, failures):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        sandbox.workspace.hold_writes()
        app, session = edited_session(sandbox, InMemorySessionStore())
        running = asyncio.create_task(session)
        await sandbox.workspace.copying.wait()
        drain = drain_for(app, call)
        assert not await drain(0.2)
        assert not sandbox.runners[0].closed
        waiting = asyncio.create_task(drain(20))
        await asyncio.sleep(0.05)
        sandbox.workspace.failures = failures
        sandbox.workspace.copied.set()
        # A failed attempt gets one retry. If that fails too, the sandbox isn't drained.
        drained = failures < 2
        assert await waiting is drained
        assert sandbox.saved is drained and sandbox.runners[0].closed is drained
        events = {event.type for event in await running}
        assert (EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED in events) is (failures > 0)
        assert await drain(20)
        assert sandbox.saved
        assert_released(app, sandbox)

    asyncio.run(run())


def test_a_repeated_discard_reports_and_retries_a_failed_copy(tmp_path):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=1)
        store = InMemorySessionStore()
        app = await failed_first_attempt(sandbox, store)
        sandbox.workspace.failures = 3
        other = application(sandbox, store, sandbox.next, _completed_provider())
        # The registry has no entry between attempts, but the session's cleanup has the
        # sandbox. Each call retries once and tells the truth, also from another application.
        for left in (2, 1, 0):
            assert not await app.discard_parked_egress_allocations(SESSION)
            assert sandbox.workspace.failures == left and sandbox.parked() == {}
            assert not await other.discard_parked_egress_allocations(SESSION)
            assert sandbox.workspace.failures == left and not sandbox.runners[0].closed
        assert await app.discard_parked_egress_allocations(SESSION)
        assert sandbox.saved
        assert_released(app, sandbox)
        assert await other.discard_parked_egress_allocations(SESSION)

    asyncio.run(run())


@pytest.fixture(params=["sqlite", "postgres"])
def session_store(request, tmp_path):
    """Run a test's coroutine with a durable session store of its own."""
    dsn = request.getfixturevalue("postgres_test_dsn") if request.param == "postgres" else None

    async def with_store(run):
        if dsn is None:
            store = SQLiteSessionStore(tmp_path / "sessions.db")
        else:
            store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
            await store.ensure_schema()
        try:
            await run(store)
        finally:
            await store.close()

    return lambda run: asyncio.run(with_store(run))


async def plain_session(store, session_id, **request):
    """Run a session without an environment, and return its application."""
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(_completed_provider(), default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    await _collect(
        app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "initial")],
                **request,
            )
        )
    )
    return app


async def parked_below(sandbox, store, *ancestors):
    """The application of a finished session with a parked sandbox, below ``ancestors``."""
    parent = {}
    for ancestor in ancestors:
        await plain_session(store, ancestor, **parent)
        parent = {"parent_session_id": ancestor}
    app, session = edited_session(sandbox, store, **parent)
    await session
    assert len(sandbox.parked()) == 1
    return app


async def delete_tree(app, root, deletion):
    """Delete ``root`` with its descendants, alone or in a set. Returns whether it did."""
    if deletion == "set":
        return await app._delete_finished_session_set((root,)) == (root,)
    report = await app.delete_session(root, child_policy=SessionClosureChildPolicy.RECURSIVE)
    return report.complete


def assert_untouched(sandbox):
    assert not sandbox.runners[0].closed and len(sandbox.parked()) == 1


@pytest.mark.parametrize("root", [SESSION, "parent"])
@pytest.mark.parametrize("deletion", ["one", "set"])
def test_a_session_is_not_deleted_while_its_copy_fails(tmp_path, session_store, deletion, root):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=1)
        request = {}
        if root != SESSION:
            # The session is then deleted with its parent, which has no sandbox.
            await plain_session(store, root)
            request["parent_session_id"] = root
        app = await failed_first_attempt(sandbox, store, **request)

        def deleted():
            return delete_tree(app, root, deletion)

        sandbox.workspace.failures = 1
        if deletion == "one":
            with pytest.raises(ValueError, match="run fence"):
                await deleted()
        else:
            assert not await deleted()
        assert await store.load(SESSION) is not None
        assert not sandbox.saved and not sandbox.runners[0].closed
        # That was this deletion's own retry. The next one's succeeds.
        assert sandbox.workspace.failures == 0
        assert await deleted()
        assert await store.load(SESSION) is None and await store.load(root) is None
        assert sandbox.saved
        assert_released(app, sandbox)

    session_store(run)


def test_a_deletion_discards_every_sandbox_it_takes_after_an_unproven_walk(
    tmp_path, session_store, monkeypatch
):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        app = await parked_below(sandbox, store, "root")
        other = await plain_session(store, "sibling", parent_session_id="root")
        query = store.query_session_lineage
        walked = []

        async def query_lineage(request):
            # Another deletion takes the sibling while the first walk reaches it.
            if request.parent_session_id == "sibling" and not walked:
                walked.append(request)
                assert (await other.delete_session("sibling")).complete
            return await query(request)

        monkeypatch.setattr(store, "query_session_lineage", query_lineage)
        assert await delete_tree(app, "root", "one")
        assert walked and await store.load(SESSION) is None
        assert_released(app, sandbox)

    session_store(run)


@pytest.mark.parametrize("deletion", ["one", "set"])
def test_a_child_detached_during_a_deletion_keeps_its_sandbox(
    tmp_path, session_store, monkeypatch, deletion
):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        app = await parked_below(sandbox, store, "root", "middle")
        detached = []

        async def detach():
            if not detached:
                detached.append(
                    await app.delete_session(
                        "middle", child_policy=SessionClosureChildPolicy.DETACH
                    )
                )

        # After the deletion first read its tree, and before it claims that.
        name, owner = "session_descendant_ids", app
        if deletion == "set":
            name, owner = "plan_set", app._environment_registry.session_closure
        read = getattr(owner, name)

        async def read_then_detach(*args, **options):
            tree = await read(*args, **options)
            await detach()
            return tree

        monkeypatch.setattr(owner, name, read_then_detach)
        # The set is refused, because its plan is stale. One deletion reads the tree again.
        assert await delete_tree(app, "root", deletion) is (deletion == "one")
        assert detached[0].complete
        child = await store.load(SESSION)
        assert child is not None and child.parent_session_id is None
        assert_untouched(sandbox)
        assert await app.discard_parked_egress_allocations(SESSION)

    session_store(run)


def test_a_child_that_a_deletion_detaches_keeps_its_sandbox(tmp_path, session_store):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        app = await parked_below(sandbox, store, "root")
        report = await app.delete_session("root", child_policy=SessionClosureChildPolicy.DETACH)
        assert report.complete and await store.load("root") is None
        child = await store.load(SESSION)
        assert child is not None and child.parent_session_id is None
        assert_untouched(sandbox)
        assert await app.discard_parked_egress_allocations(SESSION)

    session_store(run)


@pytest.mark.parametrize("deletion", ["one", "set"])
def test_a_deletion_holds_its_tree_while_it_discards(
    tmp_path, session_store, monkeypatch, deletion
):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        app = await parked_below(sandbox, store, "root")
        views = []
        for session_id in ("root", SESSION):
            view = _replace_manifest(
                await _manifest_for_store(store, session_id), view_id=f"view-{session_id}"
            )
            await store.publish_context_view(view, publication_key=session_id)
            views.append(view)
        discard = app.discard_parked_egress_allocations
        attempts = []

        async def refused(call):
            (result,) = await asyncio.gather(call, return_exceptions=True)
            attempts.append(result)

        async def discard_during_changes(session_id, **options):
            if session_id == SESSION:
                resume = ResumeRequest(session_id=SESSION, messages=[Message.text("user", "more")])
                await refused(_collect(app.resume(resume)))
                await refused(plain_session(store, "late", parent_session_id=SESSION))
                await refused(app.delete_session(SESSION))
                other = {"root_session_id": "root", "plan_id": "another", "operation": "detach"}
                detach = store.detach_session_children
                await refused(detach("root", (SESSION,), closure_receipt=other))
                for view in views:
                    await refused(store.select_context_view(_selection(view, "late")))
            return await discard(session_id, **options)

        monkeypatch.setattr(app, "discard_parked_egress_allocations", discard_during_changes)
        assert await asyncio.wait_for(delete_tree(app, "root", deletion), 60)
        assert len(attempts) == 6
        assert all("owned by an unfinished recursive closure" in str(item) for item in attempts)
        assert await store.load("root") is None and await store.load(SESSION) is None
        assert await store.load("late") is None
        assert_released(app, sandbox)

    session_store(run)


def break_closing(sandbox):
    """Make the sandbox's close fail. Returns what repairs it."""
    (runner,) = sandbox.runners
    close = runner.close

    async def fail():
        raise RuntimeError("The provider can't be reached.")

    runner.close = fail
    return lambda: setattr(runner, "close", close)


@pytest.mark.parametrize("deletion", ["one", "set"])
@pytest.mark.parametrize("ancestors", [(), ("root",)], ids=["alone", "tree"])
def test_a_deletion_resumes_after_a_failed_discard(tmp_path, session_store, deletion, ancestors):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        app = await parked_below(sandbox, store, *ancestors)
        root = (*ancestors, SESSION)[0]
        repair = break_closing(sandbox)
        if deletion == "set":
            assert not await delete_tree(app, root, "set")
        for _ in range(2):
            with pytest.raises(ValueError, match="remains in flight"):
                await delete_tree(app, root, "one")
        assert_untouched(sandbox)
        assert await store.load(root) is not None and await store.load(SESSION) is not None
        # The deletion keeps its claim, so nothing can use the sessions in between.
        with pytest.raises(ValueError, match="owned by an unfinished recursive closure"):
            await plain_session(store, "late", parent_session_id=SESSION)
        repair()
        assert await delete_tree(app, root, "one")
        assert await store.load(root) is None and await store.load(SESSION) is None
        assert_released(app, sandbox)

    session_store(run)


def test_a_deletion_given_up_after_a_failed_discard_frees_the_session(tmp_path, session_store):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        app = await parked_below(sandbox, store)
        repair = break_closing(sandbox)
        with pytest.raises(ValueError, match="remains in flight"):
            await app.delete_session(SESSION)
        assert await app.release_session_closure(SESSION)
        repair()
        assert await app.discard_parked_egress_allocations(SESSION)
        assert_released(app, sandbox)
        # It takes a child and a new turn again, and a later deletion.
        await plain_session(store, "late", parent_session_id=SESSION)
        resume = ResumeRequest(session_id=SESSION, messages=[Message.text("user", "more")])
        events = await _collect(app.resume(resume))
        # This fake sandbox can't be rebuilt, so the turn that was admitted then fails.
        assert EventType.ENVIRONMENT_FACTORY_STARTED in {event.type for event in events}
        assert await delete_tree(app, SESSION, "one")

    session_store(run)


def test_a_deletion_checks_every_child_before_it_discards(tmp_path, session_store, monkeypatch):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        app = await parked_below(sandbox, store, "root")
        closure = app._environment_registry.session_closure
        admit = closure._require_dependent_admission
        refused = []

        async def refuse_claimed_child(session_id, *args, **options):
            # Only the check after the claim records its work.
            if session_id == SESSION and options.get("work") is not None:
                refused.append(session_id)
                raise ValueError("A dependent store refuses this child.")
            return await admit(session_id, *args, **options)

        with monkeypatch.context() as patched:
            patched.setattr(closure, "_require_dependent_admission", refuse_claimed_child)
            with pytest.raises(ValueError, match="stopped before durable completion"):
                await delete_tree(app, "root", "one")
        assert refused == [SESSION]
        assert_untouched(sandbox)
        assert await delete_tree(app, "root", "one")
        assert await store.load(SESSION) is None
        assert_released(app, sandbox)

    session_store(run)


@pytest.mark.parametrize("deletion", ["one", "set"])
@pytest.mark.parametrize("late", [False, True], ids=["before", "after-validation"])
def test_a_deletion_refused_for_a_childs_context_view_keeps_its_sandbox(
    tmp_path, session_store, monkeypatch, deletion, late
):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        app = await parked_below(sandbox, store, "root")
        manifest = await _manifest_for_store(store, SESSION)
        await store.publish_context_view(manifest, publication_key="publish")
        pins = []

        async def pin():
            pins.append(await store.select_context_view(_selection(manifest, "pin")))

        if late:
            validate = app.validate_session_closure

            async def validate_then_pin(*args, **options):
                inspection = await validate(*args, **options)
                await pin()
                return inspection

            with monkeypatch.context() as patched:
                patched.setattr(app, "validate_session_closure", validate_then_pin)
                with pytest.raises(ValueError, match="retention pin"):
                    await delete_tree(app, "root", "one")
        else:
            await pin()
        if deletion == "set":
            assert not await delete_tree(app, "root", "set")
        with pytest.raises(ValueError, match="retention pin"):
            await delete_tree(app, "root", "one")
        assert await store.load("root") is not None and await store.load(SESSION) is not None
        assert_untouched(sandbox)
        await store.transition_context_view_ownership(_ownership(pins[0], "release"))
        assert await delete_tree(app, "root", "one")
        assert await store.load("root") is None and await store.load(SESSION) is None
        assert_released(app, sandbox)

    session_store(run)


@pytest.mark.parametrize("ancestors", [(), ("root",)], ids=["alone", "tree"])
def test_another_process_finishes_a_deletion_that_stopped_after_its_discard(
    tmp_path, session_store, monkeypatch, ancestors
):
    async def run(store):
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        app = await parked_below(sandbox, store, *ancestors)
        root = (*ancestors, SESSION)[0]
        discard = app.discard_parked_egress_allocations

        async def discard_then_stop(session_id, **options):
            discarded = await discard(session_id, **options)
            if session_id == SESSION:
                assert discarded
                raise asyncio.CancelledError
            return discarded

        monkeypatch.setattr(app, "discard_parked_egress_allocations", discard_then_stop)
        with pytest.raises(asyncio.CancelledError):
            await delete_tree(app, root, "one")
        assert await store.load(root) is not None and await store.load(SESSION) is not None
        assert_released(app, sandbox)
        # Another worker shares only the session store.
        worker = CayuApp(session_store=store, enable_logging=False)
        assert await delete_tree(worker, root, "one")
        assert await store.load(root) is None and await store.load(SESSION) is None

    session_store(run)


def test_a_discard_during_a_turn_reports_the_sandbox_it_will_park(tmp_path):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        answers = []
        provider = _completed_provider()
        stream = provider.stream

        async def discard_then_stream(*args, **kwargs):
            started = asyncio.get_running_loop().time()
            answers.append(await app.discard_parked_egress_allocations(SESSION, timeout_s=60))
            assert asyncio.get_running_loop().time() - started < 30
            async for event in stream(*args, **kwargs):
                yield event

        provider.stream = discard_then_stream
        app = application(sandbox, InMemorySessionStore(), sandbox.current, provider)
        await _collect(
            app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=SESSION,
                    messages=[Message.text("user", "initial")],
                )
            )
        )
        assert answers == [False] and len(sandbox.parked()) == 1
        assert await app.discard_parked_egress_allocations(SESSION)
        assert_released(app, sandbox)

    asyncio.run(run())


class OptionalSave(WorkspaceBinding):
    """An app's own binding with the defaults: a failed save is reported and not retried."""

    def __init__(self, failures):
        self.failures = failures

    async def bind(self, workspace, runner, **unused):
        return BoundWorkspace(workspace=workspace, runner=runner)

    async def finalize(self, bound, *, outcome=None, metadata=None):
        if self.failures:
            self.failures -= 1
            raise OSError("The binding could not save.")


@pytest.mark.parametrize("end", ["adopt", "discard"])
def test_a_sandbox_outlives_a_failed_save_that_is_not_retried(tmp_path, end):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        sandbox.current._inner_binding = sandbox.next._inner_binding = binding = OptionalSave(1)
        store = InMemorySessionStore()
        app, session = edited_session(sandbox, store)
        types = [event.type for event in await session]
        assert types[-1] == EventType.SESSION_COMPLETED and binding.failures == 0
        assert EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED in types
        # Nothing will finalize the binding again, so the handler has the sandbox by now.
        assert not app._environment_lifecycle._active_environment_setups
        (allocation,) = sandbox.parked().values()
        assert allocation.ready and not sandbox.runners[0].closed
        if end == "adopt":
            app, events = await adopt(sandbox, store)
            assert events[-1].type == EventType.SESSION_COMPLETED
            assert sandbox.adapter.create_calls == sandbox.adapter.cutover_calls == 1
        assert await app.discard_parked_egress_allocations(SESSION)
        assert_released(app, sandbox)

    asyncio.run(run())


@pytest.mark.parametrize("state", ["parked", "draining", "discarded", "handed over", "not parked"])
def test_a_released_binding_hands_over_only_a_parked_sandbox(tmp_path, state):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        binding, runner, bound, parking = await parking_of(sandbox)

        async def fail():
            if state != "not parked":
                await binding.finalize(bound, outcome=transitions._EGRESS_AUTHORITY_PARKED_OUTCOME)
                runner._retain_authority_parking_cancellation(asyncio.CancelledError(), 1)
            if state != "handed over":
                raise RuntimeError("The attempt failed.")

        await asyncio.gather(parking.finalize(fail), return_exceptions=True)
        if state == "not parked":
            parking.binding_released()
            assert sandbox.parked() == {}
            await binding.finalize(bound, outcome="completed")
            return
        (reservation,) = sandbox.parked().values()
        assert reservation.ready is (state == "handed over")
        reservation.draining = state == "draining"
        if state == "discarded":
            assert await transitions._drain_parked_egress_authority_allocations(
                sandbox.handler, timeout_s=5
            )
        parking.binding_released()
        assert reservation.ready is (state in ("parked", "handed over"))
        assert len(sandbox.parked()) == (state != "discarded")
        if state == "parked":
            # The next turn's caller must not get this turn's cancellation.
            assert runner._take_authority_parking_cancellation() == (None, 0)
        reservation.draining = False
        assert await transitions._drain_parked_egress_authority_allocations(
            sandbox.handler, timeout_s=5
        )
        assert runner.is_closed and sandbox.parked() == {}

    asyncio.run(run())


class RequiredSave(OptionalSave):
    """One that must save, but doesn't ask for a quiet sandbox to do it."""

    def _completion_requires_successful_finalization(self, bound):
        return True


@pytest.mark.parametrize("call", ["drain", "discard"])
def test_a_failed_save_outlives_its_discarded_sandbox(tmp_path, call):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        sandbox.current._inner_binding = binding = RequiredSave(3)
        app, session = edited_session(sandbox, InMemorySessionStore())
        await session
        # This sandbox was parked in spite of the failure.
        (reservation,) = sandbox.parked().values()
        assert not reservation.ready and binding.failures == 2
        drain = drain_for(app, call)
        for left in (1, 0):
            # A retry comes first. The sandbox goes, but the save stays owed and reported.
            assert not await drain(20)
            assert binding.failures == left
            assert sandbox.runners[0].closed and sandbox.parked() == {}
        assert await drain(20)
        assert_released(app, sandbox)

    asyncio.run(run())


def test_a_cancelled_drain_leaves_the_running_retry_alone(tmp_path):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always")
        app = await failed_first_attempt(sandbox, InMemorySessionStore())
        sandbox.workspace.hold_writes()
        await drain_until_copying(app, sandbox)
        waiting = asyncio.create_task(app.discard_parked_egress_allocations(SESSION))
        await asyncio.sleep(0.05)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        sandbox.workspace.copied.set()
        assert await retry(app)
        (reservation,) = sandbox.parked().values()
        assert reservation.ready and sandbox.saved
        assert await app.drain_environment_cleanups(timeout_s=20)
        assert_released(app, sandbox)

    asyncio.run(run())


def test_a_drain_reports_a_sandbox_that_a_retry_parks_at_its_deadline(tmp_path, monkeypatch):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always")
        app = await failed_first_attempt(sandbox, InMemorySessionStore())
        lifecycle = app._environment_lifecycle
        settle = lifecycle.drain_retained_cleanups

        async def use_the_whole_budget(*, timeout_s):
            deadline = asyncio.get_running_loop().time() + timeout_s
            drained = await settle(timeout_s=20)
            assert drained and len(sandbox.parked()) == 1
            await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()) + 0.05)
            return drained

        monkeypatch.setattr(lifecycle, "drain_retained_cleanups", use_the_whole_budget)
        close = sandbox.adapter.finalize_runner

        async def slow_close(runner, *, outcome):
            await asyncio.sleep(0.2)
            return await close(runner, outcome=outcome)

        sandbox.adapter.finalize_runner = slow_close
        assert not await app.drain_environment_cleanups(timeout_s=1)
        assert len(sandbox.parked()) == 1
        monkeypatch.undo()
        assert await app.drain_environment_cleanups(timeout_s=20)
        assert_released(app, sandbox)

    asyncio.run(run())


@pytest.mark.parametrize("release", ["ends", "fails", "attempt-cancelled"])
def test_an_attempt_waits_for_a_discard_that_started_first(tmp_path, monkeypatch, release):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        closing, close = asyncio.Event(), asyncio.Event()
        finalize_runner = sandbox.adapter.finalize_runner

        async def hold_close(runner, *, outcome):
            closing.set()
            await close.wait()
            if release == "fails" and not sandbox.closable:
                raise RuntimeError("The provider is unavailable.")
            return await finalize_runner(runner, outcome=outcome)

        sandbox.closable = False
        sandbox.adapter.finalize_runner = hold_close
        binding, runner, bound, parking = await parking_of(sandbox)
        fail_once_after_parking(monkeypatch)
        attempts = []

        async def finalize():
            attempts.append(runner.is_closed)
            return await binding.finalize(
                bound, outcome=transitions._EGRESS_AUTHORITY_PARKED_OUTCOME
            )

        with pytest.raises(asyncio.CancelledError):
            await parking.finalize(finalize)
        assert runner.is_parked_for_authority_adoption

        async def drain(timeout_s):
            return await transitions._drain_parked_egress_authority_allocations(
                sandbox.handler, timeout_s=timeout_s
            )

        assert not await drain(0.1)
        await asyncio.wait_for(closing.wait(), 20)
        again = asyncio.create_task(parking.finalize(finalize))
        await asyncio.sleep(0.05)
        # It doesn't touch the closing runner, and the discard doesn't wait for it.
        assert len(attempts) == 1 and not again.done()
        if release == "attempt-cancelled":
            again.cancel()
            with pytest.raises(asyncio.CancelledError):
                await again
            again = asyncio.create_task(parking.finalize(finalize))
        close.set()
        await asyncio.wait_for(again, 20)
        assert attempts == [False, release != "fails"]
        if release == "fails":
            # The entry still owns the sandbox, and a later drain tries again.
            (reservation,) = sandbox.parked().values()
            assert reservation.draining and not sandbox.runners[0].closed
            sandbox.closable = True
            with pytest.raises(BaseExceptionGroup):
                await drain(20)
        assert await drain(20)
        assert sandbox.runners[0].closed and sandbox.parked() == {}

    asyncio.run(run())


@pytest.mark.parametrize("call", ["drain", "discard"])
def test_a_sandbox_whose_attempt_failed_after_parking_can_be_discarded(tmp_path, monkeypatch, call):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        fail_once_after_parking(monkeypatch)
        app, session = edited_session(sandbox, InMemorySessionStore())
        await asyncio.gather(session, return_exceptions=True)
        (reservation,) = sandbox.parked().values()
        assert not reservation.ready and sandbox.saved
        assert app._environment_lifecycle._active_environment_setups
        if call == "discard":
            assert await app.discard_parked_egress_allocations(SESSION)
            assert sandbox.runners[0].closed and sandbox.parked() == {}
        # The retry finds its sandbox gone, needs no entry for it and lets go of the session.
        assert await app.drain_environment_cleanups(timeout_s=20)
        assert_released(app, sandbox)

    asyncio.run(run())


def test_a_drain_drops_an_entry_whose_sandbox_was_not_parked(tmp_path):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        binding, runner, bound, parking = await parking_of(sandbox)
        transitions._reserve_egress_authority_allocation_parking(
            sandbox.handler,
            session_id=SESSION,
            environment_name="egress",
            fingerprint="a" * 64,
            factory_result=parking._factory_result,
            max_parked_allocations=1,
        )
        assert await transitions._drain_parked_egress_authority_allocations(
            sandbox.handler, timeout_s=5
        )
        assert sandbox.parked() == {} and not runner.is_closed
        await binding.finalize(bound, outcome="completed")
        assert runner.is_closed

    asyncio.run(run())


@pytest.mark.parametrize("discarded", [False, True])
def test_an_attempt_that_fails_after_parking_keeps_its_reservation(tmp_path, discarded):
    async def run():
        sandbox = Sandbox(tmp_path, sync_back="always", failures=0)
        binding, runner, bound, parking = await parking_of(sandbox)
        stale = asyncio.CancelledError()

        async def finalize():
            return await binding.finalize(
                bound, outcome=transitions._EGRESS_AUTHORITY_PARKED_OUTCOME
            )

        async def settled():
            """What finalizing the binding again does once it has parked."""

        async def fail_after_parking():
            await finalize()
            runner._retain_authority_parking_cancellation(stale, 1)
            raise RuntimeError("The attempt failed after parking.")

        with pytest.raises(RuntimeError, match="after parking"):
            await parking.finalize(fail_after_parking)
        (reservation,) = sandbox.parked().values()
        assert runner.is_parked_for_authority_adoption and not reservation.ready
        if discarded:
            assert await transitions._drain_parked_egress_authority_allocations(
                sandbox.handler, timeout_s=5
            )
            await parking.finalize(settled)
            assert sandbox.parked() == {}
            return

        async def finalize_cancelled():
            runner._retain_authority_parking_cancellation(fresh, 2)

        # Only the cancellation of this attempt's own caller is handed on.
        fresh = asyncio.CancelledError()
        _, cancellation, requests = await parking.finalize(finalize_cancelled)
        assert (cancellation, requests) == (fresh, 2)
        assert list(sandbox.parked().values()) == [reservation] and reservation.ready
        # Once the handler owns the sandbox, another attempt doesn't register it again.
        assert await transitions._drain_parked_egress_authority_allocations(
            sandbox.handler, timeout_s=5
        )
        await parking.finalize(settled)
        assert sandbox.parked() == {}

    asyncio.run(run())


@pytest.mark.anyio
async def test_retry_for_a_completed_turn_parks_its_sandbox(native_stores, monkeypatch, tmp_path):
    sandbox = Sandbox(tmp_path, sync_back="on_success")
    monkeypatch.setattr(
        CayuApp,
        "__init__",
        functools.partialmethod(
            CayuApp.__init__, egress_authority_adoption_handler=sandbox.handler
        ),
    )
    monkeypatch.setattr(
        CayuApp,
        "register_environment",
        lambda app, environment, default: app.register_environment_factory(
            ENVIRONMENT, sandbox.current, default=default
        ),
    )

    async def keep_nothing(*args, **kwargs):
        """A producer can't store reconnect metadata yet, which parking doesn't read."""

    monkeypatch.setattr(
        EnvironmentLifecycle, "_checkpoint_factory_reconnect_metadata", keep_nothing
    )
    queue_behind_answer(monkeypatch, before=sandbox.edit)
    app, _, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, None
    )
    await asyncio.gather(execute(), return_exceptions=True)
    assert not sandbox.saved and sandbox.parked() == {}
    assert await disposition(app, command) == "stopped"
    assert await retry(app)
    assert sandbox.saved and not sandbox.runners[0].closed
    (allocation,) = sandbox.parked().values()
    assert allocation.ready
    # The edits are kept, but an answer that was reported as lost stays lost.
    assert await disposition(app, command) == "stopped"
    await assert_still_queued(native_stores[1], session)
    assert await app.discard_parked_egress_allocations(session.id)
    assert sandbox.runners[0].closed and sandbox.parked() == {}
