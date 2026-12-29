"""Two sessions in two processes must not have one workspace at once."""

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.core import test_deferred_environments as deferred
from tests.core.late_copy_back_support import MARKER, Worker, open_store
from tests.core.session_retention_conformance import RetentionHarness, create_retention_session
from tests.core.test_owed_files_before_next_turn import Source
from tests.environments import test_durable_shared_allocations as shared

import cayu.runtime._native_workspace_writes as native
import cayu.runtime._workspace_claims as workspace_claims
from cayu import CayuApp, EventType, Message, RunRequest, SessionStatus, run_to_completion
from cayu.environments import EnvironmentSpec, WorkspaceChangedSinceLoss, WorkspaceInUse
from cayu.environments.bindings import SyncBinding
from cayu.environments.factory import EnvironmentFactoryOperation
from cayu.runners import LocalRunner
from cayu.runtime._shared_allocation_records import (
    SharedAllocationRecord,
    SharedAllocationSnapshot,
)
from cayu.runtime._workspace_claims import allocation_is_over, workspace_place
from cayu.runtime.local_execution_attempts import _UNAVAILABLE_LOCAL_EXECUTION_HOST_IDENTITY
from cayu.sessions import InMemorySessionStore, SessionIdentity
from cayu.sessions._workspace_claims import (
    CommandNotesFile,
    WorkspaceClaim,
    session_owes_files,
)
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.sessions.checkpoints import UNSAVED_BIND_CHECKPOINT_KEY
from cayu.sessions.queries import SessionQuery
from cayu.sessions.recovery import IncompleteSessionRecoveryAction, IncompleteSessionRecoveryRequest
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.workflows import StepError, WorkflowBase, WorkflowSpec, step
from cayu.workspaces import LocalWorkspace, RunnerWorkspace

REFUSED = "is already bound by an active session"


class Folders(Worker):
    """A worker whose source and target are given by their paths."""

    def __init__(self, location, source, target, session_id):
        self._folders = Path(source), Path(target)
        super().__init__(location, Path(source).parent, session_id)

    def register_sandbox(self):
        self.source, self.target = self._folders
        super().register_sandbox()


def _say(word):
    print(word, flush=True)


async def _wait_for_a_line():
    await asyncio.to_thread(sys.stdin.readline)


async def _held(location, source, target, session_id, stop_at):
    """The other process: it says ``ready`` at ``stop_at`` and goes on after a line."""

    worker = Folders(location, source, target, session_id)

    async def wait():
        _say("ready")
        await _wait_for_a_line()

    if stop_at == "start":
        await worker.store.load(session_id)
        await wait()
        await _tell(worker)
    elif stop_at == "claimed":
        take = worker.store._take_workspace_claim

        async def take_and_wait(claim, **options):
            taken = await take(claim, **options)
            await wait()
            return taken

        worker.store._take_workspace_claim = take_and_wait
        await worker.run()
    elif stop_at == "model":
        await worker.run(while_model_runs=wait)
    elif stop_at == "owed":
        await worker.interrupt_with_copy_back_owed()
        await wait()
        worker.let_copy_go()
        await worker.app.drain_environment_cleanups(timeout_s=30)
    elif stop_at == "settled":
        release = worker.store._release_workspace_claims

        async def wait_and_release(claims, *, unless_files_are_owed):
            await wait()
            return await release(claims, unless_files_are_owed=unless_files_are_owed)

        worker.store._release_workspace_claims = wait_and_release
        await worker.run()
    _say("ended")
    await worker.close()


async def _tell(worker):
    """Run a turn that stays in its model call until the other process had its try."""

    async def wait():
        _say("bound")
        await _wait_for_a_line()

    await worker.run(while_model_runs=wait)
    status = (await worker.store.load(worker.session_id)).status
    if status is SessionStatus.FAILED:
        _say("refused")


class Other:
    """A worker in a process of its own."""

    def __init__(self, process, session_id):
        self.process, self.session_id = process, session_id

    async def says(self):
        # A process that dies says "" at once. How long one takes to start is the machine's.
        return (await self.process.stdout.readline()).decode().strip()

    async def go_on(self):
        self.process.stdin.write(b"\n")
        await self.process.stdin.drain()

    async def kill(self):
        self.process.send_signal(signal.SIGKILL)
        await self.process.wait()

    async def finish(self):
        await self.go_on()
        while (word := await self.says()) != "ended":
            assert word, "the other process died"
        await self.process.wait()


@pytest.fixture(params=["sqlite", "postgres"])
def place(request, tmp_path):
    """The store that the processes share, and their folders."""

    location = (
        request.getfixturevalue("postgres_dsn")
        if request.param == "postgres"
        else str(tmp_path / "sessions.sqlite")
    )
    for name in ("source", "other-source", "target"):
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{name}.txt").write_text(name)
    return Place(location, tmp_path)


class Place:
    def __init__(self, location, root):
        self.location, self.root = location, root

    def worker(self, source="other-source", target="target", session_id=None):
        return Folders(
            self.location,
            self.root / source,
            self.root / target,
            session_id or f"second-{uuid.uuid4().hex}",
        )

    @contextlib.asynccontextmanager
    async def other(self, stop_at, source="source", target="target"):
        session_id = f"first-{uuid.uuid4().hex}"
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "tests.core.test_workspace_claims",
            self.location,
            str(self.root / source),
            str(self.root / target),
            session_id,
            stop_at,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        other = Other(process, session_id)
        try:
            assert await other.says() == "ready"
            yield other
        finally:
            if process.returncode is None:
                await other.kill()


async def _status(worker, session_id=None):
    return (await worker.store.load(session_id or worker.session_id)).status


async def _is_refused(place, **folders):
    """Whether a new session is refused, which must leave the folders as they are."""

    before = _files(place.root)
    worker = place.worker(**folders)
    try:
        await worker.run()
        if await _status(worker) is SessionStatus.COMPLETED:
            return False
        events = await worker.store.load_events(worker.session_id)
        assert any(REFUSED in str(event.payload) for event in events)
        assert _files(place.root) == before
        assert await worker.store._load_workspace_claims(worker.session_id) == ()
        return True
    finally:
        await worker.close()


def _files(root):
    return {
        str(path.relative_to(root)): path.read_text()
        for folder in ("source", "other-source", "target")
        for path in sorted((root / folder).rglob("*"))
        if path.is_file()
    }


async def _recover(place, session_id):
    worker = place.worker(source="source", session_id=session_id)
    try:
        while True:
            result = await worker.app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=0)
            )
            if IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER not in result.actions:
                return await worker.store._load_workspace_claims(session_id)
            await asyncio.sleep(0.1)
    finally:
        await worker.close()


@pytest.mark.parametrize("stop_at", ["claimed", "model", "owed"])
def test_a_workspace_is_refused_until_the_other_process_is_done(place, stop_at):
    async def scenario():
        async with place.other(stop_at) as other:
            assert await _is_refused(place)
            await other.finish()
        assert not await _is_refused(place)

    asyncio.run(scenario())


@pytest.mark.parametrize("stop_at", ["claimed", "model", "owed"])
def test_a_killed_process_keeps_its_workspace_until_its_session_is_recovered(place, stop_at):
    async def scenario():
        async with place.other(stop_at) as other:
            await other.kill()
            assert await _is_refused(place)
            assert await _recover(place, other.session_id) == ()
        if stop_at == "owed":
            assert (place.root / "source" / "answer.txt").read_text() == "saved answer"
        assert not await _is_refused(place)

    asyncio.run(scenario())


def test_the_files_of_a_lost_run_keep_its_workspace_until_they_are_saved(place, monkeypatch):
    """A killed worker stored no marker. The record of its bind says as much."""

    source = Source(monkeypatch)

    async def scenario():
        async with place.other("model") as other:
            await other.kill()
            (place.root / "target" / "draft.txt").write_text("of the lost run")
            source.away = True
            (claim,) = await _recover(place, other.session_id)
            worker = place.worker()
            session = await worker.store.load(other.session_id)
            assert session.status in (SessionStatus.FAILED, SessionStatus.INTERRUPTED)
            checkpoint = await worker.store.load_checkpoint(other.session_id)
            if MARKER not in checkpoint:
                assert checkpoint[UNSAVED_BIND_CHECKPOINT_KEY]["bind_id"] == claim.bind_id
            await worker.close()
            assert await _is_refused(place)
            source.away = False
            assert await _recover(place, other.session_id) == ()
        assert (place.root / "source" / "draft.txt").read_text() == "of the lost run"
        assert not await _is_refused(place)

    asyncio.run(scenario())


def test_a_bind_that_nobody_has_saved_keeps_its_claim(store):
    """By the session's status, whether its binding copies back then, and who can reach it."""

    keeps = {
        (SessionStatus.RUNNING, True, True): True,
        # Recovery may still go on with the run in the sandbox that it had.
        (SessionStatus.RUNNING, False, True): True,
        (SessionStatus.RUNNING, True, False): True,
        (SessionStatus.INTERRUPTED, True, True): True,
        (SessionStatus.INTERRUPTED, True, None): True,
        (SessionStatus.INTERRUPTED, False, True): False,
        # A person has to give the files up.
        (SessionStatus.INTERRUPTED, True, False): True,
        (SessionStatus.FAILED, True, True): True,
        (SessionStatus.FAILED, True, None): True,
        (SessionStatus.FAILED, False, True): False,
        # Nobody can save them.
        (SessionStatus.FAILED, True, False): False,
        # It has saved them. Nobody would ever settle the record.
        (SessionStatus.COMPLETED, True, True): False,
        (SessionStatus.COMPLETED, False, True): False,
    }

    async def scenario():
        found = {}
        for status, owed_after_stop, reattaches in keeps:
            session_id = f"{status.value}-{owed_after_stop}-{reattaches}"
            session = await store.create(
                RunRequest(
                    agent_name="agent", session_id=session_id, messages=[Message.text("user", "go")]
                ),
                identity=SessionIdentity(provider_name="fake", model="fake"),
            )
            claim = WorkspaceClaim(
                claim_id=session_id,
                session_id=session_id,
                session_instance_id=session.instance_id,
                run_epoch=session.run_epoch,
                places=(("source", session_id),),
            )
            assert await store._take_workspace_claim(claim) == ()
            await store.update_status(session_id, status)

            async def names(record, session_id=session_id):
                await store.transform_checkpoint(
                    session_id,
                    lambda _session, checkpoint: {
                        **{
                            key: value
                            for key, value in (checkpoint or {}).items()
                            if key != UNSAVED_BIND_CHECKPOINT_KEY
                        },
                        **record,
                    },
                )

            async def release(session_id=session_id, claim=claim):
                await store._release_workspace_claims([claim], unless_files_are_owed=True)
                return await store._load_workspace_claims(session_id) == ()

            unsaved = {
                "version": 1,
                "environment_name": "sandbox",
                "binding_generation_id": "generation",
                "bind_id": "bind",
                "operation_key": "operation",
                "owed_after_stop": owed_after_stop,
                **({} if reattaches is None else {"reattaches": reattaches}),
            }
            await names({UNSAVED_BIND_CHECKPOINT_KEY: unsaved})
            found[status, owed_after_stop, reattaches] = not await release()
            assert found[status, owed_after_stop, reattaches] == session_owes_files(
                status, await store.load_checkpoint(session_id)
            )
            await names({})
            assert await release()
        assert found == keeps
        if not isinstance(store, InMemorySessionStore):
            await store.close()

    asyncio.run(scenario())


def test_a_process_killed_before_it_releases_holds_nobody_up(place):
    async def scenario():
        async with place.other("settled") as other:
            await other.kill()
            worker = place.worker()
            assert await worker.store._load_workspace_claims(other.session_id)
            await worker.close()
        assert not await _is_refused(place)

    asyncio.run(scenario())


def test_of_two_processes_that_bind_at_once_one_is_refused(place):
    async def scenario():
        async with place.other("start") as one, place.other("start") as two:
            await asyncio.gather(one.go_on(), two.go_on())
            words = await asyncio.gather(one.says(), two.says())
            assert sorted(words) == ["bound", "refused"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("held", "wanted", "refused"),
    [
        ("target", "target/inner", True),
        ("target/inner", "target", True),
        ("target/inner", "target/beside", False),
    ],
)
def test_a_folder_inside_the_workspace_is_the_same_workspace(place, held, wanted, refused):
    for name in ("inner", "beside"):
        (place.root / "target" / name).mkdir()

    async def scenario():
        async with place.other("model", target=held):
            assert await _is_refused(place, target=wanted) is refused

    asyncio.run(scenario())


def test_a_source_that_another_session_copies_back_to_is_refused(place):
    (place.root / "other-target").mkdir()

    async def scenario():
        async with place.other("model"):
            assert await _is_refused(place, source="source", target="other-target")

    asyncio.run(scenario())


def test_an_erased_session_has_no_workspace(place):
    async def scenario():
        worker = place.worker(source="source")
        await _run_without_release(worker)
        assert await worker.app.delete_session(worker.session_id) is not None
        assert await worker.store._load_workspace_claims(worker.session_id) == ()
        await worker.close()
        assert not await _is_refused(place)

    asyncio.run(scenario())


def test_discarding_the_sandbox_of_a_lost_session_frees_its_workspace(place):
    async def scenario():
        async with place.other("owed") as other:
            await other.kill()
            worker = place.worker(source="source", session_id=other.session_id)
            await _discard(worker, other.session_id)
            checkpoint = await worker.store.load_checkpoint(other.session_id)
            assert MARKER not in checkpoint
            assert await worker.store._load_workspace_claims(other.session_id) == ()
            await worker.close()
        assert not await _is_refused(place)

    asyncio.run(scenario())


async def _discard(worker, session_id):
    from cayu.sessions.records import SessionStatusConflict

    while True:
        try:
            return await worker.app.discard_session_sandbox(session_id, reason="not needed")
        except SessionStatusConflict:
            # The lease of the killed process still runs.
            await asyncio.sleep(0.2)


async def _run_without_release(worker):
    async def fail(*_args, **_kwargs):
        raise RuntimeError("store unreachable")

    with pytest.MonkeyPatch.context() as fault:
        fault.setattr(worker.store, "_release_workspace_claims", fail)
        await worker.run()
    assert await _status(worker) is SessionStatus.COMPLETED
    assert await worker.store._load_workspace_claims(worker.session_id)


@pytest.mark.parametrize("interrupted", [False, True])
def test_a_copy_back_that_succeeds_on_retry_ends_the_claim(place, interrupted):
    async def scenario():
        worker = place.worker()

        async def full(_self, _path, _content):
            raise OSError("disk full")

        async def break_the_copy_back():
            fault.setattr(LocalWorkspace, "write_bytes", full)
            if interrupted:
                request = InterruptSessionRequest(session_id=worker.session_id, reason="stop")
                async for _ in worker.app.interrupt_session(request):
                    pass

        with pytest.MonkeyPatch.context() as fault:
            with contextlib.suppress(Exception):
                await worker.run(while_model_runs=break_the_copy_back)
            marker = (await worker.store.load_checkpoint(worker.session_id)).get(MARKER)
            print("marker:", marker and marker["outcome"], await _status(worker))
            assert await worker.store._load_workspace_claims(worker.session_id)
        assert await worker.app.drain_environment_cleanups(timeout_s=30)
        assert (worker.source / "answer.txt").read_text() == "saved answer"
        assert await worker.store._load_workspace_claims(worker.session_id) == ()
        await worker.close()

    asyncio.run(scenario())


def test_a_failed_release_leaves_nothing_held(place):
    async def scenario():
        first = place.worker(source="source")
        await _run_without_release(first)
        await first.close()
        assert not await _is_refused(place)

    asyncio.run(scenario())


def test_a_turn_writes_one_claim_and_one_release(place, monkeypatch):
    async def scenario():
        worker = place.worker()
        calls = []
        for name in ("_take_workspace_claim", "_release_workspace_claims"):
            original = getattr(worker.store, name)

            async def counted(*args, _name=name, _original=original, **kwargs):
                calls.append(_name)
                return await _original(*args, **kwargs)

            monkeypatch.setattr(worker.store, name, counted)
        await worker.run()
        assert calls == ["_take_workspace_claim", "_release_workspace_claims"]
        await worker.resume()
        assert calls == ["_take_workspace_claim", "_release_workspace_claims"] * 2
        assert await worker.store._load_workspace_claims(worker.session_id) == ()
        await worker.close()

    asyncio.run(scenario())


def test_a_host_without_an_identity_says_so_and_goes_on(place, monkeypatch):
    monkeypatch.setattr(
        workspace_claims,
        "local_execution_host_identity",
        lambda: _UNAVAILABLE_LOCAL_EXECUTION_HOST_IDENTITY,
    )

    async def scenario():
        worker = place.worker()
        await worker.run()
        assert await _status(worker) is SessionStatus.COMPLETED
        events = await worker.store.load_events(worker.session_id)
        assert any("CAYU_LOCAL_EXECUTION_NODE_ID" in str(event.payload) for event in events)
        await worker.close()

    asyncio.run(scenario())


def test_a_binding_used_without_an_application_claims_nothing(tmp_path):
    for name in ("source", "target"):
        (tmp_path / name).mkdir()

    async def scenario():
        source = LocalWorkspace(tmp_path / "source", workspace_id="source")
        binding = SyncBinding(
            target_workspace=LocalWorkspace(tmp_path / "target", workspace_id="target")
        )
        bound = await binding.bind(source, None, session_id="one")
        with pytest.raises(WorkspaceInUse, match=REFUSED) as refused:
            await binding.bind(source, None, session_id="two")
        assert refused.value.holder_session_id is None
        await binding.finalize(bound, outcome="completed")

    asyncio.run(scenario())


@pytest.mark.parametrize("uses_it", [True, False])
def test_a_deferred_sandbox_is_claimed_for_its_session_when_a_tool_needs_it(tmp_path, uses_it):
    source, target = tmp_path / "source", tmp_path / "target"
    for folder in (source, target):
        folder.mkdir()
    (source / "input.txt").write_text("hello")

    async def scenario():
        store, claims = InMemorySessionStore(), []
        take = store._take_workspace_claim

        async def noted(claim, **options):
            claims.append(claim)
            return await take(claim, **options)

        store._take_workspace_claim = noted
        turns = deferred._turns("write") if uses_it else deferred._turns()
        app = deferred._app(deferred.DeferredLocalFactory(source, target), store, turns)
        request = RunRequest(agent_name="agent", messages=[Message.text("user", "go")])
        outcome = await run_to_completion(app, request)
        assert outcome.ok, outcome.error
        assert {claim.session_id for claim in claims} == (
            {outcome.session_id} if uses_it else set()
        )
        assert await store._load_workspace_claims(outcome.session_id) == ()

    asyncio.run(scenario())


@pytest.mark.parametrize("then", ["copy_back", "discard", "require_revision"])
def test_a_crashed_workflow_run_leaves_its_source_to_the_next_run(tmp_path, monkeypatch, then):
    """Its sandbox keeps its work, and that doesn't get over newer files unasked."""

    policy = "require_revision" if then == "require_revision" else "overwrite"
    initialize = SyncBinding.__init__

    def with_policy(self, *args, **options):
        initialize(self, *args, **{**options, "source_conflict_policy": policy})

    monkeypatch.setattr(SyncBinding, "__init__", with_policy)
    world = shared._World(tmp_path)

    async def run(app, session_id):
        return [event async for event in shared._PlanThenSolve(app).run(session_id)]

    async def scenario():
        first = await shared._crash_after_plan(world, "old")
        load = first.session_store._load_workspace_claims
        (claim,) = await load("old")
        next_run = world.app(
            shared._call("write_plan"), shared._done(), shared._call("solve"), shared._done()
        )
        assert (await run(next_run, "next"))[-1].type is EventType.WORKFLOW_COMPLETED
        newer = {path.name: path.read_bytes() for path in world.source.iterdir()}
        assert "solution.py" in newer
        # Its target is still its own.
        (left,) = await load("old")
        assert left == claim.pass_source_on() and left.places

        def turns():
            return shared._call("solve"), shared._done()

        if then != "require_revision":
            with pytest.raises(Exception, match="release_shared_allocation") as refused:
                await run(world.app(*turns()), "old")
            assert "another session has used its source" in str(refused.value)
            now = {path.name: path.read_bytes() for path in world.source.iterdir()}
            assert now == newer
            assert await load("old") == (left,)
            operator = world.app()
            (kept,) = (await operator.list_shared_allocations()).allocations
            await operator.release_shared_allocation(
                kept.allocation_id, mode=then, inactive_for_seconds=0
            )
            assert await load("old") == ()
            # The step's tool only creates its file, and the next run left one.
            (world.source / "solution.py").unlink()
        assert (await run(world.app(*turns()), "old"))[-1].type is EventType.WORKFLOW_COMPLETED
        assert await load("old") == ()
        await world.close()

    asyncio.run(scenario())


class _TwoSandboxes(WorkflowBase):
    """A run that shares a sandbox of each environment, and lost its worker with both."""

    spec = WorkflowSpec(name="two-sandboxes")

    def __init__(self, app, environments, *, solves=True):
        super().__init__(app)
        self.environments, self.solves = environments, solves

    async def run(self, session_id):
        ctx = self.context(session_id)
        yield await ctx.start()
        for name in self.environments:
            await self._step(ctx, "planner", f"plan-{name}", name)
        if not self.solves:
            raise shared._Crash()
        await self._step(ctx, "solver", "solve", self.environments[0])
        yield await ctx.completed()

    @staticmethod
    async def _step(ctx, agent, step_id, environment_name):
        options = shared._SHARED.model_copy(update={"environment_name": environment_name})
        await step(ctx, agent=agent, step_id=step_id, prompt=step_id, run_options=options)


class _SuspendingBinding(shared._SandboxBinding):
    """An interrupted run finds its sandbox again, as one that its provider suspends."""

    kept = None

    async def finalize(self, bound, *, outcome=None, metadata=None):
        if outcome != "interrupted":
            return await super().finalize(bound, outcome=outcome, metadata=metadata)
        self.kept = self._completion_finalization_recovery_state(bound)
        return await SyncBinding.finalize(self, bound, outcome=outcome, metadata=metadata)

    def _completion_finalization_recovery_state(self, bound):
        return self.kept or super()._completion_finalization_recovery_state(bound)


class _SuspendingFactory(shared._ReconnectingFactory):
    async def create(self, request):
        result = await super().create(request)
        result.environment.binding.__class__ = _SuspendingBinding
        return result


class _TwoSources:
    """The environments ``sandbox`` and ``beside``, each with a source of its own."""

    plan = shared._call("write_plan"), shared._done()
    solve = shared._call("solve"), shared._done()

    def __init__(self, tmp_path, monkeypatch, factory_type=shared._ReconnectingFactory):
        initialize = SyncBinding.__init__

        def with_policy(binding, *args, **options):
            initialize(binding, *args, **{**options, "source_conflict_policy": "overwrite"})

        monkeypatch.setattr(SyncBinding, "__init__", with_policy)
        self.world = shared._World(tmp_path, factory_type=factory_type)
        self.sources = {"sandbox": self.world.source, "beside": tmp_path / "beside"}
        self.sources["beside"].mkdir()
        (self.sources["beside"] / "calc.py").write_bytes(
            (self.world.source / "calc.py").read_bytes()
        )

    def app(self, *turns):
        app = self.world.app(*turns)
        app.register_environment_factory(
            EnvironmentSpec(name="beside", execution_profile_identity=shared.identity("beside")),
            shared._ReconnectingFactory(self.sources["beside"], self.world.sandboxes),
        )
        return app

    async def run(self, app, session_id, *environments, **options):
        workflow = _TwoSandboxes(app, environments, **options)
        return [event async for event in workflow.run(session_id)]

    async def run_next(self, lost):
        done = await self.run(self.app(*self.plan, *self.solve), "next", lost)
        assert done[-1].type is EventType.WORKFLOW_COMPLETED
        return self.files(lost)

    async def is_refused(self, app, lost, kept):
        with pytest.raises(StepError, match="release_shared_allocation"):
            await self.run(app, "old", lost, kept)

    async def claims(self, app):
        found = await app.session_store._load_workspace_claims("old")
        return {claim.environment_name: claim for claim in found}

    def files(self, name):
        return {path.name: path.read_bytes() for path in self.sources[name].iterdir()}


@pytest.mark.parametrize(
    ("finish", "order", "lost"),
    [
        *(("end", order, lost) for order in ("refused", "crash") for lost in ("sandbox", "beside")),
        *(
            (mode, order, "sandbox")
            for mode in ("copy_back", "discard")
            # A run that still goes on here releases its own; nobody does it by hand.
            for order in ("crash", "finished")
        ),
    ],
)
def test_finishing_one_shared_sandbox_leaves_what_is_known_of_another(
    tmp_path, monkeypatch, finish, order, lost
):
    """Another run had the source of ``lost``. The run's other sandbox ends well."""

    two = _TwoSources(tmp_path, monkeypatch)
    kept = "beside" if lost == "sandbox" else "sandbox"

    async def refused(app):
        await two.is_refused(app, lost, kept)

    async def finished(app):
        if finish == "end":
            context = _TwoSandboxes(app, ()).context("old")
            await context.start()
            with pytest.raises(WorkspaceChangedSinceLoss):
                await context.release_environments()
            return
        (other,) = (
            allocation
            for allocation in (await app.list_shared_allocations()).allocations
            if allocation.environment_name == kept
        )
        await app.release_shared_allocation(
            other.allocation_id, mode=finish, inactive_for_seconds=0
        )

    async def scenario():
        first = two.app(*two.plan, *two.plan)
        with pytest.raises(shared._Crash):
            await two.run(first, "old", "sandbox", "beside", solves=False)
        shared._crash(first)
        assert set(await two.claims(first)) == {"sandbox", "beside"}
        newer = await two.run_next(lost)
        left = (await two.claims(first))[lost]
        assert left.source_passed_on

        app = two.app(*two.solve)
        steps = [finished, refused] if order == "finished" else [refused, finished]
        await steps[0](app)
        if order == "crash":
            shared._crash(app)
            app = two.app()
        await steps[1](app)

        assert await two.claims(app) == {lost: left}
        assert ("plan.md" in two.files(kept)) is (finish != "discard")
        await refused(two.app(*two.solve))
        assert await two.claims(app) == {lost: left}
        assert two.files(lost) == newer
        await two.world.close()

    asyncio.run(scenario())


def test_a_sandbox_kept_for_a_resume_stays_claimed_when_another_is_disposed(tmp_path, monkeypatch):
    two = _TwoSources(tmp_path, monkeypatch, _SuspendingFactory)

    async def scenario():
        app = two.app(*two.plan, *two.plan)
        with pytest.raises(shared._Crash):
            await two.run(app, "old", "sandbox", "beside", solves=False)
        context = _TwoSandboxes(app, ()).context("old")
        await context.start()
        await context.release_environments(outcome="interrupted")
        (record,) = (await shared._records(app, "old"))["records"].values()
        assert record["environment_name"] == "sandbox" and record["kept_for_resume"]
        (claim,) = (await two.claims(app)).values()
        assert claim.environment_name == "sandbox"

        # The step's tool only creates its file, and the interrupted run left one.
        (two.sources["sandbox"] / "plan.md").unlink()
        newer = await two.run_next("sandbox")
        left = claim.pass_source_on()
        assert await two.claims(app) == {"sandbox": left}
        other = claim.model_copy(update={"claim_id": "other", "session_id": "next"})
        assert left in await app.session_store._take_workspace_claim(other)
        await two.is_refused(two.app(*two.solve), "sandbox", "beside")
        assert two.files("sandbox") == newer
        # The kept sandbox isn't replaced by a new one, which the refusal would have looked like.
        (still,) = (await shared._records(app, "old"))["records"].values()
        assert still["kept_for_resume"]
        assert still["allocation_session_id"] == record["allocation_session_id"]
        await two.world.close()

    asyncio.run(scenario())


async def _release_slowly(root):
    """Copy the lost run's sandbox back by hand, and stop when only the writing is left."""

    retain = SyncBinding._retain_replaced_directories

    def wait_before_the_first_write(self, *args):
        _say("ready")
        sys.stdin.readline()
        return retain(self, *args)

    SyncBinding._retain_replaced_directories = wait_before_the_first_write
    world = shared._World.reopen(Path(root))
    app = world.app()
    allocations = (await app.list_shared_allocations()).allocations
    (kept,) = (each for each in allocations if each.workflow_run_id == "old")
    await app.release_shared_allocation(
        kept.allocation_id, mode="copy_back", inactive_for_seconds=0
    )
    _say("ended")
    await world.close()


@pytest.mark.parametrize("releaser", ["finishes", "is killed"])
def test_a_replaced_sandbox_keeps_its_source_while_a_release_copies_it_back(tmp_path, releaser):
    """A resume replaces what a release disposes of, and doesn't stop a copy-back that began."""

    world = shared._World(tmp_path)

    async def run(session_id, *turns):
        workflow = shared._PlanThenSolve(world.app(*turns))
        return [event async for event in workflow.run(session_id)][-1].type

    plan = shared._call("write_plan"), shared._done()
    solve = shared._call("solve"), shared._done()

    async def scenario():
        first = await shared._crash_after_plan(world, "old")
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "tests.core.test_workspace_claims",
            str(tmp_path),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        other = Other(process, "old")
        try:
            assert await other.says() == "ready"
            before = {path.name: path.read_bytes() for path in world.source.iterdir()}
            # The first resume replaces the sandbox. The release holds its lease on the old one.
            for session_id, turns in (("old", solve), ("next", plan + solve), ("old", solve)):
                with pytest.raises(StepError, match=REFUSED):
                    await run(session_id, *turns)
                assert any(
                    record["state"] == "reaping"
                    for record in (await shared._records(first, "old"))["orphans"].values()
                )
            assert before == {path.name: path.read_bytes() for path in world.source.iterdir()}
            if releaser == "finishes":
                await other.finish()
                assert (world.source / "plan.md").exists()
                assert await first.session_store._load_workspace_claims("old") == ()
                assert await run("old", *solve) is EventType.WORKFLOW_COMPLETED
            else:
                await other.kill()
                # Its lease has minutes left, but a dead process writes nothing.
                assert await run("third", *plan, *solve) is EventType.WORKFLOW_COMPLETED
                assert await first.session_store._load_workspace_claims("old") == ()
        finally:
            if process.returncode is None:
                await other.kill()
        await world.close()

    asyncio.run(scenario())


def test_a_claim_that_was_taken_again_is_not_ended_by_what_was_known_before(tmp_path, monkeypatch):
    """Another run read the lost worker's claim just before a release took it again."""

    world = shared._World(tmp_path)
    reads, goes_on = asyncio.Event(), asyncio.Event()
    is_over = workspace_claims.WorkspaceClaims._is_over
    judged = []

    async def judge_late(self, claim):
        first = not judged
        judged.append(claim)
        if first:
            reads.set()
            await goes_on.wait()
        return await is_over(self, claim)

    async def run(session_id, *turns):
        workflow = shared._PlanThenSolve(world.app(*turns))
        return [event async for event in workflow.run(session_id)][-1].type

    plan = shared._call("write_plan"), shared._done()
    solve = shared._call("solve"), shared._done()

    async def scenario():
        first = await shared._crash_after_plan(world, "old")
        monkeypatch.setattr(workspace_claims.WorkspaceClaims, "_is_over", judge_late)
        late = asyncio.create_task(run("next", *plan, *solve))
        await reads.wait()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "tests.core.test_workspace_claims",
            str(tmp_path),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        other = Other(process, "old")
        try:
            assert await other.says() == "ready"
            (taken,) = await first.session_store._load_workspace_claims("old")
            assert taken.claim_id == judged[0].claim_id and taken.process != judged[0].process
            with pytest.raises(StepError, match=REFUSED):
                await run("old", *solve)
            goes_on.set()
            with pytest.raises(StepError, match=REFUSED):
                await late
            assert await first.session_store._load_workspace_claims("old") == (taken,)
            await other.finish()
        finally:
            goes_on.set()
            late.cancel()
            if process.returncode is None:
                await other.kill()

    asyncio.run(scenario())


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "memory":
        return InMemorySessionStore()
    if request.param == "sqlite":
        return SQLiteSessionStore(tmp_path / "sessions.sqlite")
    return open_store(request.getfixturevalue("postgres_dsn"))


def test_a_store_ends_only_the_taking_that_was_judged(store):
    async def scenario():
        session = await store.create(
            RunRequest(
                agent_name="agent",
                session_id=f"run-{uuid.uuid4().hex}",
                messages=[Message.text("user", "go")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake"),
        )

        def taking():
            return WorkspaceClaim(
                claim_id=f"generation-{session.id}",
                session_id=session.id,
                session_instance_id=session.instance_id,
                run_epoch=session.run_epoch,
                places=(("source", session.id),),
            )

        judged, again = taking(), taking()
        assert await store._take_workspace_claim(judged) == ()
        assert await store._take_workspace_claim(again) == ()
        for unless_files_are_owed in (True, False):
            await store._release_workspace_claims(
                [judged], unless_files_are_owed=unless_files_are_owed
            )
            assert await store._load_workspace_claims(session.id) == (again,)
        # Its source passed on, it is still the same taking.
        assert await store._release_workspace_claims(
            [again.pass_source_on()], unless_files_are_owed=True
        ) == {again.claim_id}
        assert await store._load_workspace_claims(session.id) == ()

    asyncio.run(scenario())


@pytest.mark.parametrize("lease", ["held", "lapsed"])
def test_a_run_is_not_deleted_while_its_sandbox_is_released(store, lease):
    run_id = f"run-{uuid.uuid4().hex}"

    async def scenario():
        await create_retention_session(RetentionHarness(store), run_id)
        ends = datetime.now(UTC) + timedelta(minutes=5 if lease == "held" else -5)
        record = SharedAllocationRecord(
            allocation_session_id="a",
            scope="parent",
            scope_id=run_id,
            owner_session_id=run_id,
            attempt_id="attempt",
            claim_generation=1,
            environment_name="sandbox",
            agent_name="agent",
            state="reaping",
            release_lease={"token": "t", "expires_at": ends.isoformat()},
        )
        await store.transform_checkpoint(
            run_id,
            lambda _session, checkpoint: {
                **(checkpoint or {}),
                "shared_environment_allocations": {
                    "records": {},
                    "orphans": {"a": record.payload()},
                },
            },
        )
        app = CayuApp(session_store=store)
        if lease == "held":
            again = "Delete it again when that is done.*at most 5 minutes from now"
            with pytest.raises(ValueError, match=again):
                await store.delete_session(run_id)
            with pytest.raises(ValueError, match=again):
                await app.delete_session(run_id)
            result = await delete_sessions(app, SessionQuery(root_session_id=run_id))
            assert result.deleted == ()
            assert [refusal.session_id for refusal in result.refused] == [run_id]
            assert "Delete it again" in result.refused[0].reason
        else:
            await app.delete_session(run_id)
        assert (await store.load(run_id) is None) == (lease == "lapsed")

    asyncio.run(scenario())


def test_a_session_that_may_still_write_is_not_deleted(store, tmp_path, monkeypatch):
    session_id = f"writes-{uuid.uuid4().hex}"
    notes = tmp_path / "notes"
    notes.write_bytes(b"+1\n")
    monkeypatch.setattr(native, "process_liveness", lambda _process: "dead")

    async def scenario():
        await create_retention_session(RetentionHarness(store), session_id)
        session = await store.load(session_id)
        claim = WorkspaceClaim(
            claim_id=f"native-{session_id}",
            session_id=session_id,
            session_instance_id=session.instance_id,
            run_epoch=session.run_epoch,
            places=(("source", session_id),),
            group=session_id,
            notes=CommandNotesFile(path=str(notes), inode=str(notes.stat().st_ino)),
        )
        assert await store._take_workspace_claim(claim) == ()
        app = CayuApp(session_store=store)
        with pytest.raises(ValueError, match="free the workspace first"):
            await store.delete_session(session_id)
        with pytest.raises(ValueError, match="free the workspace first"):
            await app.delete_session(session_id)
        result = await delete_sessions(app, SessionQuery(root_session_id=session_id))
        assert result.deleted == ()
        assert "free the workspace first" in result.refused[0].reason
        assert await store._load_workspace_claims(session_id) == (claim,)

        # Its last command has stopped, so nobody has to free it.
        notes.write_bytes(b"+1\n-1\n")
        await app.delete_session(session_id)
        assert await store.load(session_id) is None

    asyncio.run(scenario())


_NOW = datetime(2030, 1, 1, tzinfo=UTC)
_LEASED = {"token": "t", "expires_at": (_NOW + timedelta(minutes=1)).isoformat()}
_LAPSED = {"token": "t", "expires_at": (_NOW - timedelta(minutes=1)).isoformat()}


@pytest.mark.parametrize(
    ("table", "state", "lease", "over_for"),
    [
        # Current: its work is still to be copied back, whoever died.
        ("records", "live", None, ()),
        ("records", "reaping", _LEASED, ()),
        ("records", "reaping", None, ()),
        # Replaced, while its run may be writing.
        ("orphans", "live", None, ("dead", "unknown")),
        # Replaced, while it is released: running, given up, and lost with its host.
        ("orphans", "reaping", _LEASED, ("dead",)),
        ("orphans", "reaping", None, ("dead", "unknown", "alive")),
        ("orphans", "reaping", _LAPSED, ("dead", "unknown", "alive")),
        # Gone.
        (None, "live", None, ("dead", "unknown", "alive")),
    ],
)
def test_when_the_claim_of_a_shared_sandbox_is_over(table, state, lease, over_for):
    record = SharedAllocationRecord(
        allocation_session_id="a",
        scope="parent",
        scope_id="s",
        owner_session_id="s",
        environment_name="sandbox",
        agent_name="agent",
        attempt_id="one",
        claim_generation=1,
        state=state,
        release_lease=lease,
    )
    snapshot = SharedAllocationSnapshot({}, {})
    if table is not None:
        getattr(snapshot, table)["a"] = record
    assert over_for == tuple(
        writer
        for writer in ("dead", "unknown", "alive")
        if allocation_is_over(snapshot, "a", writer=writer, now=_NOW)
    )
    assert allocation_is_over(None, "a", writer="alive", now=_NOW)


@pytest.mark.parametrize("reachable", [True, False])
def test_a_kept_sandbox_that_a_resume_replaces_lets_go_of_its_source(
    tmp_path, monkeypatch, reachable
):
    """The process that kept it may live on, and has written its last."""

    two = _TwoSources(tmp_path, monkeypatch, _SuspendingFactory)

    async def scenario():
        app = two.app(*two.plan)
        with pytest.raises(shared._Crash):
            await two.run(app, "old", "sandbox", solves=False)
        context = _TwoSandboxes(app, ()).context("old")
        await context.start()
        await context.release_environments(outcome="interrupted")
        (kept,) = (await two.claims(app)).values()

        # From here on this is another process, and the one before is alive.
        elsewhere = kept.process.model_copy(update={"pid": kept.process.pid + 1})
        monkeypatch.setattr(workspace_claims, "current_process_identity", lambda: elsewhere)
        monkeypatch.setattr(workspace_claims, "process_liveness", lambda _process: "alive")
        create = _SuspendingFactory.create

        async def fail_to_reconnect(self, request):
            if request.operation is EnvironmentFactoryOperation.RECONNECT and not reachable:
                raise RuntimeError("Can't be reached.")
            return await create(self, request)

        monkeypatch.setattr(_SuspendingFactory, "create", fail_to_reconnect)
        assert (await two.run(two.app(*two.solve), "old", "sandbox"))[
            -1
        ].type is EventType.WORKFLOW_COMPLETED
        assert await two.claims(app) == {}
        orphans = (await shared._records(app, "old")).get("orphans", {})
        assert bool(orphans) is not reachable
        await two.world.close()

    asyncio.run(scenario())


def test_a_kept_sandbox_survives_a_source_that_is_busy_in_this_process(tmp_path, monkeypatch):
    two = _TwoSources(tmp_path, monkeypatch, _SuspendingFactory)

    async def scenario():
        app = two.app(*two.plan)
        with pytest.raises(shared._Crash):
            await two.run(app, "old", "sandbox", solves=False)
        context = _TwoSandboxes(app, ()).context("old")
        await context.start()
        await context.release_environments(outcome="interrupted")
        (kept,) = (await shared._records(app, "old"))["records"].values()
        claims = await two.claims(app)

        # The application binds the folder by itself, so no store knows of it.
        source = LocalWorkspace(two.sources["sandbox"])
        (tmp_path / "other").mkdir()
        other = SyncBinding(target_workspace=LocalWorkspace(tmp_path / "other"))
        busy = await other.bind(source, None, session_id="other")
        with pytest.raises(StepError, match="already bound by an active session"):
            await two.run(two.app(*two.solve), "old", "sandbox")
        found = await shared._records(app, "old")
        (still,) = found["records"].values()
        assert still["allocation_session_id"] == kept["allocation_session_id"]
        assert still["kept_for_resume"] and not found.get("orphans")
        assert await two.claims(app) == claims

        other.abandon(busy)
        # Only the kept sandbox still has what the first step wrote.
        (two.sources["sandbox"] / "plan.md").unlink(missing_ok=True)
        done = await two.run(two.app(*two.solve), "old", "sandbox")
        assert done[-1].type is EventType.WORKFLOW_COMPLETED
        assert "plan.md" in two.files("sandbox")
        assert not (await shared._records(app, "old")).get("orphans")
        await two.world.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("role", ["source", "target"])
def test_a_recovery_says_which_workspace_is_busy(tmp_path, role):
    async def scenario():
        for name in ("source", "target", "elsewhere"):
            (tmp_path / name).mkdir()
        source, target, elsewhere = (
            LocalWorkspace(tmp_path / name) for name in ("source", "target", "elsewhere")
        )
        lost = SyncBinding(target_workspace=target)
        bound = await lost.bind(source, None, session_id="lost")
        state = lost._completion_finalization_recovery_state(bound)
        assert lost.abandon(bound)
        pair = (source, elsewhere) if role == "source" else (elsewhere, target)
        other = SyncBinding(target_workspace=pair[1])
        busy = await other.bind(pair[0], None, session_id="other")

        async def recover():
            return await SyncBinding(target_workspace=target)._recover_completion_finalization(
                source,
                None,
                session_id="lost",
                agent_name=None,
                environment_name=None,
                recovery_state=state,
            )

        with pytest.raises(WorkspaceInUse) as refused:
            await recover()
        assert refused.value.role == role
        other.abandon(busy)
        assert (await recover()).workspace is target

    asyncio.run(scenario())


def test_one_folder_under_two_paths_is_one_place(tmp_path):
    folder = tmp_path / "folder"
    (folder / "inner").mkdir(parents=True)
    (tmp_path / "link").symlink_to(folder)
    here = workspace_place(LocalWorkspace(folder))
    assert here.at and here.at == workspace_place(LocalWorkspace(tmp_path / "link")).at
    inner = workspace_place(LocalWorkspace(folder / "inner"))
    assert here.at <= inner.inside and not here.at & inner.at


def test_a_folder_with_a_high_file_number_has_a_place(tmp_path, monkeypatch):
    """Some file systems use all 64 bits."""

    real = Path.stat

    def stat(self, **options):
        found = list(real(self, **options))
        found[1] = 2**63 + 5
        return os.stat_result(found)

    monkeypatch.setattr(workspace_claims.Path, "stat", stat)
    assert workspace_place(LocalWorkspace(tmp_path)).at


def test_a_target_that_is_made_later_already_has_its_place(tmp_path):
    planned = RunnerWorkspace(LocalRunner(tmp_path), cwd="planned")
    before = workspace_place(planned)
    (tmp_path / "planned").mkdir()
    assert before.at and before.at <= workspace_place(LocalWorkspace(tmp_path / "planned")).at


def test_the_refusal_names_the_workspace_that_is_taken(tmp_path):
    for name in ("one", "two", "target/inner"):
        (tmp_path / name).mkdir(parents=True)

    async def claim(claims, session_id, source, target):
        session = SimpleNamespace(id=session_id, instance_id=session_id, run_epoch=1)
        claims._store._sessions[session_id] = session
        claimer = workspace_claims._Claimer(claims, session, "sync")
        places = {"source": source, "target": target}
        await claimer.claim(
            session_id,
            [(role, LocalWorkspace(tmp_path / p, workspace_id=p)) for role, p in places.items()],
        )

    async def scenario():
        claims = workspace_claims.WorkspaceClaims(InMemorySessionStore())
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(workspace_claims, "sync_generation_is_held", lambda _claim_id: True)
            await claim(claims, "first", "one", "target")
            with pytest.raises(WorkspaceInUse) as refused:
                await claim(claims, "second", "two", "target/inner")
        assert (refused.value.role, refused.value.workspace_id) == ("target", "target/inner")

    asyncio.run(scenario())


def test_a_lost_shared_sandbox_leaves_its_source_and_keeps_its_target():
    def claim(session_id, source, target, **options):
        return WorkspaceClaim(
            claim_id=session_id,
            session_id=session_id,
            session_instance_id="i",
            run_epoch=1,
            places=(("source", source), ("target", target)),
            inside=(("source", "around-" + source), ("target", "around-" + target)),
            **options,
        )

    lost = claim("lost", "s", "t", allocation_session_id="a", allocation_recorded=True)
    left = lost.pass_source_on()
    assert claim("next", "s", "u").overlaps(lost) and not claim("next", "s", "u").overlaps(left)
    assert not claim("next", "around-s", "u").overlaps(left)
    assert claim("next", "x", "t").overlaps(left)
    assert claim("next", "x", "around-t").overlaps(left)
    resumed = {"allocation_session_id": "a", "allocation_recorded": True}
    careless = claim("lost", "s", "t", **resumed, overwrites_source=True)
    assert careless.would_overwrite(left) and not careless.replaces(left)
    assert claim("lost", "s", "t", **resumed).replaces(left)
    assert careless.replaces(lost)


def test_a_copy_back_by_hand_that_failed_does_not_let_a_resume_overwrite():
    async def scenario():
        store = InMemorySessionStore()
        store._sessions["owner"] = object()

        def claim(claim_id, **options):
            return WorkspaceClaim(
                claim_id=claim_id,
                session_id="owner",
                session_instance_id="i",
                run_epoch=1,
                allocation_session_id="a",
                allocation_recorded=True,
                places=(("source", "s"), ("target", "t")),
                **options,
            )

        await store._take_workspace_claim(claim("lost", source_passed_on=True))
        assert not await store._take_workspace_claim(claim("lost"))
        resumed = claim("lost", overwrites_source=True)
        assert [c.claim_id for c in await store._take_workspace_claim(resumed)] == ["lost"]

    asyncio.run(scenario())


def test_a_later_bind_of_a_session_replaces_its_claim_and_an_older_one_does_not():
    def claim(claim_id, run_epoch, instance="i"):
        return WorkspaceClaim(
            claim_id=claim_id,
            session_id="s",
            session_instance_id=instance,
            run_epoch=run_epoch,
            places=(("source", "a"),),
        )

    old, new = claim("one", 1), claim("two", 2)
    assert new.replaces(old) and not old.replaces(new)
    assert old.replaces(claim("three", 9, instance="earlier"))


if __name__ == "__main__":
    started_as = _release_slowly if len(sys.argv) == 2 else _held
    asyncio.run(started_as(*sys.argv[1:]))
