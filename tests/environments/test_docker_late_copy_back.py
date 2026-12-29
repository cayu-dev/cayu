"""A Docker coding session whose copy-back arrives late, or only in the session's next turn.

Each scenario runs with local directories in place of the containers, and against real
containers when ``CAYU_DOCKER_CODING_IMAGE`` names an image with Python and Git.
"""

import asyncio
import contextlib
import shutil
import subprocess
from datetime import timedelta

import pytest
from tests.core.late_copy_back_support import MARKER, Gate, ScriptedModelProvider, Worker
from tests.core.test_late_copy_back import SAVED, _edit, _files, _recover
from tests.docker_toolchain import docker_toolchain_profile
from tests.environments.test_docker_coding_live import _configuration_or_skip
from tests.environments.test_docker_lost_model_call_recovery import _PROFILE, _LocalContainer

import cayu.environments.bindings as bindings
import cayu.environments.docker_coding as docker_coding
from cayu import EventType, SessionStatus
from cayu.environments import DockerCodingEnvironmentFactory, EnvironmentSpec
from cayu.providers import ModelStreamEvent
from cayu.runners import DockerImageIdentity
from cayu.runners.docker import DockerRunner
from cayu.runtime import (
    _environment_lifecycle,
    _recovery_ownership,
    _sandbox_discard,
    _session_outcome_publication,
)
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
from cayu.sessions.records import SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionsRecoveryRequest,
    SessionOwesFiles,
)
from cayu.sessions.requests import InterruptSessionRequest
from cayu.workspaces import LocalWorkspace

EDITED = {**SAVED, "answer.txt": "edited since", "later.txt": "later"}
NEXT = {**SAVED, "next.txt": "next turn"}

FIRST = asyncio.FIRST_COMPLETED


class _SharedContainer(_LocalContainer):
    """A container that several workers reach, and that is gone for all once one removes it."""

    close = DockerRunner.close

    def resolve_cwd(self, cwd: str | None = None) -> str:
        del cwd
        return "/workspace"


class _Fake:
    def __init__(self, root, monkeypatch):
        self.root = root

        async def admitted(*_args, **_kwargs):
            return None

        monkeypatch.setattr(docker_coding, "_run_toolchain_admission_probes", admitted)

        async def remove(runner):
            # A test can move ``root`` on while a worker is still closing.
            path = getattr(runner, "opened_at", None) or self.path(runner.container_id)
            shutil.rmtree(path, ignore_errors=True)
            runner._container_removed = True

        monkeypatch.setattr(DockerRunner, "container_exists", self._exists)
        monkeypatch.setattr(DockerRunner, "_remove_container", remove)

    async def _exists(self, container_id, **_kwargs):
        return self.path(container_id).exists()

    def path(self, container_id):
        return self.root / f"guest-{container_id[:12]}"

    @contextlib.contextmanager
    def unresponsive(self):
        [path] = self.root.glob("guest-*")
        path.rename(self.root / "paused")
        try:
            yield
        finally:
            (self.root / "paused").rename(path)

    def left(self):
        return [path.name for path in self.root.glob("guest-*")]

    def remove(self, container_id):
        shutil.rmtree(self.path(container_id))

    def factory(self, source, capacity):
        factory = DockerCodingEnvironmentFactory(
            source_workspace=source,
            toolchain_profile=_PROFILE,
            docker_path="/usr/bin/true",
            staging_capacity=capacity,
        )

        def open_container(container_id, requirements):
            container = _SharedContainer(self.path(container_id), container_id, requirements)
            container.close_action = "remove"
            container.opened_at = self.path(container_id)
            vars(container)["_cayu_execution_environment_authority"] = (
                factory.execution_environment_authority()
            )
            return container

        async def create(_name, *, requirements, **_kwargs):
            container_id = f"{len(self.created) + 1:012x}".ljust(64, "0")
            self.created.append(container_id)
            self.path(container_id).mkdir()
            return open_container(container_id, requirements)

        async def reconnect(container_id, *, requirements, **_kwargs):
            if not self.path(container_id).exists():
                raise RuntimeError("No such container")
            return open_container(container_id, requirements)

        factory._create_or_recover_runner = create
        factory._reconnect_runner = reconnect
        return factory


class _Real:
    @contextlib.contextmanager
    def unresponsive(self):
        [container_id] = self.left()
        self("pause", container_id)
        try:
            yield
        finally:
            self("unpause", container_id)

    def __init__(self):
        self.docker, image, content_digest = _configuration_or_skip()
        self.image = DockerImageIdentity(reference=image, content_digest=content_digest)
        self.architecture = self("image", "inspect", "--format", "{{.Architecture}}", image)

    def __call__(self, *arguments):
        return subprocess.run(
            [self.docker, *arguments], check=True, capture_output=True, text=True, timeout=60
        ).stdout.strip()

    def left(self):
        return [
            name for name in self.created if self("ps", "-aq", "--no-trunc", "-f", f"id={name}")
        ]

    def remove(self, container_id):
        self("rm", "-f", container_id)

    def factory(self, source, capacity):
        factory = DockerCodingEnvironmentFactory(
            source_workspace=source,
            toolchain_profile=docker_toolchain_profile(
                image_identity=self.image, platform_architecture=self.architecture
            ),
            docker_path=self.docker,
            staging_capacity=capacity,
        )
        create = factory._create_or_recover_runner

        async def note(*args, **kwargs):
            runner = await create(*args, **kwargs)
            self.created.append(runner.container_id)
            return runner

        factory._create_or_recover_runner = note
        return factory


class _DockerWorker(Worker):
    lifecycle_policy = None

    def __init__(self, containers, location, root, session_id):
        self.containers = containers
        super().__init__(location, root, session_id)

    def register_sandbox(self):
        source = LocalWorkspace(self.source, workspace_id="source")
        factory = self.containers.factory(source, self.capacity)
        self.app.register_environment_factory(
            EnvironmentSpec(
                name="coding",
                execution_profile_identity=self.identity,
                lifecycle_policy=self.lifecycle_policy,
            ),
            factory,
            default=True,
        )

    async def interrupt(self, *, while_model_runs=None):
        """Interrupt a turn whose cleanup may start at once."""

        ready = Gate()

        async def hold():
            if while_model_runs is not None:
                while_model_runs()
            await ready()

        turn = asyncio.create_task(self.run(while_model_runs=hold))
        await asyncio.wait({turn, asyncio.create_task(ready.reached.wait())}, return_when=FIRST)
        assert ready.reached.is_set(), turn
        request = InterruptSessionRequest(session_id=self.session_id, reason="stop")
        async for _ in self.app.interrupt_session(request):
            pass
        ready.opened.set()
        await asyncio.gather(turn, return_exceptions=True)

    @property
    def runner(self):
        owner = self.lifecycle._active_environment_setups[self.session_id]
        return owner.registered_environment.bound_workspace.runner

    async def write(self, name, text):
        owner = self.lifecycle._active_environment_setups[self.session_id]
        await owner.registered_environment.bound_workspace.workspace.write_bytes(
            name, text.encode()
        )


@pytest.fixture(params=["directories", pytest.param("docker", marks=pytest.mark.process)])
def containers(request, tmp_path, monkeypatch):
    made = _Real() if request.param == "docker" else _Fake(tmp_path, monkeypatch)
    made.created = []
    yield made
    for container_id in made.left() if request.param == "docker" else ():
        made.remove(container_id)


@pytest.fixture
def workers(tmp_path, monkeypatch, containers):
    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "kept.txt").write_text("kept")

    def open_worker():
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        return _DockerWorker(containers, str(tmp_path / "sessions.sqlite"), tmp_path, "late-docker")

    return open_worker


@contextlib.contextmanager
def _read_only(worker):
    worker.source.chmod(0o500)
    try:
        yield
    finally:
        worker.source.chmod(0o700)


def test_a_container_that_recovery_removed_is_let_go(workers, containers):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        result = await _recover(second)
        assert result.actions == (IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,)
        assert _files(second) == SAVED
        assert containers.left() == []
        _edit(second)
        first.let_copy_go()
        assert await first.app.drain_environment_cleanups(timeout_s=30)
        assert _files(second) == EDITED
        assert (await first.resume())[-1].type is EventType.SESSION_COMPLETED
        assert _files(second) == {**EDITED, "next.txt": "next turn"}
        assert containers.left() == []
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


def test_the_next_turn_saves_and_removes_what_a_failed_recovery_left(workers, containers):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        with _read_only(second):
            assert (await _recover(second)).actions == (IncompleteSessionRecoveryAction.FAILED,)
        assert _files(second) == {"kept.txt": "kept"}
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        assert _files(second) == NEXT
        assert containers.left() == []
        assert len(containers.created) == 2
        checkpoint = await second.store.load_checkpoint(second.session_id)
        assert MARKER not in checkpoint
        assert "environment_factory_pending_disposals" not in checkpoint
        assert (await first.close()).settled
        assert (await second.close()).settled
        assert _files(second) == NEXT

    asyncio.run(scenario())


async def _unavailable(*_args, **_kwargs):
    raise RuntimeError("unavailable")


@pytest.mark.parametrize("step", ["removal", "retirement"])
def test_the_same_worker_finishes_the_removal_that_its_recovery_began(workers, containers, step):
    async def scenario():
        first = workers()
        if step == "removal":
            await first.interrupt_with_copy_back_owed()
        else:
            # Of a turn that was cut short. The next turn retires what a completed one had.
            try:
                await first.interrupt(while_model_runs=lambda: first.source.chmod(0o500))
            finally:
                first.source.chmod(0o700)
        second = workers()
        with pytest.MonkeyPatch.context() as fault:
            if step == "removal":
                fault.setattr(DockerRunner, "_remove_container", _unavailable)
            else:
                fault.setattr(second.lifecycle, "_retire_disposed_allocation", _unavailable)
            assert (await _recover(second)).actions == (IncompleteSessionRecoveryAction.FAILED,)
        assert _files(second) == SAVED
        assert bool(containers.left()) is (step == "removal")
        assert second.lifecycle._active_environment_setups
        _edit(second)
        if step == "retirement":
            assert await _drain(second)
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        assert _files(second) == {**EDITED, "next.txt": "next turn"}
        assert containers.left() == []
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


@pytest.mark.parametrize("step", ["removal", "retirement"])
@pytest.mark.parametrize("then", ["a recovery", "a later turn elsewhere"])
def test_a_sandbox_that_was_not_removed_yet(workers, containers, step, then):
    """The files are saved, and the first worker still owes a step of removing its sandbox."""

    async def scenario():
        first = workers()

        fault = pytest.MonkeyPatch()
        if step == "retirement":
            fault.setattr(first.lifecycle, "_retire_disposed_allocation", _unavailable)
        await first.interrupt(
            while_model_runs=lambda: (
                step == "removal" and fault.setattr(first.runner, "_remove_container", _unavailable)
            )
        )
        assert _files(first) == SAVED
        assert first.lifecycle._active_environment_setups
        assert bool(containers.left()) is (step == "removal")
        second = workers()
        await _recover(second)
        assert containers.left() == []
        _edit(second)
        if then == "a later turn elsewhere":
            held = Gate()
            turn = asyncio.create_task(second.resume(while_model_runs=held))
            await asyncio.wait({turn, asyncio.create_task(held.reached.wait())}, return_when=FIRST)
            assert held.reached.is_set(), turn
            [used] = containers.left()
        fault.undo()
        assert await first.app.drain_environment_cleanups(timeout_s=30)
        assert not first.lifecycle._active_environment_setups
        if then == "a later turn elsewhere":
            assert containers.left() == [used]
            held.opened.set()
            assert (await turn)[-1].type is EventType.SESSION_COMPLETED
        assert containers.left() == []
        saved = EDITED if then == "a recovery" else {**EDITED, "next.txt": "next turn"}
        assert _files(second) == saved
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


async def _drain(worker):
    """Drain until it settles; an attempt that the ended turn began may fail first."""

    for _ in range(3):
        if await worker.app.drain_environment_cleanups(timeout_s=30):
            return True
    return False


def test_the_first_worker_saves_and_removes_after_a_failed_recovery(workers, containers):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        with _read_only(second):
            await _recover(second)
        first.let_copy_go()
        assert await _drain(first)
        assert _files(first) == SAVED
        assert containers.left() == []
        _edit(second)
        assert (await first.close()).settled
        assert (await second.close()).settled
        assert _files(second) == EDITED

    asyncio.run(scenario())


@pytest.mark.parametrize("obstacle", ["source", "container"])
def test_a_turn_that_can_not_save_the_earlier_files_leaves_them_owed(workers, containers, obstacle):
    """The next turn does not begin, and the same worker can still save them."""

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        with _read_only(second):
            await _recover(second)
            if obstacle == "source":
                with pytest.raises(SessionOwesFiles):
                    await second.resume()
        if obstacle == "container":
            with containers.unresponsive(), pytest.raises(SessionOwesFiles):
                await second.resume()
        assert _files(second) == {"kept.txt": "kept"}
        assert len(containers.created) == 1
        assert MARKER in await second.store.load_checkpoint(second.session_id)
        assert await _drain(second)
        assert _files(second) == SAVED
        assert containers.left() == []
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        assert _files(second) == NEXT
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


def test_a_removed_container_is_given_up_as_the_errors_say(workers, containers):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        [container] = containers.created
        containers.remove(container)
        second = workers()
        way_on = "discard_session_sandbox(session_id, reason=...)"

        # What Docker itself says depends on the step that misses the container.
        gone = "No such container|container_inspection_unavailable"
        with pytest.raises(Exception, match=gone) as failed:
            await _recover(second)
        assert any(way_on in note for note in failed.value.__notes__)
        page = await second.app.recover_incomplete_sessions(
            IncompleteSessionsRecoveryRequest(
                statuses={SessionStatus.INTERRUPTED}, inactive_for_seconds=0
            )
        )
        assert [way_on in result.message for result in page.results] == [True]
        with pytest.raises(SessionStatusConflict) as refused:
            await second.app.close_session(second.session_id, reason="the container is gone")
        assert way_on in str(refused.value)

        result = await second.app.discard_session_sandbox(
            second.session_id, reason="the container is gone"
        )
        assert result.actions[0] is IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
        assert "already gone" in result.message
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        assert _files(second) == {"kept.txt": "kept", "next.txt": "next turn"}
        assert containers.left() == []
        assert len(containers.created) == 2
        first.let_copy_go()
        assert await first.app.drain_environment_cleanups(timeout_s=30)
        assert _files(second) == {"kept.txt": "kept", "next.txt": "next turn"}
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


@pytest.mark.parametrize("answers", [True, False], ids=["removed", "unconfirmed"])
def test_a_container_that_is_still_there_is_discarded(workers, containers, monkeypatch, answers):
    """If Docker doesn't answer, the session goes on all the same and the container is named."""

    async def unreachable(*_args, **_kwargs):
        raise RuntimeError("Cannot connect to the Docker daemon")

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        [container] = containers.created
        await first.lose_lease()
        second = workers()
        with monkeypatch.context() as outage:
            if not answers:
                for asked in ("reap_allocation", "is_allocation_disposed"):
                    outage.setattr(DockerCodingEnvironmentFactory, asked, unreachable)
            while True:
                result = await second.app.discard_session_sandbox(
                    second.session_id, reason="nobody needs its files"
                )
                if IncompleteSessionRecoveryAction.DISCARDED_SANDBOX in result.actions:
                    break
                await asyncio.sleep(0.1)
        assert container[:12] in result.message
        if answers:
            assert "was removed" in result.message
            assert containers.left() == []
        else:
            assert "may still be running" in result.message
            assert "Cannot connect to the Docker daemon" in result.message
            assert len(containers.left()) == 1
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        assert len(containers.created) == 2
        assert _files(second) == {"kept.txt": "kept", "next.txt": "next turn"}
        first.let_copy_go()
        await first.close()
        await second.close()
        assert _files(second) == {"kept.txt": "kept", "next.txt": "next turn"}

    asyncio.run(scenario())


@contextlib.asynccontextmanager
async def _lost_after_its_failure(worker, *, wakes_up=False):
    """Fail a turn of ``worker``, which loses the session before it records what it owes.

    Yields what lets the worker go on and end. ``wakes_up`` lets it go on with its cleanup.
    """

    reached, opened = asyncio.Event(), asyncio.Event()
    go_on = EnvironmentLifecycle.checkpoint_completion_finalization

    async def fail(_self, _request):
        await worker.write("answer.txt", "saved answer")
        yield ModelStreamEvent.error("model service unavailable")

    async def not_stored(*_args, **_kwargs):
        return None

    async def lost(*args, **kwargs):
        reached.set()
        await opened.wait()
        if wakes_up:
            return await go_on(*args, **kwargs)
        raise RuntimeError("This worker is lost.")

    with pytest.MonkeyPatch.context() as fault:
        fault.setattr(ScriptedModelProvider, "stream", fail)
        fault.setattr(_session_outcome_publication, "failed_run_marker", not_stored)
        fault.setattr(EnvironmentLifecycle, "checkpoint_completion_finalization", lost)
        turn = asyncio.create_task(worker.run())
        waiting = asyncio.create_task(reached.wait())
        await asyncio.wait({turn, waiting}, return_when=FIRST)
        assert reached.is_set(), turn
        await worker.lose_lease()

    async def let_go_on():
        opened.set()
        await asyncio.gather(turn, return_exceptions=True)
        await worker.app.drain_environment_cleanups(timeout_s=20)

    try:
        yield let_go_on
    finally:
        await let_go_on()
        await worker.close()


async def _recover_after_the_lease(worker):
    while True:
        result = await _recover(worker)
        if IncompleteSessionRecoveryAction.SKIPPED_ACTIVE not in result.actions:
            return result
        await asyncio.sleep(0.1)


def _defer(containers):
    """Let each container start with its first use."""

    create = containers.factory

    def deferred(source, capacity):
        factory = create(source, capacity)
        factory.deferred = True
        return factory

    containers.factory = deferred


@pytest.mark.parametrize(
    ("containers", "deferred"),
    [
        ("directories", False),
        pytest.param("docker", False, marks=pytest.mark.process),
        pytest.param("docker", True, marks=pytest.mark.process),
    ],
    indirect=["containers"],
)
def test_a_failed_turn_of_a_lost_worker_is_saved(workers, containers, deferred):
    """The binding stored what it owes when it began, so nothing is left behind."""

    async def scenario():
        if deferred:
            _defer(containers)
        first = workers()
        async with _lost_after_its_failure(first):
            second = workers()
            result = await _recover_after_the_lease(second)
            assert result.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
            )
            assert "discard" not in result.message
            assert containers.left() == []
            _edit(second)
        assert _files(second) == EDITED
        await second.close()

    asyncio.run(scenario())


def test_files_that_cannot_be_saved_after_all_are_given_up(workers, containers):
    """The try to save them makes a marker of the same bind, not of a later one."""

    async def scenario():
        first = workers()
        async with _lost_after_its_failure(first):
            [name] = containers.created
            containers.remove(name)
            second = workers()
            while True:
                result = await second.app.discard_session_sandbox(
                    second.session_id, reason="its container is gone", recover_first=True
                )
                if IncompleteSessionRecoveryAction.SKIPPED_ACTIVE not in result.actions:
                    break
                await asyncio.sleep(0.1)
            assert result.actions[0] is IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
            assert name[:12] in result.message
        assert _files(second) == {"kept.txt": "kept"}
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        await second.close()

    asyncio.run(scenario())


@pytest.mark.process
@pytest.mark.parametrize("containers", ["docker"], indirect=True)
@pytest.mark.parametrize("wakes_up", [None, "during", "after"])
def test_a_deferred_container_of_a_lost_worker_is_reported_and_discarded(
    workers, containers, monkeypatch, wakes_up
):
    """A worker of an earlier version left no record of it. Only a person has it removed."""

    async def scenario():
        _defer(containers)

        async def record_nothing(*_args):
            return None

        monkeypatch.setattr(_environment_lifecycle, "record_bind", record_nothing)
        first = workers()
        async with _lost_after_its_failure(first, wakes_up=bool(wakes_up)) as let_go_on:
            second = workers()
            for _ in range(2):
                reported = await _recover_after_the_lease(second)
                assert reported.status is SessionStatus.FAILED
                assert "cayu session discard-sandbox" in reported.message
                assert len(containers.left()) == 1
            kept = await second.app.discard_session_sandbox(
                second.session_id, reason="nobody needs its files", recover_first=True
            )
            assert "Nothing was given up" in kept.message
            assert len(containers.left()) == 1
            remove = _sandbox_discard.remove_sandbox

            async def after_the_worker_woke_up(*args):
                # The decision is stored by now.
                await let_go_on()
                assert _files(second) == {"kept.txt": "kept"}
                return await remove(*args)

            if wakes_up == "during":
                monkeypatch.setattr(_sandbox_discard, "remove_sandbox", after_the_worker_woke_up)
            result = await second.app.discard_session_sandbox(
                second.session_id, reason="nobody needs its files"
            )
            assert result.actions[0] is IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
            assert "was removed" in result.message
            assert containers.left() == []
            if wakes_up == "after":
                await let_go_on()
        # The lost worker came back after that, wrote nothing and has nothing left to do.
        if wakes_up:
            assert first.app._environment_lifecycle._active_environment_setups == {}
        assert _files(second) == {"kept.txt": "kept"}
        assert "discard" not in (await _recover_after_the_lease(second)).message
        await second.close()

    asyncio.run(scenario())


async def _lost_while_it_ran(workers):
    """A worker writes a file and loses its session in the middle of the turn."""

    first, running = workers(), Gate()
    turn = asyncio.create_task(first.run(while_model_runs=running))
    await asyncio.wait({turn, asyncio.create_task(running.reached.wait())}, return_when=FIRST)
    assert running.reached.is_set(), turn
    await first.write("second.txt", "saved too")
    await first.lose_lease()

    async def end():
        running.opened.set()
        await asyncio.gather(turn, return_exceptions=True)
        await first.app.drain_environment_cleanups(timeout_s=20)
        await first.close()

    return workers(), end


@pytest.mark.parametrize("step", ["the copy fails", "part of the copy fails", "lost in the copy"])
def test_the_container_of_a_lost_run_stays_until_its_files_are_saved(workers, containers, step):
    async def scenario():
        second, end = await _lost_while_it_ran(workers)
        begun, never, lost = [], Gate(), None

        def stopping(method):
            original = getattr(LocalWorkspace, method)

            async def stops(workspace, path, *args, **kwargs):
                begun.append(path)
                if step != "part of the copy fails" or len(set(begun)) > 1:
                    if step == "lost in the copy":
                        await never()
                    raise OSError("disk full")
                return await original(workspace, path, *args, **kwargs)

            return stops

        with pytest.MonkeyPatch.context() as fault:
            for method in ("create_bytes", "create_bytes_with_git_mode"):
                fault.setattr(LocalWorkspace, method, stopping(method))
            if step == "lost in the copy":
                fault.setattr(
                    _recovery_ownership, "_INCOMPLETE_RECOVERY_CLAIM_LEASE", timedelta(seconds=20)
                )
                # A frozen process: it does nothing more, and its lease lapses.
                lost = asyncio.create_task(_recover(second, lease_lost=True))
                await asyncio.wait_for(never.reached.wait(), 60)
                await second.lose_lease()

                async def unreachable(*_args, **_kwargs):
                    raise RuntimeError("store unreachable")

                # Its heartbeat could still renew the claim, and for the normal lease by then.
                second.app._recovery_ownership.renew_claim = unreachable
            else:
                result = await _recover(second, lease_lost=True)
                assert IncompleteSessionRecoveryAction.FAILED in result.actions
        assert begun and len(containers.left()) == 1
        assert MARKER in await second.store.load_checkpoint(second.session_id)
        saved = {**SAVED, "second.txt": "saved too"}
        assert _files(second) != saved
        third = workers()
        async with asyncio.timeout(120):
            while True:
                result = await _recover(third, lease_lost=True)
                # The claim of the frozen recovery has to lapse as well.
                if IncompleteSessionRecoveryAction.SKIPPED_ACTIVE not in result.actions:
                    break
                await asyncio.sleep(0.2)
        assert _files(third) == saved
        assert containers.left() == []
        await end()
        if lost is not None:
            never.opened.set()
            await asyncio.gather(lost, return_exceptions=True)
        await second.close()
        assert _files(third) == saved
        await third.close()

    asyncio.run(scenario())


def test_a_lost_run_whose_container_is_gone_ends_and_says_so(workers, containers):
    async def scenario():
        second, end = await _lost_while_it_ran(workers)
        [name] = containers.created
        containers.remove(name)
        result = await _recover(second, lease_lost=True)
        assert result.status is SessionStatus.INTERRUPTED
        assert IncompleteSessionRecoveryAction.FAILED not in result.actions
        assert "is gone, and the files in it are lost" in result.message
        assert "discard_session_sandbox" in result.message
        with pytest.raises(SessionOwesFiles):
            await second.resume()
        await second.app.discard_session_sandbox(second.session_id, reason="It is gone.")
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        assert _files(second) == {"kept.txt": "kept", "next.txt": "next turn"}
        await end()
        await second.close()

    asyncio.run(scenario())
