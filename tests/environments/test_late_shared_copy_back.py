"""A run attempt that lost its shared allocation must not copy old files over newer ones."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace
from types import SimpleNamespace

import pytest
from tests.core.late_copy_back_support import Gate
from tests.environments import test_durable_shared_allocations as shared
from tests.environments.test_durable_shared_allocations import _Crash, _records, _World
from tests.environments.test_shared_allocation_step_copy_back import _Steps
from tests.sandbox_broker.test_brokered_shared_allocation import _call, _done

import cayu.environments.bindings as bindings
from cayu import AgentSpec
from cayu.environments import SharedAllocationReleaseRefused
from cayu.runtime import _shared_allocation_operations
from cayu.runtime._shared_allocation_records import SharedAllocationClaimLost
from cayu.tools.base import Tool, ToolResult, ToolSpec
from cayu.workflows import StepError

EDITED = {"calc.py": "edited later", "plan.md": "edited later"}
RUN = f"run-{uuid.uuid4().hex}"


@pytest.fixture
def world(request, tmp_path, monkeypatch, backend):
    """Two applications on one store, which each hold the sandbox under ``"overwrite"``."""

    if backend == "postgres":
        dsn = request.getfixturevalue("postgres_test_dsn")
        from cayu.storage import PostgresSessionStore
        from cayu.storage.migrations import SchemaMode

        def open_store(_path, **options):
            return PostgresSessionStore(dsn, schema_mode=SchemaMode.MIGRATE, **options)

        monkeypatch.setattr(shared, "SQLiteSessionStore", open_store)
    created = shared._SandboxBinding.__init__

    def overwriting(self, *args):
        created(self, *args)
        self.source_conflict_policy = "overwrite"

    monkeypatch.setattr(shared._SandboxBinding, "__init__", overwriting)
    created_world = _World(tmp_path)

    def open_process():
        # Another process has reservations of its own.
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})

    created_world.open_process = open_process
    return created_world


backends = pytest.mark.parametrize("backend", ["sqlite", "postgres"])
# The first check comes once staging admits the copy, the second when everything is staged.
checks = pytest.mark.parametrize("check", [1, 2], ids=["admitted", "staged"])


def _held_before(monkeypatch, check: int) -> Gate:
    """Hold the first copy-back right before its ``check``-th question, and no later one."""

    gate, ask, asked = Gate(), bindings.require_copy_back_owed, []

    async def held():
        asked.append(None)
        if len(asked) == check:
            await gate()
        await ask()

    monkeypatch.setattr(bindings, "require_copy_back_owed", held)
    return gate


def _steps_app(world):
    return world.app(_call("write_plan"), _done(), _call("solve"), _done())


async def _run(app, copy_back, *, agents=("planner", "solver"), **options):
    steps = _Steps(app, list(agents), copy_back=copy_back, **options)
    return [event async for event in steps.run(RUN)]


def _keep_state_once(binding) -> None:
    """A binding that keeps its lifecycle owner is finalized instead of abandoned."""

    abandon = binding.abandon

    def kept_once(_bound):
        binding.abandon = abandon
        return False

    binding.abandon = kept_once


async def _reached(gate, task):
    await asyncio.wait_for(gate.reached.wait(), 60)
    assert not task.done()


def _edit(world):
    for name, text in EDITED.items():
        (world.source / name).write_text(text)


def _files(world):
    return {path.name: path.read_text() for path in world.source.iterdir()}


@backends
@checks
@pytest.mark.parametrize("newer", ["between-steps", "finished"])
def test_a_steps_late_copy_back_leaves_newer_files(world, monkeypatch, check, newer):
    async def scenario():
        gate = _held_before(monkeypatch, check)
        late = asyncio.create_task(_run(_steps_app(world), "after_step"))
        await _reached(gate, late)
        second, between = _steps_app(world), Gate()
        if newer == "between-steps":
            registry = second._environment_lifecycle.shared_allocations
            copy_back = registry.copy_back_session

            async def pausing(*args, **kwargs):
                copied = await copy_back(*args, **kwargs)
                await between()
                return copied

            registry.copy_back_session = pausing
        run = asyncio.create_task(_run(second, "after_step"))
        await (_reached(between, run) if newer == "between-steps" else run)
        _edit(world)
        gate.opened.set()
        with pytest.raises(StepError) as failed:
            await late
        assert isinstance(failed.value.__cause__, SharedAllocationClaimLost)
        assert _files(world) == EDITED
        if newer == "between-steps":
            # The newer attempt still has the allocation and goes on with it.
            assert await _records(second, RUN)
            between.opened.set()
            await run
        await world.close()

    asyncio.run(scenario())


@backends
@checks
@pytest.mark.parametrize("cleanup", ["release", "discard"])
def test_an_owners_late_release_leaves_newer_files(world, monkeypatch, check, cleanup):
    async def scenario():
        first = _steps_app(world)
        registry = first._environment_lifecycle.shared_allocations
        with pytest.raises(_Crash):
            await _run(first, "on_release", crash_after="planner")
        [entry] = registry._live.values()
        gate = _held_before(monkeypatch, check)
        if cleanup == "discard":
            _keep_state_once(entry.environment.binding)
            late = asyncio.create_task(registry._discard(entry))
        else:
            late = asyncio.create_task(registry._release(entry, "completed"))
        await _reached(gate, late)
        await _run(_steps_app(world), "after_step")
        _edit(world)
        gate.opened.set()
        assert await late is (True if cleanup == "discard" else None)
        assert _files(world) == EDITED
        await world.close()

    asyncio.run(scenario())


@backends
def test_a_hand_release_that_lost_its_lease_writes_nothing(world):
    async def scenario():
        first = _steps_app(world)
        registry = first._environment_lifecycle.shared_allocations
        with pytest.raises(_Crash):
            await _run(first, "on_release", crash_after="planner")
        [entry] = registry._live.values()
        before = _files(world)

        def expired():
            raise SharedAllocationClaimLost("The disposal lease was lost or expired.")

        hold = SimpleNamespace(record=entry.record, check_active=expired)
        with pytest.raises(SharedAllocationClaimLost):
            await _shared_allocation_operations._finalize(
                registry._records, entry.key.record_id, hold, entry.environment.binding, entry.bound
            )
        assert _files(world) == before
        await world.close()

    asyncio.run(scenario())


FRESH = {"calc.py": "fresh", "plan.md": "fresh"}


class _WriteFresh(Tool):
    spec = ToolSpec(name="write_fresh", parallel_safe=False, workspace_mutation=True)

    async def run(self, ctx, args):
        for name, text in FRESH.items():
            await ctx.workspace.write_bytes(name, text.encode())
        return ToolResult(content="written")


@pytest.fixture
def unreachable(monkeypatch):
    """A sandbox that no other process can reconnect to, as a brokered one."""

    create = shared._ReconnectingFactory.create

    async def without_metadata(self, request):
        return replace(await create(self, request), reconnect_metadata={})

    monkeypatch.setattr(shared._ReconnectingFactory, "create", without_metadata)


async def _crashed_after_the_first_step(world):
    first = _steps_app(world)
    with pytest.raises(_Crash):
        await _run(first, "on_release", crash_after="planner")
    shared._crash(first)


async def _fresh_run(world, *, pause: bool):
    """A newer attempt with a sandbox of its own, paused before its copy-back or finished."""

    world.open_process()
    app, before = world.app(_call("write_fresh"), _done()), Gate()
    app.register_agent(AgentSpec(name="writer", model="scripted"), tools=[_WriteFresh()])
    registry = app._environment_lifecycle.shared_allocations
    copy_back = registry.copy_back_session

    async def pausing(*args, **kwargs):
        if pause:
            await before()
        return await copy_back(*args, **kwargs)

    registry.copy_back_session = pausing
    run = asyncio.create_task(_run(app, "after_step", agents=["writer"]))
    if pause:
        await _reached(before, run)
    else:
        await run
    return app, before, run


# Whether the newer attempt's files are in the source when the older copy-back goes on.
orders = pytest.mark.parametrize("published", [True, False], ids=["newer-first", "older-first"])


async def _older_wrote_nothing(world, published, files, before, run):
    assert _files(world) == (FRESH if published else files)
    before.opened.set()
    await run
    assert _files(world) == FRESH


@backends
@checks
@orders
def test_a_replaced_sandbox_is_not_copied_back_after_a_step(
    world, unreachable, monkeypatch, check, published
):
    async def scenario():
        files, gate = _files(world), _held_before(monkeypatch, check)
        late = asyncio.create_task(_run(_steps_app(world), "after_step"))
        await _reached(gate, late)
        app, before, run = await _fresh_run(world, pause=not published)
        [orphan] = (await _records(app, RUN))["orphans"]
        gate.opened.set()
        with pytest.raises(StepError) as failed:
            await late
        assert isinstance(failed.value.__cause__, SharedAllocationClaimLost)
        await _older_wrote_nothing(world, published, files, before, run)
        assert orphan in (await _records(app, RUN))["orphans"]
        await world.close()

    asyncio.run(scenario())


@backends
@checks
@orders
@pytest.mark.parametrize("cleanup", ["release", "discard"])
def test_an_owner_disposes_of_a_replaced_sandbox_without_copying_it_back(
    world, unreachable, monkeypatch, check, published, cleanup
):
    async def scenario():
        first = _steps_app(world)
        registry = first._environment_lifecycle.shared_allocations
        with pytest.raises(_Crash):
            await _run(first, "on_release", crash_after="planner")
        [entry] = registry._live.values()
        files, gate = _files(world), _held_before(monkeypatch, check)
        if cleanup == "discard":
            _keep_state_once(entry.environment.binding)
            late = asyncio.create_task(registry._discard(entry))
        else:
            late = asyncio.create_task(registry._release(entry, "completed"))
        await _reached(gate, late)
        app, before, run = await _fresh_run(world, pause=not published)
        gate.opened.set()
        assert await late is (True if cleanup == "discard" else None)
        await _older_wrote_nothing(world, published, files, before, run)
        # Nothing else could reach that sandbox, so its owner disposed of it.
        assert await _records(app, RUN) == {}
        assert not entry.bound.workspace.root.exists()
        await world.close()

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("outcome", ["completed", "interrupted"])
def test_a_sandbox_replaced_before_its_release_is_disposed_of(world, unreachable, outcome):
    async def scenario():
        first = _steps_app(world)
        registry = first._environment_lifecycle.shared_allocations
        with pytest.raises(_Crash):
            await _run(first, "on_release", crash_after="planner")
        [entry] = registry._live.values()
        # No attempt can publish this any more, so it doesn't hold the sandbox back.
        entry.pending_copy_back.add("a-step")
        app, _before, _run_task = await _fresh_run(world, pause=False)
        await registry._release(entry, outcome)
        assert _files(world) == FRESH
        assert await _records(app, RUN) == {}
        assert not entry.bound.workspace.root.exists()
        await world.close()

    asyncio.run(scenario())


@backends
@checks
@orders
def test_a_hand_release_leaves_a_replaced_sandbox_to_be_discarded(
    world, monkeypatch, check, published
):
    async def scenario():
        await _crashed_after_the_first_step(world)
        operator = world.app()
        [allocation] = (await operator.list_shared_allocations()).allocations
        files, gate = _files(world), _held_before(monkeypatch, check)

        def release(mode):
            return operator.release_shared_allocation(
                allocation.allocation_id, mode=mode, inactive_for_seconds=0, force=True
            )

        late = asyncio.create_task(release("copy_back"))
        await _reached(gate, late)
        app, before, run = await _fresh_run(world, pause=not published)
        gate.opened.set()
        with pytest.raises(SharedAllocationClaimLost, match="replaced"):
            await late
        await _older_wrote_nothing(world, published, files, before, run)
        [orphan] = (await _records(app, RUN))["orphans"]
        assert orphan == allocation.allocation_id and world.sandboxes.disposed.count(orphan) == 0
        with pytest.raises(SharedAllocationReleaseRefused):
            await release("copy_back")
        await release("discard")
        assert _files(world) == FRESH
        assert await _records(app, RUN) == {}
        await world.close()

    asyncio.run(scenario())


@backends
def test_discarding_a_replaced_sandbox_does_not_finish_its_kept_copy_back(world, monkeypatch):
    """A failed release can leave its binding here. Its retry is a copy-back too."""

    async def scenario():
        await _crashed_after_the_first_step(world)
        operator = world.app()
        [allocation] = (await operator.list_shared_allocations()).allocations

        def release(mode):
            return operator.release_shared_allocation(
                allocation.allocation_id, mode=mode, inactive_for_seconds=0, force=True
            )

        async def failing():
            raise OSError("the source is away")

        with monkeypatch.context() as patched:
            patched.setattr(bindings, "require_copy_back_owed", failing)
            patched.setattr(shared._SandboxBinding, "abandon", lambda self, bound: False)
            with pytest.raises(OSError):
                await release("copy_back")
        app, _before, _run_task = await _fresh_run(world, pause=False)
        await release("discard")
        assert _files(world) == FRESH
        assert await _records(app, RUN) == {}
        await world.close()

    asyncio.run(scenario())
