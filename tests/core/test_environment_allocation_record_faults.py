"""An allocation's recorded ending is never ahead of the truth, whatever fails when.

Each case runs a generated sequence of invocations against a provider that knows which
containers live. A fault hits one store or provider call: the process dies before or after
it, the call is refused, or its acknowledgement is lost. A new process then recovers the
session, which a second fault may hit, and goes on. The records are compared with the
containers after every process.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import random
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.environments._finalization_disposal import checkpoint_finalization_disposal
from cayu.environments.bindings import NativeBinding
from cayu.environments.factory import (
    EnvironmentAllocationScope,
    EnvironmentAllocationState,
    EnvironmentFactory,
    EnvironmentFactoryOperation,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryResult,
)
from cayu.providers import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.sessions.requests import InterruptSessionRequest

SESSION_ID = "sess_allocations"
FAULTS = ("dies-before", "dies-after", "refused", "lost-acknowledgement")
OUTCOMES = ("complete", "fail", "interrupt")
#: Seeds of a CI run; ``CAYU_ALLOCATION_FAULT_SEEDS`` runs more of them.
SEEDS = int(os.environ.get("CAYU_ALLOCATION_FAULT_SEEDS", "24"))
#: Always run: a process that dies while a container is being removed, by the session's own
#: finalization and by recovery. They fail if the ending is recorded before the removal.
TELLING_SEEDS = (86, 115)
GROUPS = 4
#: About how many calls one undisturbed invocation makes, and one recovery.
WRITES, RECOVERY_WRITES = 40, 16
REFUSABLE_CALLS, RECOVERY_REFUSABLE_CALLS = 100, 50

_READS = ("load", "query", "list", "get", "count", "find")


class ProcessDied(BaseException):
    """The process is gone: nothing it still calls reaches the store or the provider."""


@dataclass
class World:
    """What outlives a process: the containers, and the faults still to come."""

    #: Each fault's kind, and the call it hits, counted from the fault before it.
    faults: list[tuple[str, int]] = field(default_factory=list)
    calls: int = 0
    dead: bool = False
    hits: list[str] = field(default_factory=list)
    next_id: int = 0
    duplicates: list[str] = field(default_factory=list)
    #: Container id to its allocation, for every container ever created and those that live.
    created: dict[str, str] = field(default_factory=dict)
    living: dict[str, str] = field(default_factory=dict)

    async def call(self, name: str, operation: Callable[[], Awaitable[Any]]) -> Any:
        if self.dead:
            raise ProcessDied(name)
        fault, fault_at = self.faults[0] if self.faults else (None, 0)
        if name.endswith("_persisted_event_side_effect_delivered") or (
            fault != "refused" and name.startswith(_READS)
        ):
            # Delivery to sinks touches no allocation, and dying at a read is dying after
            # the write before it.
            return await operation()
        self.calls += 1
        hit = self.calls == fault_at
        if hit:
            self.hits.append(f"{fault} {name}")
            self.faults.pop(0)
            self.calls = 0
        if hit and fault == "dies-before":
            self.dead = True
            raise ProcessDied(name)
        if hit and fault == "refused":
            raise ConnectionError(f"{name} was refused")
        try:
            result = await operation()
        except ValueError as error:
            if "evt_ealloc_" in str(error):
                self.duplicates.append(str(error))
            raise
        if hit and fault == "dies-after":
            self.dead = True
            raise ProcessDied(name)
        if hit:
            raise ConnectionError(f"{name} lost its acknowledgement")
        return result

    async def create(self, allocation_id: str) -> str:
        async def operation() -> str:
            self.next_id += 1
            container = f"container-{self.next_id}"
            self.created[container] = self.living[container] = allocation_id
            return container

        return await self.call("create", operation)

    async def find(self, allocation_id: str) -> str | None:
        async def operation() -> str | None:
            return next((c for c, owner in self.living.items() if owner == allocation_id), None)

        return await self.call("find", operation)

    async def remove(self, container: str | None) -> None:
        async def operation() -> None:
            self.living.pop(container or "", None)

        await self.call("remove", operation)


_INSIDE_STORE: ContextVar[bool] = ContextVar("inside_store", default=False)


@pytest.fixture(autouse=True)
def faulty_store_calls(monkeypatch) -> None:
    """Make every public coroutine of a store with a ``world`` one call that can fail.

    The class itself is patched: a subclass that overrides these methods loses the
    protocols the store attests for its own implementations.
    """

    def wrap(name: str, original: Callable[..., Any]) -> Callable[..., Any]:
        async def method(self: Any, *args: Any, **kwargs: Any) -> Any:
            world = getattr(self, "world", None)
            if world is None or _INSIDE_STORE.get():
                return await original(self, *args, **kwargs)

            async def operation() -> Any:
                token = _INSIDE_STORE.set(True)
                try:
                    return await original(self, *args, **kwargs)
                finally:
                    _INSIDE_STORE.reset(token)

            return await world.call(name, operation)

        return method

    for name, member in list(vars(InMemorySessionStore).items()):
        if not name.startswith("_") and inspect.iscoroutinefunction(member):
            monkeypatch.setattr(InMemorySessionStore, name, wrap(name, member))


class Binding(NativeBinding):
    def __init__(self, world: World, container: str, *, keeps_interrupted: bool) -> None:
        super().__init__()
        self._world = world
        self._container = container
        self._keeps_interrupted = keeps_interrupted

    async def finalize(self, bound: Any, *, outcome: str | None = None, metadata: Any = None):
        if outcome == "interrupted" and self._keeps_interrupted:
            return None
        await checkpoint_finalization_disposal({"container_id": self._container})
        await self._world.remove(self._container)
        return None

    def _completion_requires_successful_finalization(self, bound: Any) -> bool:
        super()._completion_requires_successful_finalization(bound)
        return True

    def _completion_finalization_recovery_state(self, bound: Any) -> dict[str, Any]:
        return {"container_id": self._container}

    async def _recover_completion_finalization(
        self, workspace: Any, runner: Any, *, recovery_state: dict[str, Any], **request: Any
    ) -> Any:
        assert recovery_state == {"container_id": self._container}
        return await self.bind(workspace, runner, **request)


def _container(reconnect_metadata: dict[str, Any]) -> str:
    # Not the id as it stands, so a test can tell where an id it finds came from.
    return f"container-{reconnect_metadata['number']}"


class Factory(EnvironmentFactory):
    """Reconnects one exact container, or materializes a new one under a reserved name."""

    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:allocation-factory", behavior_version="1", implementation_version="1"
    )

    def __init__(
        self, world: World, *, by_name: bool, attests: bool, keeps_interrupted: bool
    ) -> None:
        self._world = world
        self._by_name = by_name
        self._attests = attests
        self._keeps_interrupted = keeps_interrupted

    def allocation_scope(self, request: Any) -> EnvironmentAllocationScope:
        return EnvironmentAllocationScope(provider="fake", adapter_generation="fake.v1")

    async def create_recoverable(self, request: Any, allocation: Any) -> EnvironmentFactoryResult:
        allocation_id = allocation.intent.allocation_id
        if allocation.state is EnvironmentAllocationState.UNPREPARED:
            allocation.name_resource(resource_name=f"name-{allocation_id}")
            await allocation.prepare({"name": f"name-{allocation_id}"})
        if allocation.state is EnvironmentAllocationState.PREPARED:
            await allocation.mark_dispatched()
        if self._by_name:
            await allocation.acknowledge(self._reconnect_metadata(allocation_id, None))
            return await self._materialize(request, allocation_id, allocation)
        if allocation.state is EnvironmentAllocationState.ACKNOWLEDGED:
            container = _container(allocation.acknowledged_reconnect_metadata)
        else:
            container = await self._world.find(allocation_id)
            container = container or await self._world.create(allocation_id)
            allocation.name_resource(resource_id=container)
            await allocation.acknowledge(self._reconnect_metadata(allocation_id, container))
        return self._result(request, allocation_id, container, allocation)

    async def create(self, request: Any) -> EnvironmentFactoryResult:
        assert request.operation is EnvironmentFactoryOperation.RECONNECT
        allocation_id = request.reconnect_metadata["allocation"]
        if self._by_name:
            return await self._materialize(request, allocation_id, None)
        container = _container(request.reconnect_metadata)
        if await self._world.find(allocation_id) != container:
            raise RuntimeError("The exact container is gone.")
        return self._result(request, allocation_id, container, None)

    def _reconnect_metadata(self, allocation_id: str, container: str | None) -> dict[str, Any]:
        if self._by_name:
            return {"allocation": allocation_id}
        assert container is not None
        return {"allocation": allocation_id, "number": container.removeprefix("container-")}

    async def _materialize(self, request: Any, allocation_id: str, allocation: Any):
        await self._world.remove(await self._world.find(allocation_id))
        container = await self._world.create(allocation_id)
        return self._result(request, allocation_id, container, allocation)

    def _result(self, request: Any, allocation_id: str, container: str, allocation: Any):
        async def release(action: EnvironmentFactoryReleaseAction) -> None:
            if action is EnvironmentFactoryReleaseAction.DISCARD:
                await self._world.remove(container)
                if (
                    allocation is not None
                    and allocation.state is EnvironmentAllocationState.REAPING
                ):
                    await allocation.mark_reaped()

        return EnvironmentFactoryResult(
            environment=Environment(
                EnvironmentSpec(name=request.environment_name),
                binding=Binding(self._world, container, keeps_interrupted=self._keeps_interrupted),
            ),
            reconnect_metadata=self._reconnect_metadata(allocation_id, container),
            release=release,
        )

    async def reap_allocation(self, request: Any, allocation: Any) -> None:
        container = await self._world.find(allocation.intent.allocation_id)
        if (
            container is None
            and not self._by_name
            and allocation.state is EnvironmentAllocationState.DISPATCHED
        ):
            raise RuntimeError("The create may still land.")
        if not await allocation.mark_reaping():
            return
        if not allocation.dispatch_precluded:
            await self._world.remove(container)
        await allocation.mark_reaped()

    async def recover_finalization_disposal(self, request: Any, state: dict[str, Any]) -> None:
        await self._world.remove(state["container_id"])

    async def is_allocation_disposed(self, request: Any) -> bool:
        if not self._attests:
            return False
        return await self._world.find(request.reconnect_metadata["allocation"]) is None


class Provider(ModelProvider):
    name = "fake"
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:provider", behavior_version="1", implementation_version="1"
    )

    def __init__(self, outcome: str) -> None:
        self._outcome = outcome

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        yield ModelStreamEvent.text_delta("working")
        if self._outcome == "interrupt":
            await asyncio.Event().wait()
        if self._outcome == "fail":
            yield ModelStreamEvent.error("model service unavailable")
            return
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


@dataclass
class Case:
    """One generated sequence. ``outcomes`` is one invocation each."""

    by_name: bool
    attests: bool
    keeps_interrupted: bool
    outcomes: tuple[str, ...]
    world: World = field(default_factory=World)
    processes: int = 0

    @classmethod
    def generate(cls, seed: int) -> Case:
        choose = random.Random(seed)
        return cls(
            by_name=choose.random() < 0.4,
            attests=choose.random() < 0.8,
            keeps_interrupted=choose.random() < 0.6,
            outcomes=tuple(choose.choice(OUTCOMES) for _ in range(choose.randint(1, 3))),
        )

    def describe(self) -> str:
        return f"{self.outcomes} {self.world.hits} by_name={self.by_name} attests={self.attests}"

    def app(self, store: InMemorySessionStore, outcome: str) -> CayuApp:
        app = CayuApp(session_store=store, enable_logging=False, clock=self.now)
        app.register_provider(Provider(outcome), default=True)
        app.register_agent(AgentSpec(name="agent", model="fake-model"))
        app.register_environment_factory(
            EnvironmentSpec(
                name="sandbox",
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="tests:sandbox", behavior_version="1", implementation_version="1"
                ),
            ),
            Factory(
                self.world,
                by_name=self.by_name,
                attests=self.attests,
                keeps_interrupted=self.keeps_interrupted,
            ),
            default=True,
        )
        return app

    def now(self) -> datetime:
        # A new process starts long after the previous one's leases ran out.
        return datetime.now(UTC) + timedelta(hours=self.processes)

    def in_process(self, body: Callable[[], Awaitable[None]]) -> None:
        """Run ``body`` as a process of its own, which may die or see a refused call."""

        self.processes += 1
        self.world.dead = False

        limit: asyncio.Timeout | None = None

        async def limited() -> None:
            nonlocal limit
            async with asyncio.timeout(30) as limit:
                await body()

        try:
            asyncio.run(limited())
        except ProcessDied:
            pass
        except BaseExceptionGroup as error:
            if not self.world.hits or error.split((ProcessDied, Exception))[1] is not None:
                raise
        except Exception:
            # A refused call may fail an invocation. What it leaves is what is checked.
            if not self.world.hits:
                raise
        assert self.world.dead or not (limit and limit.expired()), f"hangs: {self.describe()}"

    def run(self, store: InMemorySessionStore) -> None:
        store.world = self.world  # type: ignore[attr-defined]

        async def invoke(outcome: str) -> None:
            app = self.app(store, outcome)
            messages = [Message.text("user", "go on")]
            if await store.load(SESSION_ID) is None:
                stream = app.run(
                    RunRequest(agent_name="agent", session_id=SESSION_ID, messages=messages)
                )
            else:
                stream = app.resume(ResumeRequest(session_id=SESSION_ID, messages=messages))

            async def interrupt() -> None:
                request = InterruptSessionRequest(session_id=SESSION_ID)
                async for _ in app.interrupt_session(request):
                    pass

            async with asyncio.TaskGroup() as tasks:
                async for event in stream:
                    if outcome == "interrupt" and event.type is EventType.MODEL_TEXT_DELTA:
                        tasks.create_task(interrupt())
            await app.drain_environment_cleanups(timeout_s=5)

        async def recover() -> None:
            if await store.load(SESSION_ID) is None:
                return
            app = self.app(store, "complete")
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=SESSION_ID)
            )
            await app.drain_environment_cleanups(timeout_s=5)

        for outcome in self.outcomes:
            self.in_process(lambda outcome=outcome: invoke(outcome))
            self.check(store)
            recovered = 0
            while recovered < len(self.world.hits):
                # A fault in the recovery takes another recovery.
                recovered = len(self.world.hits)
                self.in_process(recover)
                self.check(store)

    def records(self, store: InMemorySessionStore) -> list[dict[str, Any]]:
        async def load() -> list[dict[str, Any]]:
            if await InMemorySessionStore.load(store, SESSION_ID) is None:
                return []
            events = await InMemorySessionStore.load_events(store, SESSION_ID)
            return [e.payload for e in events if e.type == EventType.ENVIRONMENT_ALLOCATION]

        token = _INSIDE_STORE.set(True)
        try:
            return asyncio.run(load())
        finally:
            _INSIDE_STORE.reset(token)

    def check(self, store: InMemorySessionStore) -> None:
        what = self.describe()
        records = self.records(store)
        assert not self.world.duplicates, (what, self.world.duplicates)
        steps = Counter(
            (
                record["allocation_id"],
                "ended" if record["phase"] in {"disposed", "never_created"} else record["phase"],
            )
            for record in records
        )
        assert set(steps.values()) <= {1}, (what, steps)
        prepared = {r["allocation_id"] for r in records if r["phase"] == "prepared"}
        assert set(self.world.created.values()) <= prepared, what
        for record in records:
            allocation = record["allocation_id"]
            assert allocation in prepared, (what, record)
            if record["phase"] == "disposed":
                assert allocation not in self.world.living.values(), (what, record)
            if record["phase"] == "never_created":
                assert allocation not in self.world.created.values(), (what, record)
            if "resource_id" in record:
                assert self.world.created[record["resource_id"]] == allocation, (what, record)


def run_with_fault(seed: int) -> Case:
    choose = random.Random(f"fault-{seed}")
    case = Case.generate(seed)
    # A sequence that makes fewer calls than this runs undisturbed.
    invocations = len(case.outcomes)
    for writes, refusable in (
        (WRITES * invocations, REFUSABLE_CALLS * invocations),
        (RECOVERY_WRITES, RECOVERY_REFUSABLE_CALLS),
    ):
        fault = choose.choice(FAULTS)
        calls = refusable if fault == "refused" else writes
        case.world.faults.append((fault, choose.randint(1, calls)))
    case.run(InMemorySessionStore())
    return case


@pytest.mark.parametrize("group", range(GROUPS))
def test_no_record_is_ahead_of_the_containers(group: int) -> None:
    for seed in sorted({*range(SEEDS), *TELLING_SEEDS})[group::GROUPS]:
        run_with_fault(seed)


@pytest.mark.parametrize(
    ("outcomes", "by_name", "keeps", "expected"),
    [
        (("complete",), False, True, ["prepared", "acknowledged", "finalized"]),
        (("fail",), False, True, ["prepared", "acknowledged", "finalized"]),
        (("interrupt",), False, False, ["prepared", "acknowledged", "finalized"]),
        # The sandbox lives on, so its allocation has no ending yet.
        (("interrupt",), False, True, ["prepared", "acknowledged"]),
        (("interrupt", "complete"), False, True, ["prepared", "acknowledged", "finalized"]),
        # A completed session keeps a reserved name, under which its next run may create
        # another container. The ending waits until the next invocation retires it.
        (("complete",), True, True, ["prepared", "acknowledged"]),
        (
            ("complete", "complete"),
            True,
            True,
            ["prepared", "acknowledged", "attested", "prepared", "acknowledged"],
        ),
        (
            ("complete", "complete"),
            False,
            True,
            ["prepared", "acknowledged", "finalized"] * 2,
        ),
    ],
)
def test_the_steps_of_undisturbed_sessions(outcomes, by_name, keeps, expected) -> None:
    case = Case(by_name=by_name, attests=True, keeps_interrupted=keeps, outcomes=outcomes)
    store = InMemorySessionStore()
    case.run(store)
    assert [r.get("proof", r["phase"]) for r in case.records(store)] == expected
