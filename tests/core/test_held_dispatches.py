"""A queued dispatch that can't start holds up nothing but its own session's later ones."""

from __future__ import annotations

import asyncio
import contextlib
import copy
from contextvars import ContextVar

import pytest
from tests.core import test_dispatch_closed_session as closed_session
from tests.core.test_dispatch import _dispatch_request

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, SessionStatus
from cayu.approvals.tools import PendingToolCallApproval, ResolutionActor, ResolutionActorSource
from cayu.environments import Environment, EnvironmentSpec
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfilePolicy,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.sessions import InMemorySessionStore, SessionExecutionConfig, SessionStatusConflict
from cayu.sessions import _pending_tool_round_reader as pending_rounds
from cayu.sessions._model_failover import ModelFailoverPolicy, ModelTarget
from cayu.sessions._pending_tool_round import PendingToolRound
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.transcript_input import DeferredInteractionInput
from cayu.tasks import InMemoryTaskStore, TaskStatus, TaskStoreDispatcher
from cayu.tasks import _execution_settlement as ownership
from cayu.tasks import _held_dispatches as held_dispatches
from cayu.tasks import dispatch as dispatch_module
from cayu.tools import UserInputTool, gateway
from cayu.tools.exposure import ToolCapabilityCeiling
from cayu.tools.grants import TargetedToolGrant

unique = closed_session.unique
world = closed_session.world
every_store = pytest.mark.parametrize("backend", closed_session.BACKENDS)
HELLO = Message.text("user", "hello")
POST_ONLY = ToolCapabilityCeiling(tool_names=("post",))
OTHER = ModelTarget(provider_name="other", model="scripted-model")


@pytest.fixture(autouse=True)
def patient(monkeypatch) -> None:
    """A step alone gives up on a store that is slow, here because the machine is busy."""

    monkeypatch.setattr(ownership, "_OBSERVATION_TIMEOUT_SECONDS", 30)


class _Gone(closed_session._Provider):
    """A provider that only some workers have."""

    def __init__(self) -> None:
        super().__init__("gone")

    def preflight_portable_messages(self, **request) -> None:
        pass


GONE = ModelTarget(provider_name="gone", model="gone")


async def _submit(world, session_id, name, **changes):
    request = _dispatch_request(session_id, name).model_copy(
        update={"messages": [Message.text("user", name)], **changes}
    )
    return await world.app.dispatch(request)


async def _status(world, handle):
    return (await world.task(handle)).status


@contextlib.asynccontextmanager
async def _busy(world, session_id, app=None):
    """Another run holds the session until the block ends, or until it is cancelled."""

    world.provider.waiting.clear()

    async def resume():
        request = ResumeRequest(
            session_id=session_id, messages=[Message.text("user", "please wait")]
        )
        async for _ in (app or world.app).resume(request):
            pass

    running = asyncio.create_task(resume())
    try:
        await world.provider.waiting.wait()
        yield running
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


async def _resume(world, session_id, text, **options):
    messages = [Message.text("user", text)]
    async for _ in world.app.resume(
        ResumeRequest(session_id=session_id, messages=messages, **options)
    ):
        pass


def _failing(monkeypatch, world, dispatch_id):
    """Every attempt of this dispatch fails before it starts. Says which were tried."""

    coordinator = world.app._queued_dispatch_coordinator
    execute, tried = coordinator.execute, []

    def failing(envelope):
        tried.append(envelope.request.dispatch_id)
        if envelope.request.dispatch_id == dispatch_id:
            raise RuntimeError("the store went away")
        return execute(envelope)

    monkeypatch.setattr(coordinator, "execute", failing)
    return tried


def _process(world, **options):
    """Another process: an application and a dispatcher of its own on the same stores."""

    dispatcher = TaskStoreDispatcher(
        world.tasks, task_type=world.queue, **options.pop("dispatcher", {})
    )
    app = CayuApp(
        session_store=world.sessions,
        task_store=world.tasks,
        dispatcher=dispatcher,
        enable_logging=False,
        **options,
    )
    app.register_provider(world.provider, default=True)
    app.register_provider(world.other)
    app.register_environment(world.box)
    app.register_agent(AgentSpec(name="other", model="scripted-model", provider_name="other"))
    app.register_agent(
        AgentSpec(name="root", model="scripted-model"),
        tools=world.tools,
        tool_policy=closed_session._AskBeforePosting(),
    )
    return app, dispatcher


def _count(monkeypatch, store, names):
    """Count the calls, without those that one of them makes itself.

    A store that is subclassed or patched itself isn't trusted as built in.
    """

    calls = []
    inside = ContextVar("inside", default=False)
    for name in names:
        owner = next(kind for kind in type(store).__mro__ if name in vars(kind))
        call = vars(owner)[name]

        async def counted(*args, _call=call, _name=name, **kwargs):
            if inside.get():
                return await _call(*args, **kwargs)
            calls.append(_name)
            token = inside.set(True)
            try:
                return await _call(*args, **kwargs)
            finally:
                inside.reset(token)

        monkeypatch.setattr(owner, name, counted)
    return calls


@every_store
def test_a_busy_session_lets_others_pass_and_keeps_its_order(backend, world, unique) -> None:
    async def scenario(world):
        busy, free = unique("busy"), unique("free")
        await world.run(busy, "hello")
        await world.run(free, "hello")
        async with _busy(world, busy):
            waiting = [await _submit(world, busy, unique(f"busy-{n}")) for n in range(3)]
            behind = await _submit(world, free, unique("behind"))
            put_back = await world.step()
            assert put_back.dispatch_id == waiting[0].dispatch_id
            assert put_back.metadata["requeued"] is True
            assert (await world.step()).dispatch_id == behind.dispatch_id
            assert await _status(world, behind) is TaskStatus.COMPLETED
            # It isn't claimed again, and what it left behind is as it was.
            assert await world.step() is None
            assert [await _status(world, handle) for handle in waiting] == [TaskStatus.PENDING] * 3
            assert (await world.task(waiting[0])).status_reason is None
        done = [(await world.step()).dispatch_id for _ in waiting]
        assert done == [handle.dispatch_id for handle in waiting]
        assert [await _status(world, handle) for handle in waiting] == [TaskStatus.COMPLETED] * 3

    world(scenario, backend)


# What the worker changed, whether the dispatch names its tools, and what it says it lacks.
REFUSALS = [
    ("agent", True, "Agent not registered: root"),
    ("provider", True, "Provider not registered: scripted"),
    ("environment", True, "Environment not registered: box"),
    ("target", True, "Provider not registered: gone"),
    ("tool", True, "contains an unregistered tool"),
    ("tool", False, "Another execution profile (changed: "),
    ("discovery", True, "Tool discovery view"),
    ("discovery", False, "Tool discovery view"),
    ("policy", False, "Another execution profile (changed: "),
]


async def _events(world, session_id):
    return [
        record.event.id
        for record in await world.sessions.query_events(
            EventQuery(session_id=session_id, limit=1000)
        )
    ]


def _changed(world, change):
    """A worker of another version, in a process of its own."""

    dispatcher = TaskStoreDispatcher(world.tasks, task_type=world.queue)
    app = closed_session._changed(world, change)
    return app, dispatcher


@every_store
@pytest.mark.parametrize(("change", "names_tools", "lacks"), REFUSALS)
def test_a_dispatch_waits_for_a_worker_that_fits_and_lets_others_pass(
    change, names_tools, lacks, backend, world, unique
) -> None:
    async def scenario(world):
        stuck, free = unique("stuck"), unique("free")
        await world.run(stuck, "hello", environment_name="box")
        await world.run(free, "hello", agent_name="other")
        target = None
        if change == "target":
            world.app.register_provider(_Gone())
            target = GONE
        first = await _submit(
            world,
            stuck,
            unique("first"),
            tool_capability_ceiling=POST_ONLY if names_tools else None,
            target=target,
        )
        # In the same queue, which depends on what a dispatch carries.
        behind = await _submit(
            world,
            free,
            unique("behind"),
            tool_capability_ceiling=ToolCapabilityCeiling() if names_tools else None,
        )
        before = await _events(world, stuck)
        generations = []
        for number in range(2):
            app, dispatcher = _changed(world, change)
            worker_id = f"another-version-{number}"
            left = await dispatcher.process_next(app, worker_id=worker_id)
            assert left.dispatch_id == first.dispatch_id
            assert left.metadata["requeued"] is True
            waiting = await world.task(first)
            assert waiting.status is TaskStatus.PENDING
            assert waiting.status_reason.startswith("No worker fits yet. The last one to try: ")
            assert lacks in waiting.status_reason
            if number == 0:
                passed = await dispatcher.process_next(app, worker_id=worker_id)
                assert passed.dispatch_id == behind.dispatch_id
                assert await _status(world, behind) is TaskStatus.COMPLETED
            for _ in range(3):
                assert await dispatcher.process_next(app, worker_id=worker_id) is None
            generations.append((await world.task(first)).claim_generation)
        # Each took it once, and neither left anything in the session.
        assert generations[1] - generations[0] == generations[0]
        assert await _events(world, stuck) == before
        await world.step()
        done = await world.task(first)
        assert (done.status, done.error, done.status_reason) == (TaskStatus.COMPLETED, None, None)

    world(scenario, backend)


@every_store
@pytest.mark.parametrize("ends", ["cancelled", "ran elsewhere", "closed", "deleted"])
def test_a_dispatch_left_to_others_stops_holding_its_session(ends, backend, world, unique) -> None:
    async def scenario(world):
        session = unique("session")
        if ends == "closed":
            await world.cut_off(session)
        else:
            await world.run(session, "hello")
        world.app.register_provider(_Gone())
        first = await _submit(world, session, unique("first"), target=GONE)
        second = await _submit(world, session, unique("second"))
        app, dispatcher = _process(world)

        async def step():
            return await dispatcher.process_next(app, worker_id="here")

        assert (await step()).dispatch_id == first.dispatch_id
        # It would overtake the first.
        assert await step() is None
        if ends == "cancelled":
            cancelled = await world.tasks.cancel_task(first.metadata["queue_task_id"])
            assert "No worker fits" not in (cancelled.status_reason or "")
            assert (await step()).dispatch_id == second.dispatch_id
            assert await _status(world, second) is TaskStatus.COMPLETED
        elif ends == "ran elsewhere":
            assert (await world.step()).dispatch_id == first.dispatch_id
            assert await _status(world, first) is TaskStatus.COMPLETED
            assert (await step()).dispatch_id == second.dispatch_id
        else:
            if ends == "closed":
                await world.close(session)
            else:
                await world.app.delete_session(session)
                # That writes no event, so the worker learns of it with the next one.
                assert await step() is None
                await world.run(unique("elsewhere"), "hello")
            for handle in (first, second):
                assert (await step()).dispatch_id == handle.dispatch_id
                assert await _status(world, handle) is TaskStatus.FAILED
        assert await step() is None

    world(scenario, backend)


@every_store
def test_an_unexpected_error_is_tried_again_only_when_nothing_else_is_left(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        broken, free = unique("broken"), unique("free")
        await world.run(broken, "hello")
        await world.run(free, "hello")
        first = await _submit(world, broken, unique("first"))
        second = await _submit(world, broken, unique("second"))
        behind = [await _submit(world, free, unique(f"behind-{n}")) for n in range(2)]
        coordinator = world.app._queued_dispatch_coordinator
        execute, tried = coordinator.execute, []

        def failing(envelope):
            tried.append(envelope.request.dispatch_id)
            if envelope.request.dispatch_id == first.dispatch_id:
                raise RuntimeError("the store went away")
            return execute(envelope)

        monkeypatch.setattr(coordinator, "execute", failing)
        with pytest.raises(RuntimeError, match="went away"):
            await world.step()
        assert await _status(world, first) is TaskStatus.PENDING
        for handle in behind:
            assert (await world.step()).dispatch_id == handle.dispatch_id
        with pytest.raises(RuntimeError, match="went away"):
            await world.step()
        assert tried.count(first.dispatch_id) == 2
        assert second.dispatch_id not in tried
        monkeypatch.setattr(coordinator, "execute", execute)
        assert (await world.step()).dispatch_id == first.dispatch_id
        assert (await world.step()).dispatch_id == second.dispatch_id

    world(scenario, backend)


@every_store
def test_a_steady_backlog_does_not_keep_a_put_back_dispatch_waiting(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        broken, free = unique("broken"), unique("free")
        await world.run(broken, "hello")
        await world.run(free, "hello")
        first = await _submit(world, broken, unique("first"))
        backlog = [await _submit(world, free, unique(f"old-{n}")) for n in range(2)]
        tried = _failing(monkeypatch, world, first.dispatch_id)
        with pytest.raises(RuntimeError, match="went away"):
            await world.step()
        # Something else is always waiting from here on.
        for n in range(3):
            backlog.append(await _submit(world, free, unique(f"new-{n}")))
        for handle in backlog[:3]:
            assert (await world.step()).dispatch_id == handle.dispatch_id
        # What was there before it was put back has had its turn, and so has one more.
        with pytest.raises(RuntimeError, match="went away"):
            await world.step()
        assert tried.count(first.dispatch_id) == 2
        assert (await world.step()).dispatch_id == backlog[3].dispatch_id

    world(scenario, backend)


@every_store
@pytest.mark.parametrize("first_names_tools", [False, True])
@pytest.mark.parametrize("trouble", ["busy", "error"])
def test_a_session_keeps_its_order_across_the_two_queues(
    trouble, first_names_tools, backend, world, unique, monkeypatch
) -> None:
    """A dispatch that names its tools is in a queue of its own."""

    async def scenario(world):
        session, free = unique("session"), unique("free")
        await world.run(session, "hello")
        await world.run(free, "hello")
        # All of them, so that no dispatch changes the session for the next one.
        named = ToolCapabilityCeiling(tool_names=tuple(tool.spec.name for tool in world.tools))
        ceilings = (named, None) if first_names_tools else (None, named)
        order = []
        busy = _busy(world, session) if trouble == "busy" else contextlib.nullcontext()
        async with busy:
            for n, ceiling in enumerate((*ceilings, *ceilings)):
                order.append(
                    await _submit(world, session, unique(f"n-{n}"), tool_capability_ceiling=ceiling)
                )
            assert len({(await world.task(handle)).type for handle in order}) == 2
            with monkeypatch.context() as while_in_trouble:
                if trouble == "error":
                    tried = _failing(while_in_trouble, world, order[0].dispatch_id)
                    for _ in range(4):
                        with pytest.raises(RuntimeError, match="went away"):
                            await world.step()
                    assert set(tried) == {order[0].dispatch_id}
                else:
                    assert (await world.step()).dispatch_id == order[0].dispatch_id
                    assert await world.step() is None
                    # Nothing that another worker remembers is needed for the order.
                    other_app, other = _process(world)
                    step = await other.process_next(other_app, worker_id="other")
                    assert step.dispatch_id == order[0].dispatch_id
        done = [(await world.step()).dispatch_id for _ in order]
        assert done == [handle.dispatch_id for handle in order]
        assert {await _status(world, handle) for handle in order} == {TaskStatus.COMPLETED}

    world(scenario, backend)


@every_store
def test_a_dispatch_that_names_a_tool_its_session_gave_up_fails_once(
    backend, world, unique
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        first = await _submit(world, session, unique("first"), tool_capability_ceiling=POST_ONLY)
        second = await _submit(world, session, unique("second"))
        # Nothing was wrong with it when it was sent.
        without_tools = ToolCapabilityCeiling()
        await _resume(world, session, "go on", tool_capability_ceiling=without_tools)
        assert (await world.step()).status.value == "failed"
        refused = await world.task(first)
        assert refused.status is TaskStatus.FAILED
        assert refused.error["error_type"] == "ValueError"
        assert "never widened" in refused.error["error"]
        assert (await world.step()).dispatch_id == second.dispatch_id
        assert (await world.task(second)).status in {TaskStatus.COMPLETED, TaskStatus.FAILED}

    world(scenario, backend)


@pytest.mark.parametrize(
    "change",
    [
        {"tool_capability_ceiling": POST_ONLY},
        {"failover": ModelFailoverPolicy(fallbacks=(OTHER,), max_total_attempts=3)},
    ],
    ids=["tools", "failover"],
)
def test_a_dispatch_that_no_pending_recovery_accepts_fails_and_the_next_one_runs(
    change, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        world.sessions.__class__ = InMemorySessionStore
        session = unique("session")
        await world.run(session, "hello")
        first = await _submit(world, session, unique("first"), **change)
        second = await _submit(world, session, unique("second"))
        read = pending_rounds.pending_tool_round_from_checkpoint
        pending = PendingToolRound(
            model_step_id=f"mstep_{'1' * 32}",
            model_attempt_id=f"matt_{'2' * 32}",
            tool_round_id=f"tround_{'3' * 32}",
            agent_name="root",
            execution_profile_fingerprint="c" * 64,
            tool_calls=[
                PendingToolCallApproval(tool_call_id="call", tool_name="ask_user", arguments={})
            ],
        )

        with monkeypatch.context() as while_pending:
            # A process that ended in a tool round leaves one behind.
            while_pending.setattr(
                pending_rounds,
                "pending_tool_round_from_checkpoint",
                lambda checkpoint, **options: read(checkpoint, **options) or pending,
            )
            await world.sessions.update_status(session, SessionStatus.INTERRUPTED)
            assert (await world.step()).status.value == "failed"
        assert "recovery is pending" in (await world.task(first)).error["error"]
        assert (await world.step()).dispatch_id == second.dispatch_id

    world(scenario, "memory")


async def _repeats_its_model(world, session, unique, monkeypatch):
    failover = ModelFailoverPolicy(fallbacks=(OTHER,), max_total_attempts=3)
    first = await _submit(world, session, unique("first"), failover=failover)
    await _resume(world, session, "go on", target=OTHER)
    return first


async def _grants(world, session, unique):
    grant = TargetedToolGrant(request_id="once", tool_id="cayu:ask_user")
    return await _submit(world, session, unique("first"), tool_grants=(grant,))


async def _grants_a_given_up_tool(world, session, unique, monkeypatch):
    first = await _grants(world, session, unique)
    await _resume(world, session, "go on", tool_capability_ceiling=POST_ONLY)
    return first


async def _grants_too_much(world, session, unique, monkeypatch):
    first = await _grants(world, session, unique)
    monkeypatch.setattr(gateway, "CALL_TOOL_MAX_CONTEXT_BYTES", 1)
    return first


async def _changes_its_model_with_input_left(world, session, unique, monkeypatch):
    first = await _submit(world, session, unique("first"), target=OTHER)
    load = world.sessions.load_deferred_interaction_input

    async def left(session_id):
        found = await load(session_id)
        if (await world.task(first)).status is not TaskStatus.CLAIMED or session_id != session:
            return found
        return DeferredInteractionInput(interaction_id="earlier", source_messages=[HELLO])

    monkeypatch.setattr(world.sessions, "load_deferred_interaction_input", left)
    return first


def _adopts(reason):
    return ExecutionProfileAdoptionIntent(
        idempotency_key="once",
        reason=reason,
        requested_by=ResolutionActor(subject="someone", source=ResolutionActorSource.REQUEST),
    )


class _AdoptEverything(ExecutionProfilePolicy):
    @property
    def identity(self):
        return "tests:adopt-everything:v1"

    async def decide(self, request):
        return ExecutionProfilePolicyResult(
            action=ExecutionProfilePolicyAction.ADOPT, reason="Fine."
        )


async def _adopts_again(world, session, unique, monkeypatch, reason="Once."):
    world.app, world.dispatcher = _process(world, execution_profile_policy=_AdoptEverything())
    world.app.register_agent(AgentSpec(name="plain", model="scripted-model"))

    # The same words, since they are part of what was adopted.
    async def submit(name, why):
        return await _submit(
            world,
            session,
            unique(name),
            messages=[HELLO],
            target=OTHER,
            profile_adoption=_adopts(why),
        )

    await submit("done", "Once.")
    first = await submit("first", reason)
    assert (await world.step()).status.value == "completed"
    return first


async def _reuses_an_adoption_key(world, session, unique, monkeypatch):
    return await _adopts_again(world, session, unique, monkeypatch, "Something else.")


@pytest.mark.parametrize(
    ("queue_it", "error_type"),
    [
        (_repeats_its_model, "ValueError"),
        (_grants_a_given_up_tool, "ValueError"),
        (_grants_too_much, "ValueError"),
        (_changes_its_model_with_input_left, "RuntimeError"),
        (_adopts_again, "RuntimeError"),
        (_reuses_an_adoption_key, "ValueError"),
    ],
)
def test_a_request_that_can_never_succeed_fails_once(
    queue_it, error_type, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        world.sessions.__class__ = InMemorySessionStore
        world.app.register_agent(
            AgentSpec(name="granted", model="scripted-model"),
            tools=[UserInputTool(), world.post],
            targeted_tool_mode="call_tool",
        )
        session, free = unique("session"), unique("free")
        world.app.register_agent(AgentSpec(name="plain", model="scripted-model"))
        agent = {
            _repeats_its_model: "plain",
            _adopts_again: "plain",
            _reuses_an_adoption_key: "plain",
            _changes_its_model_with_input_left: "plain",
            _grants_a_given_up_tool: "granted",
            _grants_too_much: "granted",
        }.get(queue_it, "root")
        await world.run(session, "hello", agent_name=agent)
        await world.run(free, "hello")
        first = await queue_it(world, session, unique, monkeypatch)
        behind = [await _submit(world, name, f"behind-{name}") for name in (session, free)]
        # The two queues take turns, so the free session's may come first.
        done = [(await world.step()).dispatch_id for _ in range(3)]
        assert sorted(done) == sorted(handle.dispatch_id for handle in (first, *behind))
        refused = await world.task(first)
        assert refused.status is TaskStatus.FAILED
        assert refused.error["error_type"] == error_type
        assert refused.error["error"]
        assert [await _status(world, handle) for handle in behind] == [TaskStatus.COMPLETED] * 2

    world(scenario, "memory")


@pytest.mark.parametrize("missing", ["agent", "environment", "provider"])
def test_what_the_check_before_the_run_misses_waits_for_another_worker(
    missing, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        world.app.register_environment(Environment(EnvironmentSpec(name="place")))
        session = unique("session")
        await world.run(session, "hello", environment_name="place")
        first = await _submit(world, session, unique("first"))
        with monkeypatch.context() as patched:
            for name in ("agent", "environment", "provider"):
                patched.setattr(
                    world.app._queued_dispatch_coordinator, f"_get_{name}", lambda _name: None
                )
            registered = getattr(world.app, f"_{missing}_registry")
            patched.setattr(registered, f"_{missing}s", {})
            assert (await world.step()).metadata["requeued"] is True
            waiting = await world.task(first)
            assert waiting.status is TaskStatus.PENDING
            assert f"{missing.capitalize()} not registered: " in waiting.status_reason
            assert await world.step() is None

    world(scenario, "memory")


def test_a_failover_provider_that_only_another_worker_has_waits(world, unique, monkeypatch) -> None:
    failover = ModelFailoverPolicy(
        fallbacks=(ModelTarget(provider_name="gone", model="gone"),), max_total_attempts=3
    )

    monkeypatch.setattr(
        closed_session._Provider, "preflight_portable_messages", lambda *_, **__: None
    )

    async def scenario(world):
        world.sessions.__class__ = InMemorySessionStore
        session, free = unique("session"), unique("free")
        with_it, fitting = _process(world)
        with_it.register_provider(_Gone())
        here, world.app = world.app, with_it
        await world.run(session, "hello", failover=failover)
        first = await _submit(world, session, unique("first"), failover=failover)
        behind = await _submit(world, session, unique("behind"), failover=failover)
        world.app = here
        await world.run(free, "hello")
        passes = await _submit(world, free, unique("passes"))
        done = {(await world.step()).dispatch_id for _ in range(2)}
        assert done == {first.dispatch_id, passes.dispatch_id}
        assert await world.step() is None
        waiting = await world.task(first)
        assert waiting.status is TaskStatus.PENDING
        assert "Provider not registered: gone" in waiting.status_reason
        assert await _status(world, behind) is TaskStatus.PENDING
        for handle in (first, behind):
            assert (await fitting.process_next(with_it, worker_id="fits")) is not None
            assert await _status(world, handle) is TaskStatus.COMPLETED

    world(scenario, "memory")


@every_store
def test_each_worker_takes_what_it_can_run_and_leaves_the_rest(backend, world, unique) -> None:
    async def scenario(world):
        nobody, one_only, anyone = (unique(name) for name in ("nobody", "one", "any"))
        for session in (nobody, one_only, anyone):
            await world.run(session, "hello")
        sender = world.app
        sender.register_provider(_Gone())
        sender.register_provider(closed_session._Provider("retired"))
        retired = ModelTarget(provider_name="retired", model="retired")
        first = await _submit(world, nobody, unique("first"), target=retired)
        second = await _submit(world, one_only, unique("second"), target=GONE)
        third = await _submit(world, anyone, unique("third"))
        plain, plain_dispatcher = _process(world)
        fits, fitting_dispatcher = _process(world)
        fits.register_provider(_Gone())

        async def drain(app, dispatcher, worker_id):
            seen = []
            while (handle := await dispatcher.process_next(app, worker_id=worker_id)) is not None:
                seen.append(handle.dispatch_id)
                assert len(seen) < 10
            return seen

        assert await drain(plain, plain_dispatcher, "plain") == [
            handle.dispatch_id for handle in (first, second, third)
        ]
        assert await _status(world, third) is TaskStatus.COMPLETED
        assert "gone" in (await world.task(second)).status_reason
        assert await drain(fits, fitting_dispatcher, "fits") == [
            handle.dispatch_id for handle in (first, second)
        ]
        done = await world.task(second)
        assert (done.status, done.status_reason) == (TaskStatus.COMPLETED, None)
        # Nobody has its provider. Each asked once, and the reason stays to be seen.
        for app, dispatcher in ((plain, plain_dispatcher), (fits, fitting_dispatcher)):
            assert await drain(app, dispatcher, "again") == []
        waiting = await world.task(first)
        assert waiting.status is TaskStatus.PENDING
        assert "Provider not registered: retired" in waiting.status_reason
        assert waiting.error is None

    world(scenario, backend)


def test_a_store_that_cannot_pass_over_it_fails_it_once(world, unique) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        world.app.register_provider(_Gone())
        first = await _submit(world, session, unique("first"), target=GONE)
        second = await _submit(world, session, unique("second"))
        app, dispatcher = _process(world)
        dispatcher._held._store_passes_over = False
        for _ in range(2):
            await dispatcher.process_next(app, worker_id="here")
        refused = await world.task(first)
        assert refused.status is TaskStatus.FAILED
        assert refused.error["error_type"] == "ProviderNotRegistered"
        assert "Provider not registered: gone" in refused.error["error"]
        assert await _status(world, second) is TaskStatus.COMPLETED

    world(scenario, "memory")


@every_store
@pytest.mark.parametrize("when", ["put back", "held by a worker"])
def test_cancelling_the_dispatch_in_front_frees_the_next_one(
    when, backend, world, unique, monkeypatch
) -> None:
    """The way out of an error that nobody foresaw."""

    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        first = await _submit(world, session, unique("first"), tool_capability_ceiling=POST_ONLY)
        second = await _submit(world, session, unique("second"))
        first_id = first.metadata["queue_task_id"]
        if when == "put back":
            _failing(monkeypatch, world, first.dispatch_id)
            for _ in range(2):
                with pytest.raises(RuntimeError, match="went away"):
                    await world.step()
            assert (await world.tasks.cancel_task(first_id)).status is TaskStatus.CANCELLED
        else:
            # Another process works on it, and is going to fail before the run starts.
            app, elsewhere = _process(world, dispatcher={"lease_seconds": 3})
            hangs, goes_on = asyncio.Event(), asyncio.Event()

            async def hanging(envelope):
                hangs.set()
                await goes_on.wait()
                raise RuntimeError("the store went away")
                yield

            monkeypatch.setattr(app._queued_dispatch_coordinator, "execute", hanging)
            held = asyncio.create_task(elsewhere.process_next(app, worker_id="elsewhere"))
            await hangs.wait()
            assert await world.step() is None
            asked = await world.tasks.cancel_task(first_id)
            assert asked.status is TaskStatus.CLAIMED
            # The run could still start there, so the next one waits for that process.
            assert await world.step() is None
            goes_on.set()
            with pytest.raises(RuntimeError, match="went away"):
                await held
            assert await _status(world, first) is TaskStatus.CANCELLED
        assert (await world.step()).dispatch_id == second.dispatch_id
        assert await _status(world, second) is TaskStatus.COMPLETED

    world(scenario, backend)


@every_store
def test_two_workers_keep_the_order_of_each_session(backend, world, unique) -> None:
    async def scenario(world):
        names = [unique("one"), unique("two")]
        for name in names:
            await world.run(name, "hello")
        world.provider.answered.clear()
        queued = []
        stop = asyncio.Event()
        workers = [_process(world) for _ in range(2)]
        async with _busy(world, names[0]):
            for number in range(3):
                for name in names:
                    text = f"{name}/{number}"
                    queued.append(await _submit(world, name, text))
            running = [
                asyncio.create_task(
                    dispatcher.run_worker(
                        app, worker_id=f"worker-{n}", stop=stop, poll_interval_s=0.1
                    )
                )
                for n, (app, dispatcher) in enumerate(workers)
            ]
            while [await _status(world, h) for h in queued[1::2]] != [TaskStatus.COMPLETED] * 3:
                assert not any(worker.done() for worker in running)
                await asyncio.sleep(0.05)
            assert [await _status(world, h) for h in queued[::2]] == [TaskStatus.PENDING] * 3
        while [await _status(world, h) for h in queued] != [TaskStatus.COMPLETED] * 6:
            assert not any(worker.done() for worker in running)
            await asyncio.sleep(0.05)
        stop.set()
        await asyncio.gather(*running)
        for name in names:
            answered = [text for text in world.provider.answered if name in text]
            assert len(answered) == 3
            for number, text in enumerate(answered):
                assert f"{name}/{number}" in text

    world(scenario, backend)


@every_store
@pytest.mark.parametrize("quiet_seconds", [1, 300])
def test_the_dispatch_runs_after_the_busy_sessions_worker_died(
    quiet_seconds, backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        busy, free = unique("busy"), unique("free")
        await world.run(busy, "hello")
        await world.run(free, "hello")
        lost, _ = _process(
            world,
            session_execution=SessionExecutionConfig(
                heartbeat_interval_seconds=0.05, lease_seconds=3
            ),
        )
        world.app, world.dispatcher = _process(
            world, dispatcher={"recover_stalled_sessions_after_seconds": quiet_seconds}
        )
        async with _busy(world, busy, lost):
            first = await _submit(world, busy, unique("first"))
            behind = await _submit(world, free, unique("behind"))
            assert (await world.step()).metadata["requeued"] is True
            assert (await world.step()).dispatch_id == behind.dispatch_id
            assert await world.step() is None

            async def renews_nothing(expected, **arguments):
                return expected

            # From here on, that process is gone as far as anyone else can see.
            monkeypatch.setattr(world.sessions, "_renew_session_execution", renews_nothing)
            # The end of its lease is enough, however long the quiet time is.
            async with asyncio.timeout(60):
                while await _status(world, first) is not TaskStatus.COMPLETED:
                    await world.step()
                    await asyncio.sleep(0.05)

    world(scenario, backend)


@every_store
def test_a_session_closed_while_its_dispatch_is_held_fails_it(backend, world, unique) -> None:
    async def scenario(world):
        busy = unique("busy")
        await world.run(busy, "hello")
        async with _busy(world, busy):
            first = await _submit(world, busy, unique("first"))
            await world.step()
            assert await world.step() is None
        await world.close(busy)
        assert (await world.step()).status.value == "failed"
        refused = await world.task(first)
        assert refused.status is TaskStatus.FAILED
        assert refused.error["error_type"] == "SessionClosedConflict"

    world(scenario, backend)


@every_store
def test_another_worker_takes_what_a_lost_one_held(backend, world, unique) -> None:
    async def scenario(world):
        busy = unique("busy")
        await world.run(busy, "hello")
        async with _busy(world, busy):
            handles = [await _submit(world, busy, unique(f"busy-{n}")) for n in range(2)]
            await world.step()
            assert await world.step() is None
        # The first worker never looks again.
        world.app, world.dispatcher = _process(world)
        for handle in handles:
            assert (await world.step()).dispatch_id == handle.dispatch_id
            assert await _status(world, handle) is TaskStatus.COMPLETED

    world(scenario, backend)


@every_store
@pytest.mark.parametrize("how", ["stop", "shutdown", "cancel"])
def test_a_worker_that_holds_a_dispatch_stops_at_once(how, backend, world, unique) -> None:
    async def scenario(world):
        busy, free = unique("busy"), unique("free")
        await world.run(busy, "hello")
        await world.run(free, "hello")
        app, dispatcher = _process(world)
        async with _busy(world, busy):
            first = await _submit(world, busy, unique("first"))
            behind = await _submit(world, free, unique("behind"))
            stop = asyncio.Event()
            # So long a wait between two polls shows that the held one adds none.
            worker = asyncio.create_task(
                dispatcher.run_worker(app, worker_id="worker", stop=stop, poll_interval_s=40)
            )
            while await _status(world, behind) is not TaskStatus.COMPLETED:
                await asyncio.sleep(0.02)
            if how == "stop":
                stop.set()
            elif how == "cancel":
                worker.cancel()
            else:
                await asyncio.wait_for(app.aclose(), 10)
                stop.set()
            await asyncio.wait({worker}, timeout=10)
            assert worker.done()
            assert worker.cancelled() is (how == "cancel")
            assert await _status(world, first) is TaskStatus.PENDING
        assert (await world.step()).dispatch_id == first.dispatch_id

    world(scenario, backend)


@every_store
@pytest.mark.parametrize("read", ["the refusing session", "the held sessions"])
def test_a_worker_stopped_while_it_reads_a_busy_session_loses_nothing(
    read, backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        busy = unique("busy")
        await world.run(busy, "hello")
        async with _busy(world, busy):
            first = await _submit(world, busy, unique("first"))
            name = "read_refusing" if read == "the refusing session" else "look_again"
            if name == "look_again":
                await world.step()
            held = world.dispatcher._held.of(world.app)
            call, at, go = getattr(held, name), asyncio.Event(), asyncio.Event()

            async def slow(*args):
                at.set()
                await go.wait()
                return await call(*args)

            monkeypatch.setattr(held, name, slow)
            worker = asyncio.create_task(world.step())
            await at.wait()
            worker.cancel()
            await asyncio.sleep(0)
            go.set()
            with pytest.raises(asyncio.CancelledError):
                await worker
            assert await _status(world, first) is TaskStatus.PENDING
        assert (await world.step()).dispatch_id == first.dispatch_id
        assert await _status(world, first) is TaskStatus.COMPLETED

    world(scenario, backend)


@every_store
def test_dispatches_queued_without_a_key_wait_and_keep_their_order(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        busy, free = unique("busy"), unique("free")
        await world.run(busy, "hello")
        await world.run(free, "hello")
        async with _busy(world, busy):
            with monkeypatch.context() as before_the_update:
                before_the_update.setattr(
                    dispatch_module, "session_concurrency_key", lambda fingerprint: None
                )
                waiting = [await _submit(world, busy, unique(f"old-{n}")) for n in range(2)]
            assert (await world.task(waiting[0])).concurrency_key is None
            waiting.append(await _submit(world, busy, unique("new")))
            assert (await world.task(waiting[2])).concurrency_key is not None
            behind = await _submit(world, free, unique("behind"))
            while (step := await world.step()).dispatch_id != behind.dispatch_id:
                assert step.metadata["requeued"] is True
            assert await world.step() is None
        # The last one without a key must not overtake the first when the session is free.
        done = [(await world.step()).dispatch_id for _ in waiting]
        assert done == [handle.dispatch_id for handle in waiting]

    world(scenario, backend)


@every_store
def test_a_session_freed_before_the_worker_reads_it_is_tried_again_at_once(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        busy, free = unique("busy"), unique("free")
        await world.run(busy, "hello")
        await world.run(free, "hello")
        held = world.dispatcher._held.of(world.app)
        read = held.read_refusing
        async with _busy(world, busy) as running:
            first = await _submit(world, busy, unique("first"))
            await _submit(world, free, unique("behind"))

            async def freed_first(*args):
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)
                return await read(*args)

            monkeypatch.setattr(held, "read_refusing", freed_first)
            assert (await world.step()).metadata["requeued"] is True
            assert (await world.step()).dispatch_id == first.dispatch_id
            assert await _status(world, first) is TaskStatus.COMPLETED

    world(scenario, backend)


@every_store
def test_a_free_session_that_keeps_refusing_lets_others_pass(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        odd, free = unique("odd"), unique("free")
        await world.run(odd, "hello")
        await world.run(free, "hello")
        first = await _submit(world, odd, unique("first"))
        behind = await _submit(world, free, unique("behind"))
        coordinator = world.app._queued_dispatch_coordinator
        execute = coordinator.execute

        def refusing(envelope):
            if envelope.request.dispatch_id == first.dispatch_id:
                raise SessionStatusConflict("not now")
            return execute(envelope)

        monkeypatch.setattr(coordinator, "execute", refusing)
        steps = [(await world.step()).dispatch_id for _ in range(3)]
        assert steps == [first.dispatch_id, first.dispatch_id, behind.dispatch_id]
        assert (await world.sessions.load(odd)).status is SessionStatus.COMPLETED

    world(scenario, backend)


@every_store
def test_a_pass_reads_sessions_only_while_a_dispatch_waits_for_one(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        busy = unique("busy")
        await world.run(busy, "hello")
        reads = ["load", "load_sessions", "load_checkpoint", "inspect_session_execution"]
        async with _busy(world, busy):
            await world.step()
            sessions = _count(monkeypatch, world.sessions, reads)
            claims = _count(monkeypatch, world.tasks, ["claim_task"])
            kinds = len(world.dispatcher._claim_task_types())
            assert await world.step() is None
            assert (sessions, len(claims)) == ([], kinds)
            await _submit(world, busy, unique("first"))
            await _submit(world, busy, unique("second"))
            await world.step()
            sessions.clear()
            claims.clear()
            assert await world.step() is None
            assert (sessions, len(claims)) == (["load_sessions"], kinds)

    world(scenario, backend)


@every_store
def test_a_pass_reads_one_event_while_a_dispatch_waits_for_another_worker(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        sessions = [unique(f"session-{number}") for number in range(5)]
        for session in sessions:
            await world.run(session, "hello")
        world.app.register_provider(_Gone())
        for session in sessions:
            await _submit(world, session, f"{session}-first", target=GONE)
        app, dispatcher = _process(world)

        async def step():
            return await dispatcher.process_next(app, worker_id="here")

        checked = _count(monkeypatch, world.tasks, ["load_tasks"])
        for _ in sessions:
            assert (await step()).metadata["requeued"] is True
        # After the first, the third: each time their number has more than doubled.
        assert len(checked) == 2
        reads = _count(
            monkeypatch,
            world.sessions,
            ["load", "load_sessions", "load_checkpoint", "query_events"],
        )
        assert await step() is None
        assert reads == ["query_events"]
        reads.clear()
        await world.run(unique("later"), "hello")
        reads.clear()
        assert await step() is None
        assert reads == ["query_events", "load_sessions"]
        reads.clear()
        assert await step() is None
        assert reads == ["query_events"]

    world(scenario, backend)


@pytest.mark.parametrize("before", ["before its session is read", "before it is released"])
def test_a_session_that_closes_during_the_refusal_is_not_missed(
    before, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.cut_off(session)
        world.app.register_provider(_Gone())
        first = await _submit(world, session, unique("first"), target=GONE)
        app, dispatcher = _process(world)
        read = dispatcher._held.of(app).read_unfit

        async def closing(*args):
            if before == "before its session is read":
                await world.close(session)
                return await read(*args)
            unfit = await read(*args)
            await world.close(session)
            return unfit

        monkeypatch.setattr(dispatcher._held.of(app), "read_unfit", closing)
        assert (await dispatcher.process_next(app, worker_id="here")).metadata["requeued"] is True
        await dispatcher.process_next(app, worker_id="here")
        assert await _status(world, first) is TaskStatus.FAILED

    world(scenario, "memory")


class _AnyChange(ExecutionProfilePolicy):
    identity = "tests:any-change:v1"

    async def decide(self, request):
        raise AssertionError("A queued dispatch doesn't ask it.")


@every_store
@pytest.mark.parametrize("difference", ["none", "a policy", "a tool"])
def test_the_next_version_of_cayu_runs_what_was_queued_before(
    difference, backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        version = "cayu.runtime._execution_profile_continuation._runtime_version"
        session = unique("session")
        monkeypatch.setattr(version, lambda: "1.0.0")
        await world.run(session, "hello")
        handles = [await _submit(world, session, unique(name)) for name in ("first", "second")]
        monkeypatch.setattr(version, lambda: "2.0.0")
        if difference == "a tool":
            world.tools = world.tools[:-1]
        options = {"execution_profile_policy": _AnyChange()} if difference == "a policy" else {}
        app, dispatcher = _process(world, **options)
        done = await dispatcher.process_next(app, worker_id="next")
        assert done.dispatch_id == handles[0].dispatch_id
        if difference != "none":
            waiting = await world.task(handles[0])
            assert (waiting.status, waiting.error) == (TaskStatus.PENDING, None)
            assert "No worker fits yet" in waiting.status_reason
            assert await dispatcher.process_next(app, worker_id="next") is None
            return
        await dispatcher.process_next(app, worker_id="next")
        for handle in handles:
            assert await _status(world, handle) is TaskStatus.COMPLETED
        decided = await world.sessions.query_events(
            EventQuery(session_id=session, event_type="session.execution_profile.decided")
        )
        policies = [record.event.payload["policy_identity"] for record in decided]
        assert policies.count("cayu:runtime-upgrade-adoption:v1") == 1

    world(scenario, backend)


def test_a_store_that_does_not_pass_over_works_as_before(world, unique, monkeypatch) -> None:
    async def scenario(world):
        claim = InMemoryTaskStore.claim_task

        async def claim_anything(self, worker_id, query=None, *, lease_seconds=300):
            query = copy.copy(query)
            query._pass_over_ids = frozenset()
            return await claim(self, worker_id, query, lease_seconds=lease_seconds)

        monkeypatch.setattr(InMemoryTaskStore, "claim_task", claim_anything)
        busy = unique("busy")
        await world.run(busy, "hello")
        async with _busy(world, busy):
            handles = [await _submit(world, busy, unique(f"busy-{n}")) for n in range(2)]
            for _ in range(3):
                step = await world.step()
                assert step.dispatch_id == handles[0].dispatch_id
                assert step.metadata["requeued"] is True
            assert not world.dispatcher._held.of(world.app).lets_others_pass(
                step.metadata["queue_task_id"]
            )
        for handle in handles:
            assert (await world.step()).dispatch_id == handle.dispatch_id

    world(scenario, "memory")


def test_a_failed_read_of_the_held_sessions_does_not_stop_the_worker(
    world, unique, monkeypatch, caplog
) -> None:
    async def scenario(world):
        busy, free = unique("busy"), unique("free")
        await world.run(busy, "hello")
        await world.run(free, "hello")
        async with _busy(world, busy):
            first = await _submit(world, busy, unique("first"))
            await world.step()
            behind = await _submit(world, free, unique("behind"))

            async def unreadable(app, session_ids):
                raise OSError("no connection")

            with monkeypatch.context() as broken:
                broken.setattr(held_dispatches, "_load", unreadable)
                assert (await world.step()).dispatch_id == behind.dispatch_id
            assert "could not read a session" in caplog.text
            assert "no connection" not in caplog.text
        assert (await world.step()).dispatch_id == first.dispatch_id

    world(scenario, "memory")
