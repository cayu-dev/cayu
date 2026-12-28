"""A close against a delivery or a new turn that another process makes at any step of it."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from uuid import uuid4

import pytest
from tests.core.test_external_wait_hosting import (
    WORKER,
    RegistrarPolicy,
    _delivery,
    _park,
    _reserve,
)
from tests.core.test_external_wait_hosting import _drain as _work
from tests.core.test_external_waits_in_tasks_edges import _stores

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers.base import ModelStreamEvent
from cayu.runtime import _session_continuation_owner
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.external_waits import (
    ExternalWaitConflict,
    ExternalWaitScope,
    ExternalWaitUnavailable,
    external_wait_digest,
)
from cayu.sessions.records import SessionStatus, SessionStatusConflict
from cayu.sessions.requests import ResumeRequest
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec

BACKENDS = ["sqlite", "postgres"]

# Each is the call that begins a step of the close, in this order; "requested" is the
# moment after its request to retire is stored.
STEPS = ["judge", "cancel", "request", "requested", "retire", "close", "commit"]


class _Died(BaseException):
    """The process went away."""


# Both processes run the same code, so either could continue the session.
_SAME = ExecutionProfileBehaviorIdentity(
    name="tests:close-races", behavior_version="1", implementation_version="1"
)


class _Send(Tool):
    def __init__(self):
        self.spec = ToolSpec(
            name="send",
            description="Send the video.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            effect=ToolEffect.NONE,
            execution_profile_identity=_SAME,
        )
        super().__init__()
        self.calls = 0

    async def run(self, ctx, args):
        self.calls += 1
        return ToolResult(content="sent")


class _Provider(ScriptedModelProvider):
    """Answers once its gate is open."""

    execution_profile_identity = _SAME

    def __init__(self, turns):
        super().__init__(turns)
        self.gate = asyncio.Event()
        self.gate.set()
        self.asked = asyncio.Event()

    async def stream(self, request):
        self.asked.set()
        await self.gate.wait()
        async for event in super().stream(request):
            yield event


def _says(text="ok"):
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _sends():
    return [
        ModelStreamEvent.tool_call(name="send", arguments={}, id="call-" + uuid4().hex[:6]),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


class _Process:
    def __init__(self, stores, scope, turns, *, hosts=True):
        self.provider, self.tool = _Provider(turns), _Send()
        self.app = CayuApp(session_store=stores[0], task_store=stores[1], enable_logging=False)
        self.app.register_provider(self.provider, default=True)
        self.app.register_agent(AgentSpec(name="root", model="model"), tools=[self.tool])
        self.hosting = (
            self.app.host_external_waits(
                access_policy=RegistrarPolicy(), context=WORKER, scopes={scope: ("renderer",)}
            )
            if hosts
            else None
        )

    async def aclose(self):
        await self.app.aclose()
        if self.hosting is not None:
            await self.hosting.aclose()


class _World:
    """A session of ``worker``, which ``closer``, another process, closes."""

    def __init__(self, closer, worker, scope, store, monkeypatch):
        self.closer, self.worker, self.scope, self.store = closer, worker, scope, store
        self.monkeypatch = monkeypatch
        self.session_id = f"video-{uuid4().hex[:8]}"
        self.running = []

    async def waits(self, key="job-1", *, resume=False):
        hosting = self.worker.hosting
        correlation, registration = await _reserve(hosting, self.scope, key=key)
        await hosting.register(registration, context=WORKER)
        if resume:
            await hosting.resume_to_wait(self._resume(), registration, context=WORKER)
        else:
            await _park(hosting, registration, self.session_id)
        return correlation, registration

    async def ends_wait(self, registration):
        """Its wait is cancelled, so the session rests without one."""
        with suppress(ExternalWaitConflict):  # The close cancelled it already.
            await self.worker.hosting.waits.cancel(
                registration.correlation, operation_key="not-needed", context=WORKER
            )
        await self.worker.hosting.adapter.service_wait(registration, context=WORKER)

    def _resume(self):
        return ResumeRequest(
            session_id=self.session_id, messages=[Message.text("user", "Once more.")]
        )

    async def turn(self):
        async for _ in self.worker.app.resume(self._resume()):
            pass

    async def until(self, task, reached):
        """Return once ``task`` is done or ``reached``; ``finishes`` waits for its end."""
        seen = asyncio.create_task(reached.wait())
        self.running.append(task)
        await asyncio.wait({task, seen}, return_when=asyncio.FIRST_COMPLETED)
        seen.cancel()
        if task.done():
            await task

    async def finishes(self):
        self.worker.provider.gate.set()
        for task in self.running:
            await task
        # On a busy machine a service stops watching its turn before the turn has ended.
        while await self.status() is SessionStatus.RUNNING:
            await asyncio.sleep(0.05)

    def at(self, step, act):
        """Run ``act`` when the close reaches ``step``."""
        abandonment = self.closer.app._session_abandonment
        hosting = self.closer.hosting
        owner, name = {
            "judge": (abandonment, "_wait_as_found"),
            "cancel": (hosting and hosting.waits, "cancel"),
            "request": (hosting and hosting.adapter, "_request_retirement"),
            "requested": (hosting and hosting.adapter, "_request_retirement"),
            "retire": (_session_continuation_owner.SessionContinuationOwner, "_observe"),
            "close": (abandonment._incomplete_recovery, "close_waiting_session"),
            "commit": (abandonment._incomplete_recovery, "_commit_abandonment"),
        }[step]
        original, self.reached = getattr(owner, name), []

        async def acts_first(*args, **kwargs):
            begins = not kwargs.get("check_only") and (
                # The retirement is one of the writes that go through its owner.
                step != "retire" or kwargs["key"][-1] == "released-retirement"
            )
            if not begins or self.reached:
                return await original(*args, **kwargs)
            self.reached.append(step)
            if step == "requested":
                result = await original(*args, **kwargs)
                await act()
                return result
            await act()
            return await original(*args, **kwargs)

        self.monkeypatch.setattr(owner, name, acts_first)

    async def close(self):
        return await self.closer.app.close_session(self.session_id, reason="Not needed.")

    async def status(self):
        return (await self.store.load(self.session_id)).status

    def closer_ran_nothing(self):
        assert self.closer.provider.requests == [] and not self.closer.provider.asked.is_set()
        assert self.closer.tool.calls == 0


@asynccontextmanager
async def _world(backend, tmp_path, request, monkeypatch, turns, *, closer_hosts=True):
    # Two connections to one database: one store object would share its running work.
    stores = _stores(backend, None, tmp_path, request)
    own = _stores(backend, None, tmp_path, request)
    scope = ExternalWaitScope(application_scope="video-" + uuid4().hex, generation=1)
    closer = _Process(own, scope, [_says("not here")] * 3, hosts=closer_hosts)
    worker = _Process(stores, scope, turns)
    try:
        yield _World(closer, worker, scope, stores[0], monkeypatch)
    finally:
        await closer.aclose()
        await worker.aclose()
        for store in (*reversed(own), *reversed(stores)):
            await store.close()


_EARLY = [("accepted before", step) for step in STEPS if step != "cancel"]
_SERVICED = [("is being serviced", step) for step in STEPS if step != "cancel"]
_ARRIVING = [("arrives", step) for step in STEPS if step not in {"request", "requested"}]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reaches", ["admission", "the model", "its end"])
@pytest.mark.parametrize(("event", "step"), _EARLY + _SERVICED + _ARRIVING)
def test_a_delivery_at_any_step_of_a_close(
    event, step, reaches, backend, tmp_path, request, monkeypatch
):
    """Whichever commits first has the session; the other changes nothing of it.

    An event that ``is being serviced`` has a worker that read the wait before the close
    did anything to it, and that commits its continuation at the step.
    """

    async def scenario():
        turns = [_says(), _sends(), _says("done")]
        async with _world(backend, tmp_path, request, monkeypatch, turns) as world:
            correlation, _ = await world.waits()
            hosting, provider = world.worker.hosting, world.worker.provider
            provider.asked.clear()
            admitting, let_go = asyncio.Event(), asyncio.Event()
            about_to, may_commit = asyncio.Event(), asyncio.Event()
            admit = _session_continuation_owner.admit_continuation

            async def pauses(store, consumption, command):
                about_to.set()
                await may_commit.wait()
                if reaches == "admission":
                    await store.consume_continuation(consumption)
                    admitting.set()
                    await let_go.wait()
                return await admit(store, consumption, command)

            monkeypatch.setattr(_session_continuation_owner, "admit_continuation", pauses)
            if reaches == "the model":
                provider.gate.clear()

            async def delivered():
                if event == "arrives":
                    await hosting.deliver(_delivery(correlation), context=WORKER)
                reached = {"admission": admitting, "the model": provider.asked}
                if world.running:
                    work = world.running.pop()
                else:
                    work = asyncio.create_task(_work(world.worker.app))
                may_commit.set()
                await world.until(work, reached.get(reaches, asyncio.Event()))

            if event != "arrives":
                await hosting.deliver(_delivery(correlation), context=WORKER)
            if event == "is being serviced":
                await world.until(asyncio.create_task(_work(world.worker.app)), about_to)
                assert about_to.is_set()
            world.at(step, delivered)
            # From "requested" on, a service that reads the wait finds it stopped.
            close_wins = step in {"close", "commit"} or (
                step in {"requested", "retire"} and event != "is being serviced"
            )
            if close_wins:
                await world.close()
            else:
                with pytest.raises(SessionStatusConflict):
                    await world.close()
            assert world.reached == [step]
            world.closer_ran_nothing()
            let_go.set()
            await world.finishes()
            await _work(world.worker.app)
            world.closer_ran_nothing()
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            if close_wins:
                assert await world.status() is SessionStatus.FAILED
                assert (len(provider.requests), world.worker.tool.calls) == (1, 0)
                assert wait.handoff == "excluded"
            else:
                assert await world.status() is SessionStatus.COMPLETED
                assert (len(provider.requests), world.worker.tool.calls) == (3, 1)
                assert (wait.outcome.kind, wait.handoff) == ("event", "settled")

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("found", ["no wait", "a wait", "a wait with its event"])
@pytest.mark.parametrize("begins", ["a wait", "a turn"])
@pytest.mark.parametrize("step", STEPS)
def test_a_turn_that_begins_at_any_step_of_a_close(
    step, begins, found, backend, tmp_path, request, monkeypatch
):
    """The close ends what it checked: a wait or a turn begun since is left alone."""
    if found == "no wait" and step in {"cancel", "request", "requested", "retire"}:
        pytest.skip("A close without a wait has no such step.")
    if (found, step) in {
        ("a wait", "request"),
        ("a wait", "requested"),
        ("a wait with its event", "cancel"),
    }:
        pytest.skip("Only one of the two is written for a wait.")

    async def scenario():
        turns = [_says(), _says(), _sends(), _says("done")]
        async with _world(backend, tmp_path, request, monkeypatch, turns) as world:
            hosting, provider = world.worker.hosting, world.worker.provider
            correlation, first = await world.waits()
            if found == "no wait":
                await world.ends_wait(first)
            elif found == "a wait with its event":
                await hosting.waits.deliver(_delivery(correlation), context=WORKER)
            started = []

            async def begins_one():
                if found == "a wait":
                    await world.ends_wait(first)
                elif found == "a wait with its event":
                    await hosting.adapter.retire_execution(
                        first, operation_key=_close_key(first), context=WORKER
                    )
                if begins == "a wait":
                    started.append((await world.waits("job-2", resume=True))[0])
                else:
                    provider.asked.clear()
                    provider.gate.clear()
                    await world.until(asyncio.create_task(world.turn()), provider.asked)

            world.at(step, begins_one)
            with pytest.raises(SessionStatusConflict):
                await world.close()
            assert world.reached == [step]
            world.closer_ran_nothing()
            if begins == "a wait":
                [second] = started
                wait = await hosting.waits.inspect(second, context=WORKER)
                assert (wait.outcome, wait.handoff) == (None, "pending")
                assert await world.status() is SessionStatus.INTERRUPTED
                await hosting.deliver(_delivery(second), context=WORKER)
                await _work(world.worker.app)
                assert (len(provider.requests), world.worker.tool.calls) == (4, 1)
            else:
                assert await world.status() is SessionStatus.RUNNING
                await world.finishes()
                assert len(provider.requests) == 2
            assert await world.status() is SessionStatus.COMPLETED
            world.closer_ran_nothing()

    asyncio.run(scenario())


def _close_key(registration):
    return f"close:{external_wait_digest(registration)}"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("found", ["no wait", "a wait"])
def test_what_begins_after_a_close_is_refused(found, backend, tmp_path, request, monkeypatch):
    async def scenario():
        async with _world(backend, tmp_path, request, monkeypatch, [_says()] * 3) as world:
            correlation, first = await world.waits()
            if found == "no wait":
                await world.ends_wait(first)
            await world.close()
            receipt = await world.worker.hosting.deliver(_delivery(correlation), context=WORKER)
            assert receipt.disposition == "settled"
            await _work(world.worker.app)
            assert await world.status() is SessionStatus.FAILED
            assert len(world.worker.provider.requests) == 1
            world.closer_ran_nothing()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("owner", ["still releases", "died"])
def test_a_turn_that_parked_but_holds_its_run(owner, backend, tmp_path, request, monkeypatch):
    """A live one refuses the close and keeps its wait; a dead one is brought to rest first."""

    async def scenario():
        turns = [_says(), _sends(), _says("done")]
        async with _world(backend, tmp_path, request, monkeypatch, turns) as world:
            store, let_go, holds = type(world.store), asyncio.Event(), asyncio.Event()
            release = store.release_session_invocation

            async def held(self, command):
                if not holds.is_set():
                    holds.set()
                    if owner == "died":
                        raise _Died
                    await let_go.wait()
                return await release(self, command)

            monkeypatch.setattr(store, "release_session_invocation", held)
            correlation, registration = await _reserve(world.worker.hosting, world.scope)
            await world.worker.hosting.register(registration, context=WORKER)
            parking = asyncio.create_task(
                _park(world.worker.hosting, registration, world.session_id)
            )
            await holds.wait()
            if owner == "died":
                with pytest.raises(_Died):
                    await parking
                await world.close()
                assert await world.status() is SessionStatus.FAILED
            else:
                with pytest.raises(SessionStatusConflict):
                    await world.close()
                wait = await world.worker.hosting.waits.inspect(correlation, context=WORKER)
                assert wait.outcome is None
                let_go.set()
                await parking
                await world.close()
            wait = await world.worker.hosting.waits.inspect(correlation, context=WORKER)
            assert (wait.outcome.kind, wait.handoff) == ("cancelled", "excluded")
            world.closer_ran_nothing()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("step", ["request", "requested", "retire"])
def test_a_close_never_finishes_a_delivery_whose_worker_failed(
    step, backend, tmp_path, request, monkeypatch
):
    """The worker prepared its admission at the step and is gone: a later service finishes it."""

    async def scenario():
        turns = [_says(), _sends(), _says("done")]
        async with _world(backend, tmp_path, request, monkeypatch, turns) as world:
            correlation, registration = await world.waits()
            hosting = world.worker.hosting
            await hosting.waits.deliver(_delivery(correlation), context=WORKER)
            admit = _session_continuation_owner.admit_continuation
            ready, may_commit, failed = asyncio.Event(), asyncio.Event(), []

            async def fails_after_preparing(store, consumption, command):
                if failed:
                    return await admit(store, consumption, command)
                ready.set()
                await may_commit.wait()
                await store.consume_continuation(consumption)
                failed.append(True)
                raise RuntimeError("the worker failed after preparing its admission")

            monkeypatch.setattr(
                _session_continuation_owner, "admit_continuation", fails_after_preparing
            )
            service = asyncio.create_task(
                hosting.adapter.service_wait(registration, context=WORKER)
            )
            await ready.wait()

            async def prepares():
                may_commit.set()
                with pytest.raises(ExternalWaitUnavailable, match="remains pending"):
                    await service

            world.at(step, prepares)
            with pytest.raises(SessionStatusConflict, match="already being delivered"):
                await world.close()
            assert world.reached == [step] and failed
            world.closer_ran_nothing()
            await hosting.adapter.service_wait(registration, context=WORKER)
            assert await world.status() is SessionStatus.COMPLETED
            assert (len(world.worker.provider.requests), world.worker.tool.calls) == (3, 1)
            world.closer_ran_nothing()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("found", ["open", "event", "event committed first", "a new wait"])
def test_a_close_from_a_process_that_hosts_no_waits(found, backend, tmp_path, request, monkeypatch):
    """Such as the CLI: the wait is only records in the store, so the same rules hold there."""

    async def scenario():
        turns = [_says(), _sends(), _says("done")]
        async with _world(
            backend, tmp_path, request, monkeypatch, turns, closer_hosts=False
        ) as world:
            hosting, provider = world.worker.hosting, world.worker.provider
            correlation, first = await world.waits()
            second = []
            if found.startswith("event"):
                await hosting.deliver(_delivery(correlation), context=WORKER)
            if found == "event committed first":
                world.at("judge", lambda: _work(world.worker.app))
            elif found == "a new wait":

                async def begins_one():
                    await world.ends_wait(first)
                    second.append((await world.waits("job-2", resume=True))[0])

                world.at("retire", begins_one)
            if found in {"open", "event"}:
                await world.close()
                wait = await hosting.waits.inspect(correlation, context=WORKER)
                elected = "event" if found == "event" else "cancelled"
                assert (wait.outcome.kind, wait.handoff) == (elected, "excluded")
                # The process that hosts the wait finds it over, whatever it does next.
                late = await hosting.deliver(_delivery(correlation), context=WORKER)
                assert late.disposition == ("accepted" if found == "event" else "settled")
                await hosting.adapter.service_wait(first, context=WORKER)
                await _work(world.worker.app)
                assert not (
                    await hosting.waits.inspect(correlation, context=WORKER)
                ).pending_handoff
                assert await world.status() is SessionStatus.FAILED
                assert (len(provider.requests), world.worker.tool.calls) == (1, 0)
            else:
                with pytest.raises(SessionStatusConflict):
                    await world.close()
                if second:
                    wait = await hosting.waits.inspect(second[0], context=WORKER)
                    assert (wait.outcome, wait.handoff) == (None, "pending")
                    assert await world.status() is SessionStatus.INTERRUPTED
                else:
                    assert await world.status() is SessionStatus.COMPLETED
                    assert (len(provider.requests), world.worker.tool.calls) == (3, 1)
            world.closer_ran_nothing()

    asyncio.run(scenario())


def test_a_dead_turn_of_an_environment_that_is_not_here_is_closed(tmp_path, request, monkeypatch):
    """It parked, its process died before it let go of its run, and its environment isn't here."""

    async def scenario():
        async with _world("sqlite", tmp_path, request, monkeypatch, [_says()]) as world:
            store = type(world.store)

            async def dies(self, command):
                raise _Died

            world.worker.app.register_environment(
                Environment(spec=EnvironmentSpec(name="its-worker"))
            )
            _, registration = await _reserve(world.worker.hosting, world.scope)
            await world.worker.hosting.register(registration, context=WORKER)
            with monkeypatch.context() as patched:
                patched.setattr(store, "release_session_invocation", dies)
                with pytest.raises(_Died):
                    await world.worker.hosting.run_to_wait(
                        RunRequest(
                            agent_name="root",
                            environment_name="its-worker",
                            session_id=world.session_id,
                            messages=[Message.text("user", "Submit the render.")],
                        ),
                        registration,
                        context=WORKER,
                    )
            await world.close()
            assert await world.status() is SessionStatus.FAILED
            wait = await world.worker.hosting.waits.inspect(
                registration.correlation, context=WORKER
            )
            assert (wait.outcome.kind, wait.handoff) == ("cancelled", "excluded")
            world.closer_ran_nothing()

    asyncio.run(scenario())
