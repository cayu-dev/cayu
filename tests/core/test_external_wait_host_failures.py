"""One wait that can't be serviced leaves the host serving the others."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from tests.core.test_external_wait_hosting import (
    WORKER,
    RegistrarPolicy,
    _delivery,
    _drain,
    _reserve,
)
from tests.core.test_external_waits_in_tasks_recovery import _answer

from cayu import AgentSpec, CayuApp, Message, RunRequest, external_wait_host
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.external_wait_host import ExternalWaitHost
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed
from cayu.sessions.external_waits import ExternalWaitScope
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec

_SCOPE = ExternalWaitScope(application_scope="video", generation=1)
_ERRORS = {
    "tool": "ExecutionProfileMismatchError",
    "environment": "KeyError",
    "provider": "ProviderNotRegistered",
}


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:host-failures:{name}", behavior_version="1", implementation_version="1"
    )


class _Provider(ScriptedModelProvider):
    def __init__(self, name: str) -> None:
        super().__init__([_answer() for _ in range(4)])
        self.name = name

    @property
    def execution_profile_identity(self):
        return _identity(self.name)


class _Lookup(Tool):
    def __init__(self, description: str) -> None:
        self.spec = ToolSpec(
            name="lookup",
            description=description,
            input_schema={"type": "object", "properties": {}},
            effect=ToolEffect.NONE,
            execution_profile_identity=_identity("lookup"),
        )
        super().__init__()

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="queued")


class _Clock:
    ahead = timedelta()

    def __call__(self) -> datetime:
        return datetime.now(UTC) + self.ahead


def _deploy(tmp_path, clock, *, without: str | None = None) -> CayuApp:
    """The application as one release registers it; ``without`` is what it changed."""
    app = CayuApp(
        session_store=SQLiteSessionStore(tmp_path / "sessions.db", ownership_clock=clock),
        task_store=SQLiteTaskStore(tmp_path / "tasks.db", clock=clock, ownership_clock=clock),
        enable_logging=False,
        clock=clock,
    )
    app.register_provider(_Provider("main"), default=True)
    if without != "provider":
        app.register_provider(_Provider("second"))
    if without != "environment":
        app.register_environment(
            Environment(
                EnvironmentSpec(name="studio", execution_profile_identity=_identity("studio"))
            )
        )
    if without != "agent":
        app.register_agent(
            AgentSpec(name="cut-off", model="model", provider_name="second"),
            tools=[_Lookup("New words." if without == "tool" else "Look the render up.")],
        )
    app.register_agent(AgentSpec(name="other", model="model"))
    return app


def _hosting(app):
    return app.host_external_waits(
        access_policy=RegistrarPolicy(), context=WORKER, scopes={_SCOPE: ("renderer",)}
    )


async def _close(app, hosting):
    await app.aclose()
    await hosting.aclose()
    await app.task_store.close()
    await app.session_store.close()


async def _two_waits(tmp_path, clock, monkeypatch):
    """Two waits with their events in; the first one's process died before it parked."""
    app = _deploy(tmp_path, clock)
    hosting = _hosting(app)

    async def lost(*args, **kwargs):
        raise asyncio.CancelledError

    for key in ("a-cut-off", "b-other"):
        correlation, registration = await _reserve(hosting, _SCOPE, key=key)
        await hosting.register(registration, context=WORKER)
        agent = key[2:]
        with monkeypatch.context() as patched:
            if agent == "cut-off":
                patched.setattr(_ExternalExecutionToWait, "park", lost)
            with suppress(asyncio.CancelledError):
                await hosting.run_to_wait(
                    RunRequest(
                        agent_name=agent,
                        session_id=agent,
                        environment_name="studio" if agent == "cut-off" else None,
                        messages=[Message.text("user", "The render was submitted.")],
                    ),
                    registration,
                    context=WORKER,
                )
        await hosting.waits.deliver(_delivery(correlation), context=WORKER)
    await _close(app, hosting)


def _said(caplog):
    """What the host logged about its waits."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == external_wait_host.__name__
    ]


async def _handoffs(app):
    return [
        (await app.session_store._read_external_wait(_SCOPE, key)).handoff
        for key in ("a-cut-off", "b-other")
    ]


@pytest.mark.parametrize("entrance", ["loop", "hosted"])
@pytest.mark.parametrize("without", ["tool", "environment", "provider", "agent"])
def test_a_deploy_that_broke_one_wait_leaves_the_others_served(
    without, entrance, tmp_path, monkeypatch, caplog
):
    async def scenario():
        clock = _Clock()
        await _two_waits(tmp_path, clock, monkeypatch)
        clock.ahead = timedelta(hours=1)
        app = _deploy(tmp_path, clock, without=without)
        hosting = _hosting(app)
        if entrance == "hosted":
            await hosting.sweep()
            await _drain(app)
        else:
            tried, pages, stop = [], [], asyncio.Event()

            class Host(ExternalWaitHost):
                async def service_row(self, row):
                    tried.append(row.correlation.request.correlation_key)
                    return await super().service_row(row)

                async def service_once(self, **kwargs):
                    pages.append(await super().service_once(**kwargs))
                    if len(pages) == 4:
                        stop.set()
                    return pages[-1]

            with caplog.at_level(logging.WARNING, logger="cayu.external_wait_host"):
                await Host(hosting.adapter, context=WORKER).run(
                    scope=_SCOPE, source="renderer", stop=stop, interval_s=0.01
                )
            assert all("a-cut-off" in page.pending for page in pages)
            said = _said(caplog)
            if without == "agent":
                # Recovery skips the session itself, as it did.
                assert not any(page.failures for page in pages) and said == []
            else:
                error = _ERRORS[without]
                for page in pages:
                    [failure] = page.failures
                    assert (failure.correlation_key, failure.kind, failure.error) == (
                        "a-cut-off",
                        "failed",
                        error,
                    )
                # Four polls: one try, and one line that says what is wrong.
                assert tried.count("a-cut-off") == 1
                assert len(said) == 1 and error in said[0]
        assert await _handoffs(app) == ["pending", "settled"]
        await _close(app, hosting)

        # The next deploy has everything again, and serves it.
        clock.ahead = timedelta(hours=2)
        app = _deploy(tmp_path, clock)
        hosting = _hosting(app)
        host = ExternalWaitHost(hosting.adapter, context=WORKER)
        pages = [await host.service_once(scope=_SCOPE, source="renderer") for _ in range(2)]
        assert await _handoffs(app) == ["settled", "settled"], pages
        await _close(app, hosting)

    asyncio.run(scenario())


async def _registered(hosting):
    """Two registered waits without an event."""
    correlations = {}
    for key in ("a", "b"):
        correlations[key], registration = await _reserve(hosting, _SCOPE, key=key)
        await hosting.register(registration, context=WORKER)
    return correlations


def _failing_host(hosting, fails, tried):
    class Host(ExternalWaitHost):
        async def service_row(self, row):
            key = row.correlation.request.correlation_key
            tried.append(key)
            if key == "a":
                await fails()
            return "settled", None

    return Host(hosting.adapter, context=WORKER)


@pytest.mark.parametrize("trouble", ["store", "cancel", "permission"])
def test_the_hosts_own_trouble_still_ends_it(trouble, monkeypatch):
    async def scenario():
        app = CayuApp(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            enable_logging=False,
        )
        hosting = _hosting(app)
        await _registered(hosting)
        error = {
            "store": sqlite3.OperationalError("disk I/O error"),
            "cancel": asyncio.CancelledError(),
            "permission": PermissionError("not granted"),
        }[trouble]

        async def fails():
            if trouble == "store":

                async def away(*args, **kwargs):
                    raise sqlite3.OperationalError("still away")

                monkeypatch.setattr(app.session_store, "_read_external_wait", away)
            raise error

        tried = []
        host = _failing_host(hosting, fails, tried)
        with pytest.raises(type(error)) as caught:
            await host.run(scope=_SCOPE, source="renderer", stop=asyncio.Event())
        assert caught.value is error or trouble == "cancel"
        assert tried == ["a"]
        monkeypatch.undo()
        await _close_memory(app, hosting)

    asyncio.run(scenario())


async def _close_memory(app, hosting):
    await app.aclose()
    await hosting.aclose()


def test_a_host_of_a_closing_application_ends():
    async def scenario():
        app = CayuApp(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            enable_logging=False,
        )
        hosting = _hosting(app)
        await _registered(hosting)

        async def fails():
            app._admission.seal()
            raise RuntimeError("the application is going away")

        with pytest.raises(ApplicationAdmissionsSealed):
            await asyncio.wait_for(
                _failing_host(hosting, fails, []).run(
                    scope=_SCOPE, source="renderer", stop=asyncio.Event(), interval_s=0.001
                ),
                60,
            )
        await _close_memory(app, hosting)

    asyncio.run(scenario())


def test_an_event_that_arrives_during_a_failing_try_is_tried_at_once():
    async def scenario():
        app = CayuApp(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            enable_logging=False,
        )
        hosting = _hosting(app)
        correlations = await _registered(hosting)
        tried, stop = [], asyncio.Event()

        async def fails():
            if tried.count("a") == 1:
                await hosting.waits.deliver(_delivery(correlations["a"]), context=WORKER)
                raise RuntimeError("a read failed")
            stop.set()

        await asyncio.wait_for(
            _failing_host(hosting, fails, tried).run(
                scope=_SCOPE, source="renderer", stop=stop, interval_s=0.001
            ),
            20,
        )
        assert tried == ["a", "b", "a", "b"]
        await _close_memory(app, hosting)

    asyncio.run(scenario())


def test_a_failed_wait_is_tried_again_ever_later_or_once_it_changes(monkeypatch, caplog):
    async def scenario():
        app = CayuApp(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            enable_logging=False,
        )
        hosting = _hosting(app)
        correlations = await _registered(hosting)
        now, tried, stop, broken = [0.0], [], asyncio.Event(), [True]
        monkeypatch.setattr(
            external_wait_host, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time)
        )

        async def fails():
            if broken[0]:
                raise RuntimeError("private text")

        host = _failing_host(hosting, fails, tried)
        polled = asyncio.Event()
        once = host.service_once

        async def service_once(**kwargs):
            page = await once(**kwargs)
            polled.set()
            return page

        host.service_once = service_once

        async def tries(at):
            """How often the failing wait was tried over some polls at this time."""
            now[0] = at
            before = tried.count("a")
            for _ in range(3):
                polled.clear()
                # A loop that ended polls no more.
                await asyncio.wait_for(polled.wait(), 60)
            return tried.count("a") - before

        with caplog.at_level(logging.WARNING, logger="cayu.external_wait_host"):
            running = asyncio.create_task(
                host.run(scope=_SCOPE, source="renderer", stop=stop, interval_s=0.001)
            )
            assert await tries(0) == 1
            assert [await tries(at) for at in (29, 30, 89, 90)] == [0, 1, 0, 1]
            at = 90 + 120
            for pause in (240, 480, 960, 1920, 3600, 3600):
                assert await tries(at) == 1
                assert await tries(at + pause - 1) == 0
                at += pause
            # The wait itself changed: it is tried at once, and the pause starts over.
            before = tried.count("a")
            await hosting.waits.deliver(_delivery(correlations["a"]), context=WORKER)
            await tries(at - 1)
            assert tried.count("a") == before + 1
            assert await tries(at + 28) == 0
            [said] = _said(caplog)
            assert "RuntimeError" in said and "private text" not in said
            # It recovers, and a later failure is said again.
            broken[0] = False
            assert await tries(at + 29) >= 1
            broken[0] = True
            assert await tries(at + 29) == 1
            assert len(_said(caplog)) == 2
            stop.set()
            await running
        # A page asked for by hand always tries.
        for _ in range(2):
            page = await once(scope=_SCOPE, source="renderer")
            assert [failure.kind for failure in page.failures] == ["failed"]
        await _close_memory(app, hosting)

    asyncio.run(scenario())
