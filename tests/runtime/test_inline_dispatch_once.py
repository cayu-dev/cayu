"""An inline dispatch with a chosen id runs once in a session."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from pydantic import SecretStr
from tests.core.session_store_conformance.support import (
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_dispatch import ProfileTool
from tests.core.test_fork_controller_model_runs import _in_store
from tests.core.test_fork_controller_total_budget import GatedProvider
from tests.core.test_tool_round_runtime_publication import _FailingTerminalToolEventStore
from tests.runtime.runtime_provider_support import FakeProvider
from tests.runtime.runtime_session_support import collect_dispatch_events, collect_events
from tests.runtime.runtime_tool_support import EchoTool

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.environments import Environment, EnvironmentSpec, SyncBinding
from cayu.events import EventType
from cayu.messages import Message
from cayu.observability.events import EventSink
from cayu.providers.base import ModelStreamEvent
from cayu.runtime import _event_writer
from cayu.runtime import _inline_dispatch as inline_dispatch
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.sessions.event_delivery import PersistedEventSideEffectStatus
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import (
    KEYED_RESUME_EVENT_ID_PREFIX,
    ForkSessionRequest,
    RunRequest,
)
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import (
    DispatchAlreadyStarted,
    DispatchRequest,
    DispatchStatus,
    InMemoryTaskStore,
)
from cayu.tools.grants import TargetedToolGrant
from cayu.workspaces.local import LocalWorkspace

__all__ = ["conformance_postgres_dsn", "session_store_case"]


def _sqlite(path) -> SQLiteSessionStore:
    """With the aliases that targeted tools need."""

    keyring = PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr("A" * 43)})
    return SQLiteSessionStore(path, public_authority_alias_codec=PublicAuthorityAliasCodec(keyring))


def _says(text: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _calls_echo(call_id: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.tool_call(id=call_id, name="echo", arguments={"text": "hi"}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _app(store, provider, *, agent: str = "worker", sinks=(), targeted: bool = False) -> CayuApp:
    app = CayuApp(
        session_store=store,
        task_store=InMemoryTaskStore(),
        event_sinks=list(sinks),
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name=agent, model="fake-model"),
        tools=[ProfileTool("profile_tool") if targeted else EchoTool()],
        targeted_tool_mode="call_tool" if targeted else None,
    )
    return app


def _run() -> RunRequest:
    return RunRequest(
        agent_name="worker", session_id="s1", messages=[Message.text("user", "Start.")]
    )


def _dispatch(key: str = "work-1") -> DispatchRequest:
    return DispatchRequest(
        session_id="s1", dispatch_id=key, messages=[Message.text("user", "Go on.")]
    )


def _unnamed() -> DispatchRequest:
    return DispatchRequest(session_id="s1", messages=[Message.text("user", "Go on.")])


def test_an_inline_dispatch_id_runs_once_in_a_session(session_store_case) -> None:
    async def scenario(store):
        provider = FakeProvider([_says(str(n)) for n in range(5)])
        app = _app(store, provider)
        await collect_events(app, _run())
        first = await app.dispatch(_dispatch())
        again = await app.dispatch(_dispatch())
        # Another process on the same store.
        later = await _app(store, provider).dispatch(_dispatch())
        with pytest.raises(DispatchAlreadyStarted) as refused:
            await collect_dispatch_events(app, _dispatch())
        requests = len(provider.requests)
        other = await app.dispatch(_dispatch("work-2"))
        await app.dispatch(_unnamed())
        return first, again, later, refused.value, requests, other, len(provider.requests)

    first, again, later, refused, requests, other, all_requests = _in_store(
        session_store_case, scenario
    )
    assert first.status is DispatchStatus.COMPLETED
    assert "already_started" not in first.metadata
    for handle in (again, later):
        assert handle.status is DispatchStatus.COMPLETED
        assert handle.metadata == {"events": 0, "already_started": True}
    assert refused.status is DispatchStatus.COMPLETED
    assert refused.dispatch_id == "work-1"
    assert requests == 2
    assert other.status is DispatchStatus.COMPLETED
    assert all_requests == 4


def test_two_inline_dispatches_with_one_id_run_once(session_store_case) -> None:
    async def scenario(store):
        provider = FakeProvider([_says(str(n)) for n in range(3)])
        app = _app(store, provider)
        await collect_events(app, _run())
        handles = await asyncio.gather(app.dispatch(_dispatch()), app.dispatch(_dispatch()))
        return handles, len(provider.requests)

    handles, requests = _in_store(session_store_case, scenario)
    assert requests == 2
    assert sorted("already_started" in handle.metadata for handle in handles) == [False, True]


def test_the_caller_admitted_after_the_check_is_named(monkeypatch) -> None:
    async def scenario() -> None:
        provider = FakeProvider([_says(str(n)) for n in range(3)])
        app = _app(InMemorySessionStore(), provider)
        await collect_events(app, _run())
        private = app._dispatch_inline_private

        async def overtaken(request, **options):
            monkeypatch.setattr(app, "_dispatch_inline_private", private)
            await app.dispatch(_dispatch())
            async for event in private(request, **options):
                yield event

        monkeypatch.setattr(app, "_dispatch_inline_private", overtaken)
        with pytest.raises(DispatchAlreadyStarted):
            await collect_dispatch_events(app, _dispatch())
        assert len(provider.requests) == 2

    asyncio.run(scenario())


def test_a_dispatch_that_still_runs_is_reported_running() -> None:
    async def scenario() -> None:
        provider = GatedProvider([_says("start"), _says("work")], hold=1)
        app = _app(InMemorySessionStore(), provider)
        await collect_events(app, _run())
        running = asyncio.create_task(app.dispatch(_dispatch()))
        await asyncio.wait_for(provider.holding.wait(), 30)
        again = await app.dispatch(_dispatch())
        provider.release.set()
        assert again.status is DispatchStatus.RUNNING
        assert again.metadata["already_started"] is True
        assert (await running).status is DispatchStatus.COMPLETED

    asyncio.run(scenario())


def test_a_dispatch_refused_before_it_started_can_be_sent_again() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = FakeProvider([_says("start"), _says("work")])
        app = _app(store, provider)
        await collect_events(app, _run())
        with pytest.raises(Exception) as refused:
            await _app(store, provider, agent="other").dispatch(_dispatch())
        assert not isinstance(refused.value, DispatchAlreadyStarted)
        handle = await app.dispatch(_dispatch())
        assert handle.status is DispatchStatus.COMPLETED
        assert "already_started" not in handle.metadata

    asyncio.run(scenario())


class _Down(FakeProvider):
    """Doesn't answer the numbered requests. A session with an answer isn't pruned."""

    def __init__(self, *batches, requests: set[int]) -> None:
        super().__init__(list(batches))
        self.down, self.asked = requests, 0

    async def stream(self, request):
        self.asked += 1
        if self.asked in self.down:
            raise RuntimeError("The provider is down.")
        async for event in super().stream(request):
            yield event


def _granted(key: str = "work-1") -> DispatchRequest:
    """Its grant keeps the start event of its run from being pruned."""

    grant = TargetedToolGrant(request_id=f"grant-{key}", tool_id="cayu:profile_tool")
    return _dispatch(key).model_copy(update={"tool_grants": (grant,)})


async def _events(store, event_type: EventType) -> list:
    records = await store.query_events(EventQuery(session_id="s1", event_type=event_type, limit=20))
    return [record.event for record in records]


@pytest.mark.parametrize("later", [False, True])
@pytest.mark.parametrize("pruned", ["nothing", "up_to_the_start", "up_to_the_end", "with_the_end"])
@pytest.mark.parametrize("start_kept", [True, False])
@pytest.mark.parametrize("fork", [False, True])
def test_a_repeat_answers_only_what_is_proven(
    tmp_path, fork: bool, start_kept: bool, pruned: str, later: bool
) -> None:
    if later and pruned == "with_the_end" and not start_kept and not fork:
        pytest.skip("Such a session has no events left and can't be resumed.")

    async def scenario() -> None:
        store = _sqlite(tmp_path / "sessions.db")
        provider = _Down(_says("a"), _says("b"), requests={2} if fork else {1, 2})
        app = _app(store, provider, targeted=True)
        if fork:
            await collect_events(app, _run().model_copy(update={"session_id": "s0"}))
            request = ForkSessionRequest(source_session_id="s0", session_id="s1")
            async for _ in app.fork_session(request):
                pass
        else:
            await collect_events(app, _run())
        send = _granted if start_kept else _dispatch
        assert (await app.dispatch(send())).status is DispatchStatus.FAILED
        end = (await _events(store, EventType.SESSION_FAILED))[-1]
        if pruned == "up_to_the_start":
            start = (await _events(store, EventType.INTERACTION_STARTED))[-1]
            assert await store.prune_events(before=start.timestamp)
        elif pruned == "up_to_the_end":
            assert await store.prune_events(before=end.timestamp)
        elif pruned == "with_the_end":
            assert await store.prune_events(before=datetime.now(UTC))
        if later:
            assert (await app.dispatch(_dispatch("later"))).status is DispatchStatus.COMPLETED
        starts = [event.id for event in await _events(store, EventType.INTERACTION_STARTED)]
        ends = [event.id for event in await _events(store, EventType.SESSION_FAILED)]
        assert (end.id in ends) == (pruned != "with_the_end")
        asked = provider.asked

        with pytest.raises(DispatchAlreadyStarted) as refused:
            await collect_dispatch_events(app, send())
        before_the_run = pruned in ("nothing", "up_to_the_start")
        chosen = [name for name in starts if name.startswith(KEYED_RESUME_EVENT_ID_PREFIX)]
        assert len(chosen) == later + (start_kept or before_the_run)
        expected = DispatchStatus.FAILED if before_the_run else None
        assert refused.value.status is expected
        if expected is None:
            with pytest.raises(DispatchAlreadyStarted):
                await app.dispatch(send())
        else:
            assert (await app.dispatch(send())).status is expected
        assert provider.asked == asked
        await store.close()

    asyncio.run(scenario())


class _DownSink(EventSink):
    down = True

    async def emit(self, event) -> None:
        if self.down and event.type == EventType.SESSION_EXECUTION_PROFILE_DECIDED:
            raise RuntimeError("The sink is down.")


def test_what_a_sink_took_changes_no_answer(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(_event_writer, "_PERSISTED_SIDE_EFFECT_RETRY_DELAY_SECONDS", 0.0)

    async def scenario() -> None:
        store, sink = _sqlite(tmp_path / "sessions.db"), _DownSink()
        provider = _Down(_says("later"), requests={1, 2})
        app = _app(store, provider, sinks=[sink], targeted=True)
        await collect_events(app, _run())
        assert (await app.dispatch(_granted())).status is DispatchStatus.FAILED
        await store.prune_events(before=datetime.now(UTC))
        kept = await _events(store, EventType.SESSION_EXECUTION_PROFILE_DECIDED)
        assert kept
        assert not await _events(store, EventType.SESSION_FAILED)
        await app.dispatch(_dispatch("later"))

        async def is_unknown() -> None:
            with pytest.raises(DispatchAlreadyStarted) as refused:
                await app.dispatch(_granted())
            assert refused.value.status is None

        await is_unknown()
        sink.down = False
        await app.recover_persisted_event_side_effects()
        delivery = await store.get_persisted_event_side_effect_delivery(
            session_id="s1", event_id=kept[-1].id
        )
        assert delivery.status is PersistedEventSideEffectStatus.DELIVERED
        await is_unknown()
        await store.close()

    asyncio.run(scenario())


def test_a_sink_that_is_down_hides_no_status() -> None:
    async def scenario() -> None:
        provider = FakeProvider([_says("start"), _says("work")])
        app = _app(InMemorySessionStore(), provider, sinks=[_DownSink()])
        await collect_events(app, _run())
        for _ in range(2):
            assert (await app.dispatch(_dispatch())).status is DispatchStatus.COMPLETED
        assert len(provider.requests) == 2

    asyncio.run(scenario())


class _Exits(FakeProvider):
    async def stream(self, request):
        if self.requests:
            os._exit(9)
        async for event in super().stream(request):
            yield event


async def _dispatch_and_exit(path: str) -> None:
    app = _app(_sqlite(path), _Exits([_says("start")]), targeted=True)
    await collect_events(app, _run())
    await app.dispatch(_granted())


@pytest.mark.parametrize("pruned", [False, True])
@pytest.mark.parametrize("alive", [False, True])
def test_a_run_without_an_end_is_reported_running(tmp_path, alive: bool, pruned: bool) -> None:
    path = tmp_path / "sessions.db"
    if not alive:
        script = (
            "import asyncio,sys; from tests.runtime.test_inline_dispatch_once import "
            "_dispatch_and_exit as run; asyncio.run(run(sys.argv[1]))"
        )
        died = subprocess.run(
            [sys.executable, "-c", script, str(path)], capture_output=True, text=True, timeout=100
        )
        assert died.returncode == 9, died.stderr

    async def scenario() -> None:
        store = _sqlite(path)
        provider = GatedProvider([_says("start"), _says("work")], hold=1)
        app = _app(store, provider, targeted=True)
        if alive:
            await collect_events(app, _run())
            running = asyncio.create_task(app.dispatch(_granted()))
            await asyncio.wait_for(provider.holding.wait(), 30)
        if pruned:
            await store.prune_events(before=datetime.now(UTC))
        again = await app.dispatch(_granted())
        assert again.status is DispatchStatus.RUNNING
        assert again.metadata["already_started"] is True
        if alive:
            provider.release.set()
            assert (await running).status is DispatchStatus.COMPLETED
        await store.close()

    asyncio.run(scenario())


def test_a_run_that_failed_before_it_began_stays_failed() -> None:
    async def scenario() -> None:
        provider = FakeProvider([_says("start"), _says("work")])
        store = InMemorySessionStore()
        app = _app(store, provider)
        await collect_events(app, _run())

        async def fails(**_):
            raise OSError("The tools are gone.")
            yield

        app._tool_round_executor.emit_mcp_manifest_checks = fails
        assert (await app.dispatch(_dispatch())).status is DispatchStatus.FAILED
        assert not await _events(store, EventType.SESSION_RESUMED)
        assert (await app.dispatch(_dispatch())).status is DispatchStatus.FAILED
        assert len(provider.requests) == 1

    asyncio.run(scenario())


def test_a_session_created_between_two_looks_is_refused(monkeypatch) -> None:
    async def scenario() -> None:
        provider = FakeProvider([_says("start"), _says("work")])
        store = InMemorySessionStore()
        app = _app(store, provider)
        await collect_events(app, _run())

        async def not_yet(session_id):
            monkeypatch.setattr(app, "session_store", store)

        resolve = app._resolve_public_session_authority

        async def resolve_too_early(session_id):
            resolved = await resolve(session_id)
            monkeypatch.setattr(app, "session_store", SimpleNamespace(load=not_yet))
            return resolved

        monkeypatch.setattr(app, "_resolve_public_session_authority", resolve_too_early)
        with pytest.raises(KeyError, match="Session not found: s1"):
            await collect_dispatch_events(app, _dispatch())
        monkeypatch.undo()
        assert len(provider.requests) == 1
        assert "already_started" not in (await app.dispatch(_dispatch())).metadata
        assert (await app.dispatch(_dispatch())).metadata["already_started"] is True
        assert len(provider.requests) == 2

    asyncio.run(scenario())


def test_an_open_turn_takes_only_a_dispatch_without_a_chosen_id() -> None:
    async def scenario() -> None:
        provider = FakeProvider([_calls_echo("call-1"), _says("done"), _says("more")])
        app = _app(_FailingTerminalToolEventStore(), provider)
        await collect_events(app, _run())
        assert "pending_tool_round" in (await app.session_store.load_checkpoint("s1") or {})
        before = await app.session_store.load_transcript("s1")
        for _ in range(2):
            with pytest.raises(RuntimeError, match="turn that the session left open"):
                await app.dispatch(_dispatch())
        assert await app.session_store.load_transcript("s1") == before
        assert len(provider.requests) == 1
        assert (await app.dispatch(_unnamed())).status is DispatchStatus.COMPLETED
        # Nothing of the refused id was kept.
        handle = await app.dispatch(_dispatch())
        assert handle.status is DispatchStatus.COMPLETED
        assert "already_started" not in handle.metadata

    asyncio.run(scenario())


def test_a_caller_overtaken_by_a_run_that_left_its_turn_open_sends_nothing(monkeypatch) -> None:
    async def scenario() -> None:
        store = _FailingTerminalToolEventStore()
        provider = FakeProvider([_says("start"), _calls_echo("call-1"), _says("again")])
        app = _app(store, provider)
        await collect_events(app, _run())
        private = app._dispatch_inline_private

        async def overtaken(request, **options):
            monkeypatch.setattr(app, "_dispatch_inline_private", private)
            assert (await app.dispatch(_dispatch())).status is DispatchStatus.FAILED
            assert "pending_tool_round" in (await store.load_checkpoint("s1") or {})
            async for event in private(request, **options):
                yield event

        monkeypatch.setattr(app, "_dispatch_inline_private", overtaken)
        handle = await app.dispatch(_dispatch())
        assert handle.status is DispatchStatus.FAILED
        assert handle.metadata["already_started"] is True
        assert len(provider.requests) == 2

    asyncio.run(scenario())


class _Refuses:
    def __call__(self, deadline):
        return self

    def require_admission(self, operation: str) -> None:
        raise RuntimeError("The session's deadline has passed.")


def test_the_id_is_looked_up_before_the_deadline(monkeypatch) -> None:
    async def scenario() -> None:
        provider = FakeProvider([_says("start"), _says("work")])
        app = _app(InMemorySessionStore(), provider)
        await collect_events(app, _run())
        first = await app.dispatch(_dispatch())
        monkeypatch.setattr(inline_dispatch, "resumed_execution_deadline", _Refuses())
        again = await app.dispatch(_dispatch())
        assert again.status is first.status is DispatchStatus.COMPLETED
        assert again.metadata["already_started"] is True
        with pytest.raises(RuntimeError, match="deadline has passed"):
            await app.dispatch(_dispatch("work-2"))

    asyncio.run(scenario())


def test_the_id_is_looked_up_again_after_a_refusal(monkeypatch) -> None:
    async def scenario() -> None:
        provider = FakeProvider([_says("start"), _says("work")])
        app = _app(InMemorySessionStore(), provider)
        await collect_events(app, _run())

        async def overtaken(*args):
            monkeypatch.undo()
            await app.dispatch(_dispatch())
            raise RuntimeError("The session's deadline has passed.")

        monkeypatch.setattr(inline_dispatch, "_checked", overtaken)
        again = await app.dispatch(_dispatch())
        assert again.status is DispatchStatus.COMPLETED
        assert again.metadata["already_started"] is True
        assert len(provider.requests) == 2

    asyncio.run(scenario())


class _LosesTheSecondCopyBack(SyncBinding):
    finalized = 0

    async def finalize(self, *args, **kwargs):
        self.finalized += 1
        if self.finalized == 2:
            raise OSError("The disk is full.")
        return await super().finalize(*args, **kwargs)


def test_a_run_whose_files_were_not_saved_stays_failed(tmp_path) -> None:
    async def scenario() -> None:
        for name in ("source", "target"):
            (tmp_path / name).mkdir()
        provider = FakeProvider([_says("start"), _says("work")])
        app = _app(InMemorySessionStore(), provider)
        app.register_environment(
            Environment(
                EnvironmentSpec(name="files"),
                workspace=LocalWorkspace(tmp_path / "source", workspace_id="source"),
                binding=_LosesTheSecondCopyBack(
                    target_workspace=LocalWorkspace(tmp_path / "target", workspace_id="target")
                ),
            ),
            default=True,
        )
        await collect_events(app, _run())
        first = await app.dispatch(_dispatch())
        closed = await app.session_store.query_events(
            EventQuery(session_id="s1", event_type=EventType.INTERACTION_COMPLETED, limit=5)
        )
        assert len(closed) == 2
        assert first.status is DispatchStatus.FAILED
        assert (await app.dispatch(_dispatch())).status is DispatchStatus.FAILED

    asyncio.run(scenario())


def test_a_later_run_does_not_change_what_an_earlier_one_came_to() -> None:
    async def scenario() -> None:
        failure = [ModelStreamEvent.error("The provider is down.")]
        provider = FakeProvider([_says("start"), failure, _says("work")])
        app = _app(InMemorySessionStore(), provider)
        await collect_events(app, _run())
        assert (await app.dispatch(_dispatch())).status is DispatchStatus.FAILED
        assert (await app.dispatch(_dispatch("work-2"))).status is DispatchStatus.COMPLETED
        assert (await app.dispatch(_dispatch())).status is DispatchStatus.FAILED
        assert (await app.dispatch(_dispatch("work-2"))).status is DispatchStatus.COMPLETED

    asyncio.run(scenario())
