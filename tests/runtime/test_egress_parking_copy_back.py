"""What a session's edits do when its sandbox is parked for egress adoption."""

from __future__ import annotations

import asyncio
import contextvars
from pathlib import Path

import pytest
from tests.core.test_execution_profiles import (
    RecordingExecutionProfilePolicy,
    _adoption_handoff_factory,
    _AdoptionHandoffAdapter,
    _collect,
    _completed_provider,
    _OwnedEnvironmentAdoptionHandler,
)

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.approvals import ResolutionActor, ResolutionActorSource
from cayu.environments import EnvironmentSpec
from cayu.environments.bindings import SyncBinding
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
from cayu.sessions import InMemorySessionStore, InterruptSessionRequest, ResumeRequest
from cayu.sessions.messaging import EnqueueSessionMessageRequest, SessionMessageDeliveryMode
from cayu.sessions.records import SessionStatus
from cayu.workspaces import LocalWorkspace

_SESSION = "parked-copy-back"


class _Setup:
    """One application whose sandbox workspace is a second local directory."""

    def __init__(self, root: Path, *, sync_back: str) -> None:
        self.source = root / "source"
        self.target = root / "target"
        self.source.mkdir()
        self.target.mkdir()
        self.source_workspace = LocalWorkspace(self.source, workspace_id="source")
        self.sync_back = sync_back
        self.adapter = _AdoptionHandoffAdapter()
        self.factories = {generation: self._factory(generation) for generation in (1, 2)}
        self.handler = _OwnedEnvironmentAdoptionHandler(target_factory=self.factories[2])
        self.store = InMemorySessionStore()

    def _factory(self, generation: int):
        return _adoption_handoff_factory(
            adapter=self.adapter,
            generation=generation,
            allow_post=generation > 1,
            inner_binding=SyncBinding(
                target_workspace=LocalWorkspace(self.target, workspace_id="target"),
                sync_back=self.sync_back,
            ),
            workspace_factory=lambda runner: self.source_workspace,
        )

    def app(self, generation: int, *, on_model_call) -> CayuApp:
        provider = _completed_provider()
        stream = provider.stream

        def observed_stream(*args, **kwargs):
            on_model_call()
            return stream(*args, **kwargs)

        provider.stream = observed_stream
        app = CayuApp(
            session_store=self.store,
            egress_authority_adoption_handler=self.handler,
            execution_profile_policy=RecordingExecutionProfilePolicy(
                ExecutionProfilePolicyResult(
                    action=ExecutionProfilePolicyAction.ADOPT,
                    reason="Authorize the next generation.",
                    authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
                )
            ),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_environment_factory(
            EnvironmentSpec(name="egress"), self.factories[generation], default=True
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        return app

    def edit(self) -> None:
        (self.target / "edit.txt").write_text("edited")


async def _run(app: CayuApp) -> list[Event]:
    return await _collect(
        app.run(
            RunRequest(
                agent_name="assistant",
                session_id=_SESSION,
                messages=[Message.text("user", "edit")],
            )
        )
    )


def _finalized(events: list[Event]) -> Event:
    return next(
        event for event in events if event.type == EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED
    )


@pytest.mark.parametrize("sync_back", ["always", "on_success", "never"])
def test_completed_session_copies_back_before_parking(tmp_path: Path, sync_back: str) -> None:
    async def exercise() -> None:
        setup = _Setup(tmp_path, sync_back=sync_back)
        app = setup.app(1, on_model_call=setup.edit)
        try:
            events = await _run(app)
            assert events[-1].type == EventType.SESSION_COMPLETED
            payload = _finalized(events).payload
            assert payload["outcome"] == "completed"
            assert payload["factory_allocation_action"] == "park"
            assert "cayu_egress_authority_parked" not in str(payload)
            assert (setup.source / "edit.txt").exists() is (sync_back != "never")
        finally:
            assert await app.drain_environment_cleanups(timeout_s=5.0)

    asyncio.run(exercise())


@pytest.mark.parametrize("queued", [False, True])
def test_stop_after_the_turn_copies_back_before_parking(
    tmp_path: Path, monkeypatch, queued: bool
) -> None:
    """The stop is stored between the end of the turn and the start of its copy-back."""

    async def exercise() -> None:
        setup = _Setup(tmp_path, sync_back="on_success")
        app = setup.app(1, on_model_call=setup.edit)
        finalize = EnvironmentLifecycle.finalize_terminal_event
        deliver = InMemorySessionStore.deliver_queued_session_messages
        stops: list[asyncio.Task] = []

        async def stop() -> None:
            if stops:
                return
            # An operator's stop comes from outside the run and never holds its run fence.
            stops.append(
                asyncio.get_running_loop().create_task(
                    _collect(app.interrupt_session(InterruptSessionRequest(session_id=_SESSION))),
                    context=contextvars.Context(),
                )
            )
            async with asyncio.timeout(30):
                while (await setup.store.load(_SESSION)).status is SessionStatus.RUNNING:
                    await asyncio.sleep(0.01)

        async def stop_before_finalizing(self, **kwargs):
            await stop()
            return await finalize(self, **kwargs)

        async def stop_before_delivery(self, *args, **kwargs):
            kinds = {event.type for event in await self.load_events(_SESSION)}
            if EventType.INTERACTION_COMPLETED in kinds:
                await stop()
                return await deliver(self, *args, **kwargs)
            delivered = await deliver(self, *args, **kwargs)
            if EventType.SESSION_MESSAGE_QUEUED not in kinds:
                await app.enqueue_session_message(
                    EnqueueSessionMessageRequest(
                        session_id=_SESSION,
                        idempotency_key="behind-the-turn",
                        content="Read this in your next turn.",
                        delivery_mode=SessionMessageDeliveryMode.ON_IDLE,
                    )
                )
            return delivered

        if queued:
            monkeypatch.setattr(
                InMemorySessionStore, "deliver_queued_session_messages", stop_before_delivery
            )
        else:
            monkeypatch.setattr(
                EnvironmentLifecycle, "finalize_terminal_event", stop_before_finalizing
            )
        try:
            await _run(app)
            await asyncio.gather(*stops)
            assert stops
            assert (await setup.store.load(_SESSION)).status is SessionStatus.INTERRUPTED
            events = await setup.store.load_events(_SESSION)
            [payload] = [
                event.payload
                for event in events
                if event.type == EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED
            ]
            assert payload["outcome"] == "completed"
            assert payload["terminal_outcome"] == "interrupted"
            assert payload["factory_allocation_action"] == "park"
            assert (setup.source / "edit.txt").read_text() == "edited"
        finally:
            assert await app.drain_environment_cleanups(timeout_s=5.0)

    asyncio.run(exercise())


@pytest.mark.parametrize("sync_back", ["always", "on_success"])
def test_failed_session_keeps_its_copy_back_policy(tmp_path: Path, sync_back: str) -> None:
    async def exercise() -> None:
        setup = _Setup(tmp_path, sync_back=sync_back)

        def edit_and_fail() -> None:
            setup.edit()
            raise RuntimeError("model unavailable")

        app = setup.app(1, on_model_call=edit_and_fail)
        try:
            events = await _run(app)
            assert events[-1].type == EventType.SESSION_FAILED
            assert _finalized(events).payload["factory_allocation_action"] == "park"
            assert (setup.source / "edit.txt").exists() is (sync_back == "always")
        finally:
            assert await app.drain_environment_cleanups(timeout_s=5.0)

    asyncio.run(exercise())


def test_adopting_turn_sees_the_edits_of_the_completed_one(tmp_path: Path) -> None:
    async def exercise() -> None:
        setup = _Setup(tmp_path, sync_back="on_success")
        await _run(setup.app(1, on_model_call=setup.edit))
        seen: list[str] = []
        app = setup.app(
            2, on_model_call=lambda: seen.append((setup.target / "edit.txt").read_text())
        )
        try:
            events = await _collect(
                app.resume(
                    ResumeRequest(
                        session_id=_SESSION,
                        messages=[Message.text("user", "continue")],
                        profile_adoption=ExecutionProfileAdoptionIntent(
                            idempotency_key="parked-copy-back",
                            reason="Adopt the next generation.",
                            requested_by=ResolutionActor(
                                subject="deployment-controller",
                                source=ResolutionActorSource.SYSTEM,
                            ),
                        ),
                    )
                )
            )
            assert events[-1].type == EventType.SESSION_COMPLETED
            assert setup.adapter.create_calls == 1
            assert setup.adapter.cutover_calls == 1
            assert seen == ["edited"]
            assert (setup.source / "edit.txt").read_text() == "edited"
        finally:
            assert await app.drain_environment_cleanups(timeout_s=5.0)

    asyncio.run(exercise())


def test_failed_copy_back_keeps_the_edits_for_a_retry(tmp_path: Path) -> None:
    class RefusesFirstWrite(LocalWorkspace):
        refused = False

        async def write_bytes(self, *args, **kwargs):
            if not self.refused:
                self.refused = True
                raise OSError("source unavailable")
            return await super().write_bytes(*args, **kwargs)

    async def exercise() -> None:
        setup = _Setup(tmp_path, sync_back="on_success")
        source = RefusesFirstWrite(setup.source, workspace_id="source")
        setup.source_workspace = source
        app = setup.app(1, on_model_call=setup.edit)
        events = await _run(app)
        assert source.refused
        assert EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED in {event.type for event in events}
        assert (setup.target / "edit.txt").exists()
        assert not (setup.source / "edit.txt").exists()
        assert await app.drain_environment_cleanups(timeout_s=5.0)
        assert (setup.source / "edit.txt").read_text() == "edited"

    asyncio.run(exercise())
