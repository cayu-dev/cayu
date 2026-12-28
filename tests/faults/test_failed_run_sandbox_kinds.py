"""What becomes of each kind of sandbox when a failed run is lost before its finalization ends.

The run's event loop stops for good at a chosen point, as in a frozen or killed worker: no
heartbeat, no lease renewal, no cleanup. The provider that holds the sandbox lives on.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import SecretStr
from tests.core.test_human_review import identity
from tests.egress import test_sandbox_coding as egress
from tests.egress.test_aws_lambda_microvm_recoverable_allocation import _skip_guest_preflight
from tests.environments.test_aws_lambda_microvm_factory import (
    LambdaWorld,
    _fast_client_token_retries,
)
from tests.runners.lambda_microvm_harness import ClientTokenLambdaModel

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.environments import EnvironmentFactory, EnvironmentSpec, bindings
from cayu.evals import ScriptedModelProvider
from cayu.observability.events import EventSink
from cayu.providers import ModelStreamEvent
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.sandbox_broker import BrokeredSandboxCodingEnvironmentFactory
from cayu.sessions import EventQuery, SessionExecutionConfig
from cayu.storage import SQLiteSessionStore
from cayu.testing.sandbox_broker import FakeSandboxBroker
from cayu.workspaces import LocalWorkspace

__all__ = ["_fast_client_token_retries", "_skip_guest_preflight"]
SESSION = "lost"
MARKER = "pending_completion_finalization"
# The last is after everything that a finalization stores first, and before its effects.
POINTS = ["interaction.failed", "environment.binding.finalize_started", "finalizing"]


class _Write(Tool):
    spec = ToolSpec(
        name="write",
        parallel_safe=False,
        workspace_mutation=True,
        execution_profile_identity=identity("write"),
    )

    async def run(self, ctx, args):
        await ctx.workspace.write_bytes("result.txt", b"made by the run")
        return ToolResult(content="written")


class _Freeze(EventSink):
    def __init__(self, point: str | None) -> None:
        self.point, self.reached = point, asyncio.Event()

    async def emit(self, event) -> None:
        if event.type == self.point:
            await self.freeze()

    async def freeze(self, *args, **kwargs) -> None:
        self.reached.set()
        await asyncio.Event().wait()


class _World:
    """One sandbox provider, one source and one session database."""

    def __init__(self, root: Path) -> None:
        self.root, self.source = root, root / "source"
        self.source.mkdir()

    def factory(self) -> EnvironmentFactory:
        raise NotImplementedError

    def sandboxes(self) -> list[str]:
        """The state of every sandbox that was ever made."""

        raise NotImplementedError

    def app(self, sink: EventSink, batches: list) -> CayuApp:
        key = SecretStr(base64.urlsafe_b64encode(b"k" * 32).decode().rstrip("="))
        keyring = PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": key})
        app = CayuApp(
            session_store=SQLiteSessionStore(
                self.root / "sessions.db",
                public_authority_alias_codec=PublicAuthorityAliasCodec(keyring),
            ),
            event_sinks=[sink],
            enable_logging=False,
            public_authority_alias_keyring=keyring,
            session_execution=SessionExecutionConfig(
                lease_seconds=2, heartbeat_interval_seconds=0.3
            ),
        )
        app.register_provider(ScriptedModelProvider(batches), default=True)
        spec = EnvironmentSpec(name="box", execution_profile_identity=identity("box"))
        app.register_environment_factory(spec, self.factory(), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"), tools=[_Write()])
        return app


class _Broker(_World):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.broker = FakeSandboxBroker(root / "cloud")

    def factory(self) -> EnvironmentFactory:
        return BrokeredSandboxCodingEnvironmentFactory(
            broker=self.broker.client(),
            source_workspace=LocalWorkspace(self.source, workspace_id="project"),
            egress="public_web",
            sync_back="always",
        )

    def sandboxes(self) -> list[str]:
        return [sandbox.status for sandbox in self.broker.sandboxes.values()]


class _MicroVM(_World):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.world = LambdaWorld(root)
        self.model = self.world.model

    def factory(self) -> EnvironmentFactory:
        return self.world.factory()

    def sandboxes(self) -> list[str]:
        return [
            self.model.get_microvm(microvmIdentifier=made)["state"]
            for made in self.model.created_ids()
        ]


class _Egress(_MicroVM):
    """A cloud sandbox behind managed egress, which copies from a source and back."""

    reconnects = True

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.model = ClientTokenLambdaModel()

    def factory(self) -> EnvironmentFactory:
        adapter = egress._adapter(self.model, self.world.disk)
        adapter.supports_reconnect = self.reconnects
        return egress._factory(self.source, self.world.disk, adapter=adapter, sync_back="always")


class _EgressWithoutReconnect(_Egress):
    reconnects = False


# A lost process does nothing more. Were its run collected as garbage, its cleanup would start
# in the event loop of whichever test runs then, on a database that is already closed.
_LOST: list[asyncio.Task[None]] = []


def _lose(world: _World, point: str) -> None:
    async def run() -> asyncio.Task[None]:
        sink = _Freeze(point)
        app = world.app(
            sink,
            [
                [
                    ModelStreamEvent.tool_call(id="write", name="write", arguments={}),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.error("deliberate provider failure"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ],
        )
        request = RunRequest(
            agent_name="agent", session_id=SESSION, messages=[Message.text("user", "write")]
        )

        async def consume() -> None:
            async for _ in app.run(request):
                pass

        running = asyncio.ensure_future(consume())
        if point == "finalizing":
            app._environment_lifecycle._finalize_binding_with_disposal_checkpoint = sink.freeze
        reached = asyncio.ensure_future(sink.reached.wait())
        await asyncio.wait({running, reached}, return_when=asyncio.FIRST_COMPLETED, timeout=60)
        assert sink.reached.is_set() and not running.done(), running
        return running

    held = set(bindings._SYNC_RESOURCE_OWNERS)
    loop = asyncio.new_event_loop()
    _LOST.append(loop.run_until_complete(run()))
    # The next process knows nothing of what this one had reserved.
    for resource in set(bindings._SYNC_RESOURCE_OWNERS) - held:
        bindings._SYNC_RESOURCE_OWNERS.pop(resource)


@pytest.mark.parametrize("point", POINTS)
@pytest.mark.parametrize(
    ("kind", "marked", "left"),
    [
        (_Broker, False, "ready"),
        (_MicroVM, True, "TERMINATED"),
        (_Egress, True, "TERMINATED"),
        (_EgressWithoutReconnect, False, "RUNNING"),
    ],
)
def test_two_sweeps_end_a_lost_failed_run_once(
    tmp_path, kind: Callable[[Path], _World], marked: bool, left: str, point: str
) -> None:
    world = kind(tmp_path)
    _lose(world, point)
    assert len(world.sandboxes()) == 1

    async def recover() -> None:
        app = world.app(_Freeze(None), [])
        store = app.session_store
        assert (MARKER in (await store.load_checkpoint(SESSION) or {})) is marked
        await asyncio.sleep(2.2)  # The lost worker's lease.
        for _ in range(2):
            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            session = await store.load(SESSION)
            assert session is not None and session.status.value == "failed"
            assert MARKER not in (await store.load_checkpoint(SESSION) or {})
            ends = await store.query_events(
                EventQuery(session_id=SESSION, event_types=(EventType.SESSION_FAILED,))
            )
            assert len(ends) == 1
            # Nothing new was allocated.
            assert world.sandboxes() == [left]
        await store.close()

    asyncio.run(recover())
    assert (world.source / "result.txt").exists() is (kind is _Egress)
