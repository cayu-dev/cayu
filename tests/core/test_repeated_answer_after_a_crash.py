"""An answer sent again after its process died: each call of the round runs once."""

from __future__ import annotations

import asyncio
import contextlib
import itertools

import pytest
from tests.core.session_store_conformance.support import _public_authority_alias_codec
from tests.core.test_finish_tool_approval import _Factory, _identity

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.environments.base import EnvironmentSpec
from cayu.providers.base import ModelProvider, ModelStreamEvent
from cayu.runtime._abandoned_session_recovery import _abandoned_execution
from cayu.sessions import IncompleteSessionRecoveryRequest, PendingActionQuery
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import Tool, ToolResult, ToolSpec
from cayu.tools.user_input import UserInputTool

SESSION = "asks"
WRITES = (
    "apply_invocation_lifecycle_command",
    "publish_session_operation",
    "transform_checkpoint",
    "transform_checkpoint_with_store_time",
    "append_event",
    "append_events",
)


class _Died(Exception):
    pass


class _Provider(ModelProvider):
    name = "scripted"

    @property
    def execution_profile_identity(self):
        return _identity("provider")

    async def stream(self, request):
        if any(message.role == "tool" for message in request.messages):
            yield ModelStreamEvent.text_delta("Done.")
        else:
            yield ModelStreamEvent.tool_call(id="call-1", name="first", arguments={})
            yield ModelStreamEvent.tool_call(id="ask", name="ask_user", arguments={"question": "?"})
            yield ModelStreamEvent.tool_call(id="call-2", name="second", arguments={})
        yield ModelStreamEvent.completed()


class _Counts(Tool):
    def __init__(self, name, ran):
        self.ran = ran
        self.spec = ToolSpec(
            name=name,
            description=name,
            input_schema={"type": "object", "properties": {}},
            max_terminal_payload_bytes=4096,
            execution_profile_identity=_identity(name),
        )

    async def run(self, ctx, args):
        self.ran.append(self.spec.name)
        return ToolResult(content=f"{self.spec.name} ran")


def _app(path, ran, scope):
    codec = _public_authority_alias_codec()
    store = SQLiteSessionStore(path, public_authority_alias_codec=codec)
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(_Provider(), default=True)
    app.register_environment_factory(
        EnvironmentSpec(name=scope, execution_profile_identity=_identity(scope)),
        _Factory(scope),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="asker", model="m"),
        tools=[UserInputTool(), _Counts("first", ran), _Counts("second", ran)],
    )
    return app, store


async def _answered_twice(path, writes: int, scope) -> tuple[list[str], list[str], str] | None:
    """What ran before the process died, what ran in all, and how the repeat ended."""

    ran: list[str] = []
    app, store = _app(path, ran, scope)
    run = RunRequest(agent_name="asker", session_id=SESSION, messages=[Message.text("user", "go")])
    async for _ in app.run(run):
        pass
    (action,) = (await store.query_pending_actions(PendingActionQuery(session_id=SESSION))).actions
    answer = UserInputResponse(session_id=SESSION, input_id=action.input_id, answer="yes")
    left, dead = writes, False

    def cut(write):
        async def cut_after(*args, **kwargs):
            nonlocal left, dead
            if dead:
                raise _Died
            result = await write(*args, **kwargs)
            if left == 0:
                dead = True
                await store.close()
                raise _Died
            left -= 1
            return result

        return cut_after

    for name in WRITES:
        setattr(app._runtime_session_store, name, cut(getattr(app._runtime_session_store, name)))
    with contextlib.suppress(Exception):
        async for _ in app.resolve_user_input(answer):
            pass
    if not dead:
        await app.aclose()
        return None
    before = list(ran)
    after, store = _app(path, ran, scope)
    # The lost process was this one, so its execution has to be named as abandoned.
    with _abandoned_execution(await store.load(SESSION)):
        await after.recover_incomplete_session(IncompleteSessionRecoveryRequest(session_id=SESSION))
    async for _ in after.resolve_user_input(answer):
        pass
    events = str([event.payload for event in await store.load_events(SESSION)])
    refused = "continuation_secret_scope_unavailable" in events
    ended = "refused" if refused else (await store.load(SESSION)).status.value
    await after.aclose()
    return before, ran, ended


@pytest.mark.parametrize("scope", ["static", "dynamic"])
def test_an_answer_sent_again_runs_what_never_started(tmp_path, scope) -> None:
    async def scenario():
        went_on = refused = 0
        for writes in itertools.count():
            (tmp_path / str(writes)).mkdir()
            store = tmp_path / str(writes) / "sessions.sqlite"
            ended = await _answered_twice(store, writes, scope)
            if ended is None:
                break
            before, ran, how = ended
            assert len(ran) == len(set(ran)), (writes, ran)
            went_on += before == ["first"] and ran == ["first", "second"] and how == "completed"
            refused += how == "refused"
        # Only a dynamic scope loses the secrets that the second call's output has to hide.
        assert bool(went_on) is (scope == "static")
        assert bool(refused) is (scope == "dynamic")

    asyncio.run(scenario())
