"""A crash while a continued round publishes its results loses none of them."""

from __future__ import annotations

import asyncio
import contextlib
import json
from datetime import UTC, datetime

import pytest
from tests.core._execution_profile_fixtures import rebind_test_invocation
from tests.core.session_store_conformance.support import _public_authority_alias_codec
from tests.core.test_finish_tool_approval import _Factory, _identity
from tests.core.test_repeated_answer_after_a_crash import _Counts
from tests.core.test_sleep_until import _Clock

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.environments.base import EnvironmentSpec
from cayu.observability.hooks import AfterToolCallDecision, RuntimeHook
from cayu.providers.base import ModelProvider, ModelStreamEvent
from cayu.runtime._tool_round_staging import _ToolRoundPublicationCoordinator
from cayu.sessions import IncompleteSessionRecoveryRequest, PendingActionQuery, SessionStatus
from cayu.sessions.execution import SessionExecutionConfig
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import TaskCreate, deliver_session_wake
from cayu.tasks.session_wakes import _cancel_session_wake_attempts
from cayu.tools import SleepUntilTool, ToolEffect, ToolResult, UserInputTool
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy

SESSION = "waits"
# The call each kind of round waits for, whose result is being published at the crash.
WAITS = {
    "answer": ("ask_user", {"question": "?"}),
    "wake": ("sleep_until", {"duration_seconds": 60}),
    "approval": ("pay", {}),
}


class _Died(Exception):
    pass


class _Provider(ModelProvider):
    name = "scripted"

    def __init__(self, waits):
        self.waits = waits

    @property
    def execution_profile_identity(self):
        return _identity("provider")

    async def stream(self, request):
        if any(message.role == "tool" for message in request.messages):
            yield ModelStreamEvent.text_delta("Done.")
        else:
            name, arguments = self.waits
            yield ModelStreamEvent.tool_call(id="call-1", name="first", arguments={})
            yield ModelStreamEvent.tool_call(id="waits", name=name, arguments=arguments)
            yield ModelStreamEvent.tool_call(id="call-2", name="second", arguments={})
        yield ModelStreamEvent.completed()


class _Rewrites(RuntimeHook):
    """Rewrites every result it may, and notes the event it was called for."""

    def __init__(self, called):
        self.called = called

    @property
    def execution_profile_identity(self):
        return _identity("rewrites")

    async def after_tool_call(self, context):
        self.called.append((context.tool_name, context.tool_event.id))
        return AfterToolCallDecision(
            action="modify", modified_result=ToolResult(content="rewritten")
        )


class _Host:
    """One process on the stores in ``path``."""

    def __init__(self, path, kind, scope, hook, ran, called, clock):
        self.kind = kind
        self.store = SQLiteSessionStore(
            path / "sessions.db", public_authority_alias_codec=_public_authority_alias_codec()
        )
        self.app = CayuApp(
            session_store=self.store,
            task_store=SQLiteTaskStore(path / "tasks.db", clock=clock),
            clock=clock,
            enable_logging=False,
        )
        self.app.register_provider(_Provider(WAITS[kind]), default=True)
        self.app.register_environment_factory(
            EnvironmentSpec(name=scope, execution_profile_identity=_identity(scope)),
            _Factory(scope),
            default=True,
        )
        self.app.register_agent(
            AgentSpec(name="worker", model="m"),
            tools=[
                UserInputTool(),
                SleepUntilTool(),
                *(_Counts(name, ran) for name in ("first", "pay", "second")),
            ],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["pay"]),
            runtime_hooks=[_Rewrites(called)] if hook else [],
        )

    async def continuation(self):
        """What a person or the timer sends; a repeat sends the same."""

        if self.kind == "wake":
            checkpoint = await self.store.load_checkpoint(SESSION)
            return checkpoint["pending_wake"]["continuation"]["input_id"]
        (action,) = (
            await self.store.query_pending_actions(PendingActionQuery(session_id=SESSION))
        ).actions
        if self.kind == "answer":
            return UserInputResponse(session_id=SESSION, input_id=action.input_id, answer="yes")
        return ToolApprovalRequest(
            session_id=SESSION,
            approval_id=action.approval_id,
            tool_round_id=action.round_id,
            tool_call_id=action.tool_call_id,
            decision=ToolApprovalDecision.APPROVE,
        )

    async def send(self, continuation) -> None:
        if self.kind == "wake":
            await deliver_session_wake(self.app, session_id=SESSION, wake_id=continuation)
            return
        send = (
            self.app.resolve_user_input if self.kind == "answer" else self.app.resolve_tool_approval
        )
        async for _ in send(continuation):
            pass

    async def results(self) -> dict[str, ToolResult]:
        return {
            part.tool_name: part
            for message in await self.store.load_transcript(SESSION)
            for part in message.content
            if getattr(part, "type", None) == "tool_result"
        }


async def _continued(path, monkeypatch, kind, *, crash, scope="static", hook=False):
    """What ran, what the hook was called for, and the results the model got."""

    path.mkdir()
    ran, called = [], []
    clock = _Clock(datetime.now(UTC))
    host = _Host(path, kind, scope, hook, ran, called, clock)
    request = RunRequest(
        agent_name="worker", session_id=SESSION, messages=[Message.text("user", "go")]
    )
    async for _ in host.app.run(request):
        pass
    assert ran == []
    continuation = await host.continuation()
    clock.advance(61)
    if crash:
        waited, dead = WAITS[kind][0], []

        async def dies(self, event, **kwargs):
            if dead or event.tool_name == waited:
                dead.append(event.tool_name)
                await host.store.close()
                raise _Died
            return await complete(self, event, **kwargs)

        complete = _ToolRoundPublicationCoordinator.complete_terminal_hooks
        with monkeypatch.context() as patched, contextlib.suppress(Exception):
            patched.setattr(_ToolRoundPublicationCoordinator, "complete_terminal_hooks", dies)
            await host.send(continuation)
        assert dead, "the process was meant to die between the two writes"
        host = _Host(path, kind, scope, hook, ran, called, clock)
        await rebind_test_invocation(host.store, SESSION)
        await host.app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=SESSION)
        )
        if kind == "wake":
            await _cancel_session_wake_attempts(host.app, continuation)
    await host.send(continuation)
    session = await host.store.load(SESSION)
    assert session is not None and session.status is SessionStatus.COMPLETED
    results = await host.results()
    await host.app.aclose()
    return ran, called, results


@pytest.mark.parametrize("hook", [False, True])
@pytest.mark.parametrize("kind", list(WAITS))
def test_a_repeat_gives_the_model_what_it_would_have_got(
    tmp_path, monkeypatch, kind: str, hook: bool
) -> None:
    async def scenario() -> None:
        ran, called, expected = await _continued(
            tmp_path / "live", monkeypatch, kind, crash=False, hook=hook
        )
        again, called_again, results = await _continued(
            tmp_path / "crash", monkeypatch, kind, crash=True, hook=hook
        )
        assert sorted(again) == sorted(ran) == sorted({"first", "second", *ran})

        def told(parts):
            # Each session's timer has its own id and times.
            return {
                name: (
                    json.loads(part.content)["status"] if name == "sleep_until" else part.content,
                    part.is_error,
                )
                for name, part in parts.items()
            }

        assert told(results) == told(expected)
        assert not any(part.is_error for part in results.values())
        waited = WAITS[kind][0]
        if not hook:
            assert called == called_again == []
            return
        assert expected["first"].content == "rewritten"
        # The hook only sees a person's answer. It can't change what they said.
        assert (expected[waited].content == "rewritten") is (kind == "approval")
        assert [name for name, _ in called] == ["first", waited, "second"]
        # It is called again for the result the crash cut off, with the same event id.
        assert [name for name, _ in called_again] == ["first", waited, waited, "second"]
        assert called_again[1] == called_again[2]

    asyncio.run(scenario())


class _Asks(ModelProvider):
    """Asks for the same tool twice, with the same arguments."""

    name = "scripted"
    execution_profile_identity = _identity("asks")

    async def stream(self, request):
        if any(message.role == "tool" for message in request.messages):
            yield ModelStreamEvent.text_delta("Done.")
        else:
            for call_id in ("call-1", "call-2"):
                yield ModelStreamEvent.tool_call(id=call_id, name="pay", arguments={})
        yield ModelStreamEvent.completed()


class _CreatesTasks(RuntimeHook):
    """Creates one task per call, keyed as the docs say, and dies after the first."""

    execution_profile_identity = _identity("creates-tasks")

    def __init__(self, called, store=None):
        self.called, self.dies_on = called, store

    async def after_tool_call(self, context):
        key = context.tool_event.payload["idempotency_key"]
        self.called.append((context.tool_event.payload["tool_call_id"], key, context.tool_event.id))
        with contextlib.suppress(ValueError):
            await context.create_task(TaskCreate(task_id=f"{key}:audit", type="audit"))
        if self.dies_on is not None:
            await self.dies_on.close()
            raise _Died


@pytest.mark.parametrize("effect", list(ToolEffect))
def test_the_key_of_a_call_is_the_same_when_its_hook_is_called_again(tmp_path, effect) -> None:
    async def scenario() -> None:
        ran, called = [], []
        tasks = SQLiteTaskStore(tmp_path / "tasks.db")

        def host(dies: bool):
            store = SQLiteSessionStore(
                tmp_path / "sessions.db",
                public_authority_alias_codec=_public_authority_alias_codec(),
            )
            app = CayuApp(
                session_store=store,
                task_store=tasks,
                enable_logging=False,
                session_execution=SessionExecutionConfig(
                    heartbeat_interval_seconds=0.05, lease_seconds=1.5
                ),
            )
            tool = _Counts("pay", ran)
            tool.spec = tool.spec.model_copy(update={"effect": effect, "parallel_safe": False})
            app.register_provider(_Asks(), default=True)
            app.register_agent(
                AgentSpec(name="worker", model="m"),
                tools=[tool],
                runtime_hooks=[_CreatesTasks(called, store if dies else None)],
            )
            return app

        with contextlib.suppress(Exception):
            async for _ in host(dies=True).run(
                RunRequest(
                    agent_name="worker", session_id=SESSION, messages=[Message.text("user", "go")]
                )
            ):
                pass
        [(first, key, event_id)] = called
        before = len(ran)
        await asyncio.sleep(2)  # The dead process's lease ends.
        app = host(dies=False)
        async for _ in app.resume(
            ResumeRequest(session_id=SESSION, messages=[Message.text("user", "Go on")])
        ):
            pass

        [again] = [call for call in called[1:] if call[0] == first]
        assert again[1] == key
        # An external call's result was stored first. The others get a new one.
        external = effect is ToolEffect.EXTERNAL
        assert (again[2] == event_id) is external
        assert external or len(ran) > before
        assert {call for call, _, _ in called} == {"call-1", "call-2"}
        assert len({key for _, key, _ in called}) == 2
        assert len(await tasks.list_tasks()) == 2
        await app.aclose()

    asyncio.run(scenario())


def test_a_dynamic_secret_scope_still_withholds_the_result(tmp_path, monkeypatch) -> None:
    async def scenario() -> None:
        ran, _, results = await _continued(
            tmp_path / "crash", monkeypatch, "answer", crash=True, scope="dynamic"
        )
        assert sorted(ran) == ["first", "second"]
        assert results["ask_user"].is_error
        assert results["ask_user"].structured["reason"] == "recovery_hook_secret_scope_unavailable"

    asyncio.run(scenario())
