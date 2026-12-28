"""A result that an ``after_tool_call`` hook replaced still proves the delivery it belongs to.

The effect record keeps the digest of what the tool did, and the event says what the model was
told. The event names the digest of the result that was replaced, which joins the two.
"""

from __future__ import annotations

import asyncio
import contextlib
from hashlib import sha256
from unittest.mock import patch

import pytest
from tests.core._execution_profile_fixtures import rebind_test_invocation
from tests.core.session_store_conformance.support import _public_authority_alias_codec
from tests.core.test_answered_delivery import _PIN, _app, _Clock, _completion, _Owner, _Record
from tests.core.test_finish_tool_approval import _identity

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu._validation import canonical_durable_json_bytes
from cayu.observability.hooks import AfterToolCallDecision, RuntimeHook
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime import _answered_delivery
from cayu.runtime._event_projection import project_persisted_runtime_event
from cayu.runtime._first_delivery import _deliver_first_text_run
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.runtime._tool_round_staging import _ToolRoundPublicationCoordinator
from cayu.runtime.evidence import RuntimeEvidenceRequest, runtime_evidence
from cayu.sessions import IncompleteSessionRecoveryRequest, SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import ToolEffect, ToolResult
from cayu.vaults import SecretRedactor

LINK = "hook_replaced_result_digest"
_ENDED = {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}


def _digest(result: dict) -> str:
    return sha256(canonical_durable_json_bytes(result, "effect_terminal_result")).hexdigest()


def _tool(effect: ToolEffect, ends: str, ran: list | None = None) -> _Record:
    class Write(_Record):
        spec = _Record.spec.model_copy(
            update={
                "name": "write",
                "effect": effect,
                "parallel_safe": effect is ToolEffect.NONE,
                "execution_profile_identity": _identity("write"),
            }
        )

        async def run(self, ctx, args):
            if ran is not None:
                ran.append(1)
            if ends == "raises":
                raise RuntimeError("boom")
            return ToolResult(content="from the tool", is_error=ends == "error")

    return Write()


class _Replaces(RuntimeHook):
    execution_profile_identity = _identity("replaces")

    def __init__(self, *, flag: bool) -> None:
        self.flag = flag

    async def after_tool_call(self, context):
        is_error = context.result.is_error is not self.flag
        return AfterToolCallDecision(
            action="modify",
            modified_result=ToolResult(content="from the hook", is_error=is_error),
        )


class _Asks(ModelProvider):
    name = "scripted"
    execution_profile_identity = _identity("asks")

    async def stream(self, request):
        if any(message.role == "tool" for message in request.messages):
            yield ModelStreamEvent.text_delta("done")
        else:
            yield ModelStreamEvent.tool_call(id="call-1", name="write", arguments={})
        yield ModelStreamEvent.completed()


async def _ended(store):
    [event] = [event for event in await store.load_events("sample") if event.type in _ENDED]
    return event


async def _settled(store, event):
    return await ToolEffectStateOwner(store).resolve_call(
        await store.load("sample"),
        tool_round_id=event.payload["tool_round_id"],
        tool_call_id=event.payload["tool_call_id"],
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("flag", [False, True], ids=["text", "flag"])
@pytest.mark.parametrize(
    ("effect", "ends"),
    [
        *((effect, ends) for effect in ToolEffect for ends in ("success", "error")),
        # The outcome of any other tool that raised is unknown, and its hook only observes.
        (ToolEffect.NONE, "raises"),
    ],
)
def test_a_replaced_result_proves_its_delivery_only_with_its_link(
    effect, ends, flag, backend, tmp_path
):
    async def scenario():
        owner = _Owner()
        async with _app(
            ["write"],
            _Clock(),
            tmp_path if backend == "sqlite" else None,
            hooks=[_Replaces(flag=flag)],
            write=_tool(effect, ends),
        ) as app:
            store = app._runtime_session_store
            await _deliver_first_text_run(app, owner, pin=_PIN)
            event = await _ended(store)
            is_error = (ends != "success") is not flag
            assert event.payload["result"]["content"] == "from the hook"
            assert (event.type is EventType.TOOL_CALL_FAILED) is is_error
            assert await _completion(app, owner) is not None

            settled = await _settled(store, event)
            assert (settled is not None) is (effect is ToolEffect.EXTERNAL)
            if settled is not None:
                assert settled.state == ("completed" if ends == "success" else "failed")
                assert settled.terminal.event_id == event.id
                assert settled.terminal.result_digest == event.payload[LINK]
                assert settled.terminal.result_digest != _digest(event.payload["result"])

            # What a reader of events or evidence sees is what the model was told.
            public = project_persisted_runtime_event(event, sequence=1, redactor=SecretRedactor())
            assert public.type is event.type and LINK not in public.payload
            evidence = await runtime_evidence(
                app,
                RuntimeEvidenceRequest(root_session_id="sample", max_sessions=1, max_events=100),
            )
            [call] = evidence.sessions[0].tool_calls
            assert call.status == ("failed" if is_error else "completed")

            async def proved(link: str | None) -> bool:
                with patch.object(_answered_delivery, "_replaced_result_digest", return_value=link):
                    return await _completion(app, owner) is not None

            # An external call's record names its own result, and a failure that the runtime
            # recorded isn't a success by itself.
            needs_link = effect is ToolEffect.EXTERNAL or (ends == "raises" and flag)
            assert await proved(None) is not needs_link
            if effect is ToolEffect.EXTERNAL:
                assert not await proved("0" * 64)
                assert not await proved(_digest(event.payload["result"]))
                failed = settled.model_copy(
                    update={"state": "failed" if settled.state == "completed" else "completed"}
                )
                # The event of a call that nobody replaced has to have the record's type too.
                with patch.object(ToolEffectStateOwner, "resolve_call", return_value=failed):
                    assert not await proved(None)

            # The link can't be dropped from the event or changed there.
            query = store.query_events
            for change in ({}, {LINK: "0" * 64}):

                async def changed(request, change=change):
                    rows = await query(request)
                    for row in rows:
                        if row.event.payload.pop(LINK, None) is not None:
                            row.event.payload.update(change)
                    return rows

                with patch.object(store, "query_events", changed):
                    assert await _completion(app, owner) is None

    asyncio.run(scenario())


@pytest.mark.parametrize("flag", [False, True], ids=["text", "flag"])
@pytest.mark.parametrize("ends", ["success", "error"])
@pytest.mark.parametrize("dies", ["before the change is stored", "before the event is stored"])
def test_a_crash_after_the_settlement_keeps_the_link(dies, ends, flag, tmp_path, monkeypatch):
    ran: list[int] = []

    def host():
        store = SQLiteSessionStore(
            tmp_path / "sessions.db", public_authority_alias_codec=_public_authority_alias_codec()
        )
        app = CayuApp(session_store=store, enable_logging=False)

        app.register_provider(_Asks(), default=True)
        app.register_agent(
            AgentSpec(name="plain", model="local"),
            tools=[_tool(ToolEffect.EXTERNAL, ends, ran)],
            runtime_hooks=[_Replaces(flag=flag)],
        )
        return app, store

    async def scenario():
        app, store = host()
        dead = []
        complete = _ToolRoundPublicationCoordinator.complete_terminal_hooks

        async def die(self, event, **kwargs):
            if dies == "before the event is stored":
                await complete(self, event, **kwargs)
            dead.append(event.id)
            await store.close()
            raise RuntimeError("The process died.")

        with monkeypatch.context() as patched, contextlib.suppress(Exception):
            patched.setattr(_ToolRoundPublicationCoordinator, "complete_terminal_hooks", die)
            async for _ in app.run(
                RunRequest(
                    agent_name="plain", session_id="sample", messages=[Message.text("user", "Go")]
                )
            ):
                pass
        assert len(dead) == 1

        app, store = host()
        await rebind_test_invocation(store, "sample")
        await app.recover_incomplete_session(IncompleteSessionRecoveryRequest(session_id="sample"))
        async for _ in app.resume(
            ResumeRequest(session_id="sample", messages=[Message.text("user", "Go on")])
        ):
            pass
        assert (await store.load("sample")).status is SessionStatus.COMPLETED
        event = await _ended(store)
        assert ran == [1] and event.id == dead[0]
        assert event.payload["result"]["content"] == "from the hook"
        assert (event.type is EventType.TOOL_CALL_FAILED) is ((ends == "error") is not flag)
        settled = await _settled(store, event)
        assert settled.state == ("completed" if ends == "success" else "failed")
        assert settled.terminal.result_digest == event.payload[LINK]
        await app.aclose()

    asyncio.run(scenario())
