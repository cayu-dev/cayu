"""Cursor forks of sessions that stopped before finishing.

A fork at a transcript cursor re-runs from that position and drops the checkpoint, so
it can start from an interrupted session, including one waiting on a tool approval,
without taking the source's pause along. A fork that keeps the whole session still
can't.
"""

from __future__ import annotations

import asyncio

import pytest
from tests.core.session_store_conformance.support import forked_settings_checkpoint
from tests.runtime.runtime_provider_support import FakeProvider
from tests.runtime.runtime_session_support import (
    collect_events,
    collect_fork_events,
    collect_resume_events,
    collect_tool_approval_events,
)
from tests.runtime.runtime_tool_support import RequireApprovalPolicy, SideEffectTool

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import (
    ForkSessionRequest,
    InterruptSessionRequest,
    ResumeRequest,
    RunRequest,
)
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.tools.user_input import UserInputTool

SOURCE = "sess_unfinished_fork_source"


def _text(value: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(value),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _call(name: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.tool_call(id="call_1", name=name, arguments={}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _texts(store: InMemorySessionStore, session_id: str) -> list[str]:
    transcript = asyncio.run(store.load_transcript(session_id))
    return [
        part.text for message in transcript for part in message.content if hasattr(part, "text")
    ]


def _assert_fork_holds_only_the_source_settings(store: InMemorySessionStore, fork_id: str) -> None:
    """A cursor fork copies none of the source's state, so no pause comes with it.

    Its checkpoint holds only the source's settings record, rebound to the fork.
    """

    assert asyncio.run(store.load_checkpoint(fork_id)) == forked_settings_checkpoint(
        asyncio.run(store.load_checkpoint(SOURCE)), asyncio.run(store.load(fork_id))
    )


def _approval_waiting_source(
    batches: list[list[ModelStreamEvent]],
) -> tuple[CayuApp, InMemorySessionStore, SideEffectTool, dict]:
    """A session that answered once, then paused on a tool approval in its second turn."""

    store = InMemorySessionStore()
    app = CayuApp(session_store=store)
    app.register_provider(
        FakeProvider([_text("first answer"), _call("side_effect"), *batches]),
        default=True,
    )
    tool = SideEffectTool()
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[tool],
        tool_policy=RequireApprovalPolicy(),
    )
    asyncio.run(
        collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id=SOURCE,
                messages=[Message.text("user", "first request")],
            ),
        )
    )
    events = asyncio.run(
        collect_resume_events(
            app,
            ResumeRequest(session_id=SOURCE, messages=[Message.text("user", "use the tool")]),
        )
    )
    approval = next(e for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED)
    assert asyncio.run(store.load(SOURCE)).status is SessionStatus.INTERRUPTED
    return app, store, tool, approval.payload


def test_cursor_fork_of_session_waiting_on_approval_leaves_the_approval_with_the_source():
    app, store, tool, approval = _approval_waiting_source(
        [_text("fork answer"), _text("source done")]
    )
    source_before = asyncio.run(store.load(SOURCE))
    checkpoint_before = asyncio.run(store.load_checkpoint(SOURCE))
    assert pending_approval_reader.pending_approval_from_checkpoint(checkpoint_before) is not None

    # A controller snapshots the source before choosing where to fork it.
    snapshot = asyncio.run(app.snapshot_fork_source(SOURCE))
    assert snapshot.status is SessionStatus.INTERRUPTED

    # Before the paused turn, and at the latest message (the turn's user message).
    for child, cursor, expected in (
        ("sess_unfinished_fork_before_turn", 2, ["first request", "first answer"]),
        (
            "sess_unfinished_fork_latest",
            3,
            ["first request", "first answer", "use the tool"],
        ),
    ):
        asyncio.run(
            collect_fork_events(
                app,
                ForkSessionRequest(
                    source_session_id=SOURCE,
                    session_id=child,
                    transcript_cursor=cursor,
                    copy_checkpoint=False,
                ),
            )
        )
        assert _texts(store, child) == expected
        _assert_fork_holds_only_the_source_settings(store, child)

    assert asyncio.run(store.load(SOURCE)).run_epoch == source_before.run_epoch
    assert asyncio.run(store.load_checkpoint(SOURCE)) == checkpoint_before

    # The fork runs on its own; it holds no pending approval to settle first.
    fork_events = asyncio.run(
        collect_resume_events(
            app,
            ResumeRequest(
                session_id="sess_unfinished_fork_before_turn",
                messages=[Message.text("user", "try another way")],
            ),
        )
    )
    assert fork_events[-1].type == EventType.SESSION_COMPLETED
    assert tool.calls == []

    # The source's approval is still pending and settles the source as before.
    source_events = asyncio.run(
        collect_tool_approval_events(
            app,
            ToolApprovalRequest(
                session_id=SOURCE,
                approval_id=approval["approval"]["approval_id"],
                tool_round_id=approval["tool_round_id"],
                tool_call_id=approval["tool_call_id"],
                decision=ToolApprovalDecision.APPROVE,
            ),
        )
    )
    assert source_events[-1].type == EventType.SESSION_COMPLETED
    assert len(tool.calls) == 1


def test_whole_fork_of_session_waiting_on_approval_is_still_refused():
    app, store, _tool, _approval = _approval_waiting_source([])
    checkpoint_before = asyncio.run(store.load_checkpoint(SOURCE))

    for child, kwargs in (
        ("sess_unfinished_whole_copy", {}),
        ("sess_unfinished_whole_drop", {"copy_checkpoint": False}),
    ):
        with pytest.raises((RuntimeError, ValueError)):
            asyncio.run(
                collect_fork_events(
                    app,
                    ForkSessionRequest(source_session_id=SOURCE, session_id=child, **kwargs),
                )
            )
        assert asyncio.run(store.load(child)) is None

    # A cursor fork still may not copy the checkpoint.
    with pytest.raises(ValueError, match="copy_checkpoint must be false"):
        asyncio.run(
            collect_fork_events(
                app,
                ForkSessionRequest(
                    source_session_id=SOURCE,
                    session_id="sess_unfinished_cursor_copy",
                    transcript_cursor=2,
                ),
            )
        )
    assert asyncio.run(store.load_checkpoint(SOURCE)) == checkpoint_before


class _BlockingTool(Tool):
    spec = ToolSpec(
        name="blocking",
        description="Wait until interrupted.",
        input_schema={"type": "object", "properties": {}},
        max_terminal_payload_bytes=1024,
    )

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.started.set()
        await asyncio.Event().wait()
        return ToolResult(content="unreachable")


def test_cursor_fork_of_operator_interrupted_session():
    store = InMemorySessionStore()
    app = CayuApp(session_store=store)
    app.register_provider(
        FakeProvider([_text("first answer"), _call("blocking"), _text("fork answer")]),
        default=True,
    )
    tool = _BlockingTool()
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[tool])

    async def interrupted_source() -> None:
        await collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id=SOURCE,
                messages=[Message.text("user", "first request")],
            ),
        )
        tool.started = asyncio.Event()
        run = asyncio.create_task(
            collect_resume_events(
                app,
                ResumeRequest(session_id=SOURCE, messages=[Message.text("user", "block")]),
            )
        )
        await asyncio.wait_for(tool.started.wait(), 10)
        _ = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(session_id=SOURCE, reason="operator stop")
            )
        ]
        await asyncio.wait_for(run, 30)

    asyncio.run(interrupted_source())
    assert asyncio.run(store.load(SOURCE)).status is SessionStatus.INTERRUPTED
    checkpoint_before = asyncio.run(store.load_checkpoint(SOURCE))

    asyncio.run(app.snapshot_fork_source(SOURCE))
    # Without a cursor, dropping the checkpoint of an interrupted session is still refused.
    with pytest.raises(ValueError, match="only at a transcript_cursor"):
        asyncio.run(
            collect_fork_events(
                app,
                ForkSessionRequest(
                    source_session_id=SOURCE,
                    session_id="sess_unfinished_interrupted_whole_drop",
                    copy_checkpoint=False,
                ),
            )
        )

    asyncio.run(
        collect_fork_events(
            app,
            ForkSessionRequest(
                source_session_id=SOURCE,
                session_id="sess_unfinished_interrupted_fork",
                transcript_cursor=2,
                copy_checkpoint=False,
            ),
        )
    )
    assert _texts(store, "sess_unfinished_interrupted_fork") == ["first request", "first answer"]
    _assert_fork_holds_only_the_source_settings(store, "sess_unfinished_interrupted_fork")
    assert asyncio.run(store.load_checkpoint(SOURCE)) == checkpoint_before
    assert asyncio.run(store.load(SOURCE)).status is SessionStatus.INTERRUPTED

    fork_events = asyncio.run(
        collect_resume_events(
            app,
            ResumeRequest(
                session_id="sess_unfinished_interrupted_fork",
                messages=[Message.text("user", "try another way")],
            ),
        )
    )
    assert fork_events[-1].type == EventType.SESSION_COMPLETED
    assert "fork answer" in _texts(store, "sess_unfinished_interrupted_fork")


def test_cursor_fork_of_session_waiting_on_a_question():
    store = InMemorySessionStore()
    app = CayuApp(session_store=store)
    app.register_provider(
        FakeProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="call_1", name="ask_user", arguments={"question": "which one?"}
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                _text("fork answer"),
            ]
        ),
        default=True,
    )
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[UserInputTool()])
    asyncio.run(
        collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id=SOURCE,
                messages=[Message.text("user", "ask me")],
            ),
        )
    )
    checkpoint_before = asyncio.run(store.load_checkpoint(SOURCE))
    assert checkpoint_before is not None and "pending_user_input" in checkpoint_before

    asyncio.run(app.snapshot_fork_source(SOURCE))
    with pytest.raises(RuntimeError, match="awaiting user input cannot be forked"):
        asyncio.run(
            collect_fork_events(
                app,
                ForkSessionRequest(source_session_id=SOURCE, session_id="sess_question_whole"),
            )
        )
    asyncio.run(
        collect_fork_events(
            app,
            ForkSessionRequest(
                source_session_id=SOURCE,
                session_id="sess_question_cursor",
                transcript_cursor=1,
                copy_checkpoint=False,
            ),
        )
    )
    assert _texts(store, "sess_question_cursor") == ["ask me"]
    _assert_fork_holds_only_the_source_settings(store, "sess_question_cursor")
    assert asyncio.run(store.load_checkpoint(SOURCE)) == checkpoint_before
