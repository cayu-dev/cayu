"""A session can pause for approval and lose its worker before the interruption is recorded.

Its approval request is then the only event the listing has to go by.
"""

import asyncio

import pytest
from tests.core.test_human_review import ApprovalPolicy, Provider, RecordingTool

from cayu import AgentSpec, CayuApp
from cayu.events import EventType
from cayu.messages import Message
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.pending_actions import (
    pending_action_from_records,
    pending_action_source_is_invalid,
    project_pending_action_checkpoint,
    project_pending_action_event_record,
)
from cayu.sessions.records import EventRecord, PendingActionKind, PendingActionSession
from cayu.sessions.requests import RunRequest


class _WithholdingTool(RecordingTool):
    @property
    def _publish_arguments(self) -> bool:
        return False


async def _paused(*, publish_arguments: bool, max_steps: int | None):
    """What a real run leaves: the session, its checkpoint and its approval request."""

    store = InMemorySessionStore()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(Provider([("call-1", "side_effect", {"value": "morning"})]), default=True)
    tool = RecordingTool() if publish_arguments else _WithholdingTool()
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"), tools=[tool], tool_policy=ApprovalPolicy()
    )
    request = RunRequest(
        agent_name="assistant",
        session_id="waiting",
        messages=[Message.text("user", "go")],
        max_steps=max_steps,
    )
    async for _event in app.run(request):
        pass
    session = PendingActionSession.from_session(await store.load("waiting"))
    checkpoint = project_pending_action_checkpoint(await store.load_checkpoint("waiting"))
    [record] = [
        record
        for record in await store.query_events(EventQuery(session_id="waiting"))
        if record.event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    await app.aclose()
    return session, checkpoint, project_pending_action_event_record(record)


@pytest.mark.parametrize("publish_arguments", [True, False])
@pytest.mark.parametrize("max_steps", [None, 5])
def test_an_approval_request_alone_is_listed(publish_arguments: bool, max_steps: int | None):
    session, checkpoint, record = asyncio.run(
        _paused(publish_arguments=publish_arguments, max_steps=max_steps)
    )
    pending = checkpoint["pending_tool_approval"]
    assert pending["publish_arguments"] is publish_arguments
    assert (pending.get("max_steps_unbounded") is True) is (max_steps is None)

    action = pending_action_from_records(session, [record], checkpoint)
    assert action is not None and action.kind is PendingActionKind.TOOL_APPROVAL
    assert action.approval_id == pending["approval_id"]
    assert action.tool_name == "side_effect" and action.arguments is None
    assert not pending_action_source_is_invalid(session, checkpoint, action, [record])


def test_an_approval_request_for_another_call_is_not_listed():
    session, checkpoint, record = asyncio.run(_paused(publish_arguments=True, max_steps=None))
    payload = {**record.event.payload}
    payload["approval"] = {**payload["approval"], "agent_name": "someone-else"}
    other = EventRecord(
        sequence=record.sequence, event=record.event.model_copy(update={"payload": payload})
    )
    action = pending_action_from_records(session, [other], checkpoint)
    assert action is None
    assert pending_action_source_is_invalid(session, checkpoint, action, [other])
