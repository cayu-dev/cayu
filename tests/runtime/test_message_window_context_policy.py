"""Message-window context: keeping the first user message and sizing from max_steps."""

from __future__ import annotations

import asyncio

import pytest
from tests.runtime.runtime_provider_support import FakeProvider
from tests.runtime.runtime_session_support import _test_session, collect_events
from tests.runtime.runtime_tool_support import EchoTool

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.context.base import (
    ContextRequest,
    MessageWindowContextPolicy,
    trim_context_messages,
)
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._execution_profile_admission import _cayu_context_policy_material, _RequestModel
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import RunRequest


def _round(index: int) -> list[Message]:
    return [
        Message.tool_call(tool_call_id=f"call_{index}", tool_name="echo", arguments={}),
        Message.tool_result(tool_call_id=f"call_{index}", tool_name="echo", content=f"r{index}"),
    ]


def _transcript(rounds: int) -> list[Message]:
    messages = [Message.text("system", "Be careful."), Message.text("user", "the task")]
    for index in range(rounds):
        messages.extend(_round(index))
    return messages


def _labels(messages: list[Message]) -> list[str]:
    labels = []
    for message in messages:
        part = message.content[0]
        labels.append(
            getattr(part, "text", None)
            or getattr(part, "content", None)
            or f"call:{part.tool_call_id}"
        )
    return labels


def _build(policy: MessageWindowContextPolicy, messages, *, max_steps=None) -> list[Message]:
    request = ContextRequest(
        session=_test_session(),
        agent=AgentSpec(name="assistant", model="fake-model"),
        messages=messages,
        step=1,
        max_steps=max_steps,
    )
    return asyncio.run(policy.build(request))


def test_window_keeps_first_user_message_ahead_of_whole_tool_rounds():
    messages = _transcript(4)

    kept = _build(
        MessageWindowContextPolicy(max_messages=6, keep_first_user_message=True), messages
    )

    # System (1) + task (1) + the newest two rounds (4) = 6; no round is split.
    assert _labels(kept) == ["Be careful.", "the task", "call:call_2", "r2", "call:call_3", "r3"]
    # Without the option the window drops the task, as it always has.
    plain = _build(MessageWindowContextPolicy(max_messages=6), messages)
    assert "the task" not in _labels(plain)


def test_window_never_starts_on_a_tool_result_after_the_pinned_message():
    messages = _transcript(3)

    kept = trim_context_messages(messages, max_messages=5, keep_first_user_message=True)

    # A budget of 3 for the recent part would start on a tool result; it shrinks to one round.
    assert _labels(kept) == ["Be careful.", "the task", "call:call_2", "r2"]


def test_window_keeps_a_whole_round_after_the_pinned_message_at_the_smallest_size():
    messages = _transcript(1)

    kept = trim_context_messages(messages, max_messages=3, keep_first_user_message=True)

    assert _labels(kept) == ["Be careful.", "the task", "call:call_0", "r0"]


def test_window_without_max_messages_is_sized_from_max_steps():
    messages = [Message.text("user", "earlier run"), Message.text("assistant", "earlier answer")]
    messages += [Message.text("user", "this run"), *_round(0), *_round(1)]

    # max_steps=2: the opening message plus two messages per step = 5.
    derived = _build(MessageWindowContextPolicy(max_messages=None), messages, max_steps=2)

    assert _labels(derived) == ["this run", "call:call_0", "r0", "call:call_1", "r1"]


def test_window_without_max_messages_or_max_steps_sends_whole_transcript():
    messages = _transcript(5)

    kept = _build(MessageWindowContextPolicy(max_messages=None), messages)

    assert _labels(kept) == _labels(messages)


@pytest.mark.parametrize("max_messages", [1, 2])
def test_keeping_first_user_message_needs_room_for_a_tool_round(max_messages):
    with pytest.raises(ValueError, match="at least 3"):
        MessageWindowContextPolicy(max_messages=max_messages, keep_first_user_message=True)
    with pytest.raises(ValueError, match="at least 3"):
        trim_context_messages(
            _transcript(1), max_messages=max_messages, keep_first_user_message=True
        )


def test_profile_identity_names_the_option_only_when_set():
    def selection(policy: MessageWindowContextPolicy) -> dict:
        materials = _cayu_context_policy_material(
            policy,
            behavior_identities={},
            request_model=_RequestModel("fake", None, "fake-model"),
            process_identity="test",
        )
        assert materials is not None
        return materials.selection

    assert selection(MessageWindowContextPolicy(max_messages=4)) == {
        "kind": "message_window",
        "version": 1,
        "max_messages": 4,
        "preserve_system": True,
        "max_attachment_results": 1,
    }
    assert selection(
        MessageWindowContextPolicy(max_messages=None, keep_first_user_message=True)
    ) == {
        "kind": "message_window",
        "version": 1,
        "max_messages": None,
        "preserve_system": True,
        "max_attachment_results": 1,
        "keep_first_user_message": True,
    }


def test_runtime_passes_the_runs_max_steps_to_the_window():
    class RecordingWindow(MessageWindowContextPolicy):
        def __init__(self) -> None:
            super().__init__(max_messages=None, keep_first_user_message=True)
            self.max_steps: list[int | None] = []

        async def build(self, request: ContextRequest) -> list[Message]:
            self.max_steps.append(request.max_steps)
            return await super().build(request)

    policy = RecordingWindow()
    provider = FakeProvider(
        [
            [
                ModelStreamEvent.tool_call(id="call_1", name="echo", arguments={"text": "x"}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    app = CayuApp(session_store=InMemorySessionStore())
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[EchoTool()],
        context_policy=policy,
    )

    events = asyncio.run(
        collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_window_max_steps",
                messages=[Message.text("user", "use the tool")],
                max_steps=3,
            ),
        )
    )

    assert events[-1].type == EventType.SESSION_COMPLETED
    assert policy.max_steps == [3, 3]


def test_pinned_first_user_message_does_not_bring_back_an_answered_prompt_file():
    from cayu.artifacts.attachments import file_attachment
    from cayu.messages import FilePart, TextPart

    task = Message(
        role="user",
        content=[
            TextPart(text="the task"),
            FilePart(
                attachment=file_attachment(
                    artifact_id="doc_task",
                    kind="document",
                    filename="task.pdf",
                    content_type="application/pdf",
                    size_bytes=120,
                )
            ),
        ],
    )
    messages = [
        task,
        Message.text("assistant", "answered"),
        Message.text("user", "next task"),
        *_round(0),
    ]

    kept = _build(
        MessageWindowContextPolicy(max_messages=3, keep_first_user_message=True), messages
    )

    assert [message.role for message in kept] == ["user", "assistant", "tool"]
    assert kept[0].content[0].text == "the task"
    assert not any(type(part) is FilePart for part in kept[0].content)


def _marked(message: Message) -> bool:
    part = message.content[0]
    return (getattr(part, "text", None) or getattr(part, "content", None) or "").startswith("PIN:")


def test_window_always_keeps_messages_the_keep_predicate_accepts():
    messages = [Message.text("user", "the task"), Message.text("user", "PIN: evidence")]
    messages += [*_round(0), *_round(1), *_round(2)]

    kept = trim_context_messages(messages, max_messages=3, keep=_marked)

    # The kept message counts toward max_messages; the newest round fills the rest.
    assert _labels(kept) == ["PIN: evidence", "call:call_2", "r2"]
    # It is not repeated once the recent suffix reaches it.
    wide = trim_context_messages(messages, max_messages=7, keep=_marked)
    assert _labels(wide) == _labels(messages[1:])


def test_keep_predicate_combines_with_the_first_user_message():
    messages = [*_transcript(3)[:2], Message.text("user", "PIN: evidence"), *_round(9)]
    messages += [*_round(0), *_round(1)]

    kept = _build(
        MessageWindowContextPolicy(max_messages=6, keep_first_user_message=True, keep=_marked),
        messages,
    )

    assert _labels(kept) == ["Be careful.", "the task", "PIN: evidence", "call:call_1", "r1"]


def test_keeping_a_tool_message_keeps_its_whole_round():
    messages = [Message.text("user", "the task")]
    messages += [
        Message.tool_call(tool_call_id="call_pin", tool_name="echo", arguments={}),
        Message.tool_result(tool_call_id="call_pin", tool_name="echo", content="PIN: result"),
    ]
    messages += [*_round(0), *_round(1)]

    kept = trim_context_messages(messages, max_messages=4, keep=_marked)

    assert _labels(kept) == ["call:call_pin", "PIN: result", "call:call_1", "r1"]
    # The same holds when the predicate accepts the call rather than its result.
    by_call = trim_context_messages(
        messages,
        max_messages=4,
        keep=lambda message: (
            message.role == "assistant" and message.content[0].tool_call_id == "call_pin"
        ),
    )
    assert _labels(by_call) == _labels(kept)


def test_kept_messages_that_fill_the_window_still_get_the_newest_round():
    messages = [Message.text("user", f"PIN: {index}") for index in range(4)]
    messages += [*_round(0), *_round(1)]

    kept = trim_context_messages(messages, max_messages=3, keep=_marked)

    # No kept message is dropped and no round is split, so the window runs past max_messages.
    assert _labels(kept) == ["PIN: 0", "PIN: 1", "PIN: 2", "PIN: 3", "call:call_1", "r1"]
    ends_on_text = [*messages, Message.text("assistant", "done")]
    assert _labels(trim_context_messages(ends_on_text, max_messages=3, keep=_marked)) == [
        "PIN: 0",
        "PIN: 1",
        "PIN: 2",
        "PIN: 3",
        "done",
    ]


def test_keep_predicate_must_return_a_bool():
    with pytest.raises(TypeError, match="keep must return a bool"):
        trim_context_messages(_transcript(3), max_messages=3, keep=lambda message: 1)
    with pytest.raises(TypeError, match="keep must be a callable"):
        MessageWindowContextPolicy(max_messages=3, keep="PIN:")


def test_keep_predicate_does_not_change_stored_messages():
    messages = [Message.text("user", "PIN: evidence"), *_round(0), *_round(1)]
    before = [message.model_dump() for message in messages]

    _build(MessageWindowContextPolicy(max_messages=3, keep=_marked), messages)

    assert [message.model_dump() for message in messages] == before


def test_profile_identity_names_the_keep_predicate_only_when_set():
    from cayu.runtime import ExecutionProfileBehaviorIdentity

    def keep_pinned(message: Message) -> bool:
        return _marked(message)

    def selection(policy: MessageWindowContextPolicy, identities: dict) -> dict:
        materials = _cayu_context_policy_material(
            policy,
            behavior_identities=identities,
            request_model=_RequestModel("fake", None, "fake-model"),
            process_identity="test",
        )
        assert materials is not None
        return materials.selection

    plain = selection(MessageWindowContextPolicy(max_messages=4), {})
    assert "keep" not in plain

    window = MessageWindowContextPolicy(max_messages=4, keep=keep_pinned)
    v1 = ExecutionProfileBehaviorIdentity(
        name="my-agent:pinned", behavior_version="1", implementation_version="1"
    )
    v2 = v1.model_copy(update={"behavior_version": "2"})
    declared = selection(window, {id(keep_pinned): v1})
    assert declared == {**plain, "keep": {"kind": "application_versioned", **v1.model_dump()}}
    assert selection(window, {id(keep_pinned): v2}) != declared
    # Undeclared, the predicate is process-local, like any undeclared behavior.
    assert selection(window, {})["keep"]["kind"] == "process_local_unverifiable"


def test_registration_reads_the_keep_predicates_declared_identity():
    from cayu._application_registration import (
        _snapshot_context_behavior_execution_profile_identities,
    )
    from cayu.runtime import ExecutionProfileBehaviorIdentity
    from cayu.vaults.redaction import SecretRedactor

    def keep_pinned(message: Message) -> bool:
        return _marked(message)

    keep_pinned.execution_profile_identity = ExecutionProfileBehaviorIdentity(  # type: ignore[attr-defined]
        name="my-agent:pinned", behavior_version="1", implementation_version="1"
    )
    window = MessageWindowContextPolicy(max_messages=4, keep=keep_pinned)

    snapshots = _snapshot_context_behavior_execution_profile_identities(
        window, None, redactor=SecretRedactor()
    )

    assert snapshots[id(keep_pinned)] == keep_pinned.execution_profile_identity


def test_keep_predicate_sees_files_the_window_later_expires():
    from cayu.artifacts.attachments import file_attachment
    from cayu.messages import FilePart, TextPart

    evidence = Message(
        role="user",
        content=[
            TextPart(text="evidence"),
            FilePart(
                attachment=file_attachment(
                    artifact_id="doc_evidence",
                    kind="document",
                    filename="evidence.pdf",
                    content_type="application/pdf",
                    size_bytes=120,
                )
            ),
        ],
    )
    messages = [
        Message.text("user", "the task"),
        evidence,
        Message.text("assistant", "read it"),
        Message.text("user", "next"),
        *_round(0),
        *_round(1),
    ]

    def has_file(message: Message) -> bool:
        return any(type(part) is FilePart for part in message.content)

    kept = _build(MessageWindowContextPolicy(max_messages=3, keep=has_file), messages)

    # The predicate matched the stored message; what is sent has its answered file expired.
    assert kept[0].content[0].text == "evidence"
    assert not has_file(kept[0])
    assert _labels(kept[1:]) == ["call:call_1", "r1"]


def test_kept_messages_take_a_one_message_suffix_when_it_fits():
    messages = [
        Message.text("user", "PIN: 1"),
        Message.text("user", "PIN: 2"),
        Message.text("assistant", "old answer"),
        Message.text("user", "current"),
    ]

    kept = trim_context_messages(messages, max_messages=3, keep=_marked)

    assert _labels(kept) == ["PIN: 1", "PIN: 2", "current"]
