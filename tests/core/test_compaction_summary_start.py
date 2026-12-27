"""What a summary left out stays in the context, whichever policy reads it next."""

from __future__ import annotations

import asyncio
from hashlib import sha256
from typing import Any

import pytest
from tests.core.test_adaptive_compaction import _request
from tests.core.test_session_rollover import _SummaryCompactor, _text

from cayu.artifacts import file_attachment
from cayu.context import CheckpointCompactionContextPolicy
from cayu.context._rollover_seed import successor_context_seed
from cayu.messages import FilePart, Message, MessageRole, TextPart
from cayu.runtime._model_step_executor import (
    _file_attachment_limit_violation,
    _file_attachment_refs,
)

_DAYS = ("TASK", "monday", "tuesday", "wednesday", "thursday")


def _policy(kind: str) -> CheckpointCompactionContextPolicy:
    if kind == "size":
        return CheckpointCompactionContextPolicy(
            compactor=_SummaryCompactor(),
            compact_after_estimated_context_tokens=5000,
            max_recent_context_tokens=1,
        )
    return CheckpointCompactionContextPolicy(
        compactor=_SummaryCompactor(), max_user_turns=1, compact_after_messages=40
    )


def _transcript(days: int, system: bool) -> list[Message]:
    messages = [Message.text("system", "sys")] if system else []
    for day in _DAYS[:days]:
        messages += [Message.text("user", day), Message.text("assistant", f"{day} ok")]
    return messages


def _build(
    kind: str, messages: list[Message], checkpoint: dict[str, Any] | None, *, compact: bool
) -> tuple[list[str], dict[str, Any] | None]:
    request = _request(messages).model_copy(update={"force_compaction": compact})
    built = asyncio.run(_policy(kind).build_with_checkpoint(request, checkpoint=checkpoint))
    return [_text(message) for message in built.messages], built.checkpoint


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("reader", ["size", "turn"])
@pytest.mark.parametrize("writer", ["size", "turn"])
def test_every_message_stays_verbatim_or_summarized(writer: str, reader: str, system: bool) -> None:
    _, checkpoint = _build(writer, _transcript(3, system), None, compact=True)
    assert checkpoint is not None
    # Read as it is, then summarized further by the reader, then read by the first policy.
    for days, kind, compact in ((3, reader, False), (4, reader, False), (4, reader, True)):
        sent, written = _build(kind, _transcript(days, system), checkpoint, compact=compact)
        checkpoint = written or checkpoint
        for day in _DAYS[:days]:
            assert any(day in text for text in sent), (day, sent)
    sent, _ = _build(writer, _transcript(5, system), checkpoint, compact=False)
    for day in _DAYS:
        assert any(day in text for text in sent), (day, sent)
    if writer == "size":
        assert "TASK" in sent


def test_a_summary_that_holds_the_task_is_not_sent_beside_it() -> None:
    _, checkpoint = _build("turn", _transcript(3, True), None, compact=True)
    sent, _ = _build("turn", _transcript(4, True), checkpoint, compact=False)
    assert "TASK" not in sent and "TASK" in sent[1]


@pytest.mark.parametrize("seed", [None, "Continue on wednesday."])
def test_a_rollover_with_a_seed_keeps_what_one_without_keeps(seed: str | None) -> None:
    messages = _transcript(3, True)
    _, checkpoint = _build("size", messages, None, compact=True)
    started = successor_context_seed(_policy("turn"), messages, checkpoint, application_seed=seed)
    kept = messages[: started.transcript_cursor]
    assert [_text(message) for message in kept] == ["sys", "TASK"]
    # A successor of that successor keeps the same.
    again = successor_context_seed(
        _policy("turn"), [*kept, *_transcript(2, False)], started.checkpoint, application_seed=seed
    )
    assert again.transcript_cursor == len(kept)


def _asked_with_file(text: str) -> Message:
    attachment = file_attachment(
        artifact_id=f"art_{sha256(text.encode()).hexdigest()[:32]}",
        kind="document",
        filename=f"{text}.pdf",
        content_type="application/pdf",
        size_bytes=9,
    )
    return Message(
        role=MessageRole.USER, content=[TextPart(text=text), FilePart(attachment=attachment)]
    )


@pytest.mark.parametrize("handed_over", [False, True])
@pytest.mark.parametrize("reader", ["size", "turn"])
@pytest.mark.parametrize("writer", ["size", "turn"])
def test_the_file_of_an_answered_task_is_not_sent_again(
    writer: str, reader: str, handed_over: bool
) -> None:
    messages = _transcript(3, True)
    messages[1] = _asked_with_file("TASK")
    _, checkpoint = _build(writer, messages, None, compact=True)
    if handed_over:
        started = successor_context_seed(_policy(reader), messages, checkpoint)
        messages, checkpoint = messages[: started.transcript_cursor], started.checkpoint
    request = _request([*messages, _asked_with_file("wednesday")])
    built = asyncio.run(_policy(reader).build_with_checkpoint(request, checkpoint=checkpoint))
    # One file is what a request limited to one attachment can take.
    attached, _, _ = _file_attachment_refs(built.messages)
    assert [attachment.filename for attachment in attached] == ["wednesday.pdf"]
    violation = _file_attachment_limit_violation(
        attached,
        max_file_attachment_bytes=9,
        max_total_file_attachment_bytes=9,
        max_file_attachments_per_request=1,
    )
    assert violation is None
    assert any("TASK" in _text(message) for message in built.messages)


@pytest.mark.parametrize("known", [True, False])
def test_a_rollover_keeps_the_task_another_policy_left_out(known: bool) -> None:
    messages = _transcript(3, True)
    _, checkpoint = _build("size", messages, None, compact=True)
    assert checkpoint is not None
    if not known:
        # As an earlier release stored it.
        del checkpoint["context_compaction"]["summary_start"]
    seed = successor_context_seed(_policy("turn"), messages, checkpoint)
    kept = messages[: seed.transcript_cursor]
    assert [_text(message) for message in kept] == ["sys", "TASK"]
    sent, _ = _build("turn", [*kept, Message.text("user", "next")], seed.checkpoint, compact=False)
    assert sent[:2] == ["sys", "TASK"] and "monday" in sent[2] and sent[3] == "next"


@pytest.mark.parametrize("reader", ["size", "turn"])
def test_a_summary_with_an_unreadable_start_is_not_used(reader: str) -> None:
    _, checkpoint = _build("size", _transcript(3, True), None, compact=True)
    assert checkpoint is not None
    checkpoint["context_compaction"]["summary_start"] = 99
    messages = _transcript(4, True)
    sent, _ = _build(reader, messages, checkpoint, compact=False)
    assert sent == [_text(message) for message in messages]
