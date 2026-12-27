"""The history a whole-history context view keeps from one source session.

It is what the source would send its own model at the cut: every retained message,
or the source's own summary and everything after it. The source's instructions stay
out, because a fork runs with its own.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cayu.messages import Message, MessageRole, PeerContentPart, TextPart
from cayu.sessions._context_view_source import ContextViewPublicationSource
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.runtime._transcript_view import DurableTranscript


@dataclass(frozen=True, slots=True)
class ContextViewHistory:
    messages: tuple[Message, ...]
    compaction: dict[str, Any]


def _withheld_peer_text(part: PeerContentPart) -> str:
    # The delivery was disclosed to the source session only. A fork that kept the
    # typed part could never run, and its text would escape that disclosure check.
    sender = json.dumps(part.sender_participant_id, ensure_ascii=False)
    return f"[Message from participant {sender} withheld: it was disclosed to the source only.]"


def _without_peer_content(message: Message) -> Message:
    if not any(type(part) is PeerContentPart for part in message.content):
        return message
    return Message(
        role=message.role,
        content=tuple(
            TextPart(text=_withheld_peer_text(part)) if type(part) is PeerContentPart else part
            for part in message.content
        ),
    )


def _summary_prefix(policies: tuple[object, ...]) -> str:
    """How the source's own policy introduces its summary."""
    from cayu.context.adaptive import AdaptiveCompactionContextPolicy
    from cayu.context.base import (
        _DEFAULT_CHECKPOINT_COMPACTION_SUMMARY_PREFIX,
        CheckpointCompactionContextPolicy,
    )

    pending = list(policies)
    while pending:
        candidate = pending.pop(0)
        if isinstance(candidate, CheckpointCompactionContextPolicy):
            return candidate.summary_prefix
        if isinstance(candidate, AdaptiveCompactionContextPolicy):
            break
        pending.extend(
            nested
            for name in ("base_policy", "triggered_policy")
            if (nested := getattr(candidate, name, None)) is not None
        )
    return _DEFAULT_CHECKPOINT_COMPACTION_SUMMARY_PREFIX


def _usable_summary(
    source: ContextViewPublicationSource, transcript: DurableTranscript
) -> tuple[str, int, int | None] | None:
    """The source's summary and the durable index of the first row after it.

    The third value is set for a summary handed over from an earlier session: the durable
    index of the first row it covers. A summary that covers rows after the cut is not used.
    """
    from cayu.context.base import (
        _compaction_checkpoint,
        _handover_range,
        _is_compaction_boundary,
        _split_system_prefix,
    )
    from cayu.runtime._transcript_view import model_transcript_view

    compaction = _compaction_checkpoint(source.checkpoint or {})
    if compaction is None:
        return None
    summary, position = compaction.get("summary"), compaction.get("compacted_transcript_cursor")
    # The checkpoint counts in the list the source's model sees, which a model switch
    # or failover shortens, so its boundary is not an index of the stored rows.
    view = model_transcript_view(transcript, min(source.projection_cursor, transcript.cursor))
    messages = list(view.messages)

    def durable(position: int) -> int:
        return view.durable_cursor if position == len(messages) else view.durable_index(position)

    if type(summary) is str and (handover := _handover_range(compaction, messages)) is not None:
        first, position = handover
        return summary, durable(position), durable(first)
    if (
        type(summary) is not str
        or type(position) is not int
        or position < max(1, len(_split_system_prefix(messages, True)[0]))
        or not _is_compaction_boundary(messages, position)
    ):
        return None
    return summary, durable(position), None


def _original_task(messages: Sequence[Message]) -> int | None:
    """Position of the user task a size-based policy keeps beside its summary."""
    for position, message in enumerate(messages):
        if message.role is not MessageRole.SYSTEM:
            return position if message.role is MessageRole.USER else None
    return None


def project_whole_history(
    source: ContextViewPublicationSource,
    *,
    policies: tuple[object, ...],
    redactor: SecretRedactor,
) -> ContextViewHistory:
    """Project the source's rows up to the cut; refuse rather than leave a gap."""
    from cayu.context.base import validate_context_messages
    from cayu.runtime._message_redaction import redact_runtime_message_for_boundary
    from cayu.runtime._transcript_view import (
        DurableIndex,
        DurableTranscript,
        model_transcript_view,
    )

    transcript = DurableTranscript(
        messages=tuple(record.message for record in source.history),
        indexes=tuple(DurableIndex(record.index) for record in source.history),
        cursor=DurableIndex(source.transcript_end_cursor),
    )
    # Every row, without the source's private reasoning and provider state.
    view = model_transcript_view(transcript, transcript.cursor)
    summary = _usable_summary(source, transcript)
    start = 0
    retained = list(view.messages)
    if summary is not None:
        text, start, handover = summary
        covered = bisect_left(view.durable_indexes, start)
        if handover is not None:
            beside = view.messages[: bisect_left(view.durable_indexes, handover)]
        else:
            # The checkpoint doesn't say whether the policy that wrote the summary
            # kept the original task out of it. Repeating the task is harmless;
            # losing it is not.
            task = _original_task(view.messages)
            beside = view.messages[task : task + 1] if task is not None and task < covered else ()
        retained = [
            *beside,
            Message.text(MessageRole.USER, f"{_summary_prefix(policies)}\n{text}"),
            *(
                Message(role=MessageRole.ASSISTANT, content=parts)
                for message in view.messages[:covered]
                if (
                    parts := tuple(
                        part for part in message.content if type(part) is PeerContentPart
                    )
                )
            ),
            *view.messages[covered:],
        ]
    retained = [message for message in retained if message.role is not MessageRole.SYSTEM]
    messages = tuple(
        redact_runtime_message_for_boundary(
            _without_peer_content(message), redactor=redactor, field_name="context view message"
        )
        for message in retained
    )
    try:
        validate_context_messages(list(messages))
    except ValueError:
        raise ValueError(
            "The source history has a tool round without all of its results, "
            "so it cannot be published as a context view."
        ) from None
    return ContextViewHistory(
        messages=messages,
        compaction={
            "state": "uncompacted" if summary is None else "compacted",
            "input_frontier": 0,
            "retained_output_frontier": source.transcript_end_cursor,
            "retained_suffix_frontier": start,
            "message_count": len(messages),
            "omitted_system_messages": sum(
                message.role is MessageRole.SYSTEM for message in view.messages
            ),
            "withheld_peer_parts": sum(
                type(part) is PeerContentPart for message in retained for part in message.content
            ),
        },
    )
