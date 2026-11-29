"""The model-facing context a rolled-over session hands to its successor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cayu.context.adaptive import AdaptiveCompactionContextPolicy
from cayu.context.base import (
    _COMPACTION_CHECKPOINT_KEY,
    _COMPACTION_CHECKPOINT_VERSION,
    CheckpointCompactionContextPolicy,
    _compaction_checkpoint,
    _is_compaction_boundary,
    _messages_digest,
    _preserve_original_user_task,
    _split_system_prefix,
)
from cayu.messages import Message, PeerContentPart

_SUMMARY_HEADER = "Summary of the session this one continues:\n"
_LATEST_HEADER = "Latest messages of that session, after the summary:\n"
_JOINER = "\n\n"


@dataclass(frozen=True, slots=True)
class SuccessorContextSeed:
    """What a successor keeps from its source and the summary it starts from.

    ``transcript_cursor`` counts the source messages the successor copies: the
    system prefix, plus the original user task when the policy keeps that task
    verbatim. ``checkpoint`` is the successor's ``context_compaction`` record,
    whose summary represents everything after that point. ``carried_message_count``
    is how many source messages after the source's own summary were rendered into it.
    """

    transcript_cursor: int
    checkpoint: dict[str, Any]
    summarized_through: int
    carried_message_count: int

    @property
    def summary_chars(self) -> int:
        return len(self.checkpoint[_COMPACTION_CHECKPOINT_KEY]["summary"])


def successor_context_seed(
    policy: object,
    messages: Sequence[Message],
    checkpoint: dict[str, Any] | None,
    *,
    max_summary_chars: int,
) -> SuccessorContextSeed:
    """Build a successor's seed from a source's transcript and compaction checkpoint.

    The source must use ``CheckpointCompactionContextPolicy`` or
    ``AdaptiveCompactionContextPolicy`` and hold a compaction summary. Messages
    after that summary are rendered after it the way
    ``TranscriptDigestCompactor`` renders them, so nothing the model last saw is
    dropped. Raises ``ValueError`` when there is no summary to carry, when the
    session holds peer content (which the policy keeps typed, not summarized), or
    when the result would be longer than ``max_summary_chars``.
    """

    if not isinstance(policy, CheckpointCompactionContextPolicy | AdaptiveCompactionContextPolicy):
        raise ValueError(
            "Rolling a session over needs an agent with CheckpointCompactionContextPolicy "
            "or AdaptiveCompactionContextPolicy, whose summary seeds the successor."
        )
    if type(max_summary_chars) is not int or max_summary_chars < 1:
        raise ValueError("max_summary_chars must be a positive integer.")
    messages = list(messages)
    if any(type(part) is PeerContentPart for message in messages for part in message.content):
        # The policy keeps peer content typed beside its summary, under the
        # source session's disclosure authority; text in a new session can't.
        raise ValueError(
            "A session holding peer content can't be rolled over: its successor "
            "could not keep that content under the source's disclosure authority."
        )
    compaction = _compaction_checkpoint({} if checkpoint is None else checkpoint)
    summary = None if compaction is None else compaction.get("summary")
    cursor = None if compaction is None else compaction.get("compacted_transcript_cursor")
    if (
        type(summary) is not str
        or type(cursor) is not int
        or not _is_compaction_boundary(messages, cursor)
    ):
        raise ValueError(
            "The session has no context summary to carry over; compact it first "
            "(CayuApp.compact_session)."
        )
    system_prefix, _ = _split_system_prefix(messages, True)
    kept = system_prefix
    if (
        isinstance(policy, AdaptiveCompactionContextPolicy)
        or policy.compact_after_estimated_context_tokens is not None
    ):
        # Size-based selection keeps the original user task verbatim, so the
        # successor keeps it too and its summary starts after it.
        kept = _preserve_original_user_task(messages, system_prefix)
    if cursor < len(kept):
        raise ValueError("The session's context summary starts before its compactable messages.")
    latest = messages[cursor:]
    seed = summary
    if latest:
        seed = _SUMMARY_HEADER + summary + _JOINER + _LATEST_HEADER + _messages_digest(latest)
    if len(seed) > max_summary_chars:
        raise ValueError(
            f"The successor's summary would be {len(seed)} characters, more than "
            f"max_summary_chars={max_summary_chars}; compact the session first or "
            "allow a longer summary."
        )
    return SuccessorContextSeed(
        transcript_cursor=len(kept),
        checkpoint={
            _COMPACTION_CHECKPOINT_KEY: {
                "version": _COMPACTION_CHECKPOINT_VERSION,
                "summary": seed,
                "compacted_transcript_cursor": len(kept),
                "metadata": {"compactor": "session_rollover"},
            }
        },
        summarized_through=cursor,
        carried_message_count=len(latest),
    )
