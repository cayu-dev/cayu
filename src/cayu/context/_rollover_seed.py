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
    ContextUsageState,
    ObservedDeltaContextEstimator,
    _compaction_checkpoint,
    _is_compaction_boundary,
    _messages_digest,
    _preserve_original_user_task,
    _split_system_prefix,
)
from cayu.messages import Message, MessageRole, PeerContentPart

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
) -> SuccessorContextSeed:
    """Build a successor's seed from a source's transcript and compaction checkpoint.

    The source must use ``CheckpointCompactionContextPolicy`` or
    ``AdaptiveCompactionContextPolicy`` and hold a compaction summary. Messages
    after that summary are rendered after it the way
    ``TranscriptDigestCompactor`` renders them, so nothing the model last saw is
    dropped. Raises ``ValueError`` when there is no summary to carry or when the
    session holds peer content (which the policy keeps typed, not summarized).

    The seed has no length cap of its own. It holds what the source would send at
    its next turn, and the successor runs under the same policy. Under size-based
    selection the policy's ``compact_after_estimated_context_tokens`` bounds every
    request, and a summary alone can't be compacted further, so a seed whose
    successor request would already pass that bound is refused here, naming it.
    Under turn-based selection the policy sets no size bound and the provider's own
    context window applies to the successor's first request, as to any other.
    """

    if not isinstance(policy, CheckpointCompactionContextPolicy | AdaptiveCompactionContextPolicy):
        raise ValueError(
            "Rolling a session over needs an agent with CheckpointCompactionContextPolicy "
            "or AdaptiveCompactionContextPolicy, whose summary seeds the successor."
        )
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
    # A checkpoint policy's fixed trigger bounds the successor's first request. The
    # adaptive policy works its trigger out per request from the model, so its
    # successor is bounded the same way as any other request it makes.
    trigger = (
        policy.compact_after_estimated_context_tokens
        if isinstance(policy, CheckpointCompactionContextPolicy)
        else None
    )
    if trigger is not None and isinstance(policy, CheckpointCompactionContextPolicy):
        # The successor's first request before any new input: what it keeps, then
        # the summary as the policy places it. Tools and new input only add to it.
        projected = [
            *kept,
            Message.text(MessageRole.USER, f"{policy.summary_prefix}\n{seed}"),
        ]
        estimate = ObservedDeltaContextEstimator().estimate_full_request(
            usage=ContextUsageState(),
            messages=projected,
            reserved_output_tokens=policy.reserved_output_tokens,
        )
        if estimate.estimated_context_window_tokens >= trigger:
            raise ValueError(
                "The successor would start at an estimated "
                f"{estimate.estimated_context_window_tokens} tokens, at or over the "
                f"policy's compact_after_estimated_context_tokens={trigger}, and a summary "
                "on its own can't be compacted further. Compact the session so its "
                "summary and latest messages are smaller, or raise that setting to what "
                "the model's context window allows."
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
