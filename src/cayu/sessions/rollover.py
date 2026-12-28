"""The outcome of rolling a long-lived session over into a successor."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from cayu._validation import MAX_DURABLE_JSON_INTEGER
from cayu.sessions.records import SessionStatus

SESSION_ROLLOVER_CHECKPOINT_REASON = "session_rollover"
#: Successor metadata naming the source position and seed it was started from.
SESSION_ROLLOVER_METADATA_KEY = "cayu:session_rollover"
#: How a source may have ended. Every check of a rollover's source reads this list.
ROLLOVER_SOURCE_STATUSES = (
    SessionStatus.COMPLETED,
    SessionStatus.FAILED,
    SessionStatus.INTERRUPTED,
)


class SuccessorContextTooLarge(ValueError):
    """A successor's seed is over what its first request may hold, even after compacting."""


class UnknownToolCall(BaseModel):
    """An external call of a closed session that may or may not have taken effect."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str
    tool_name: str
    tool_call_id: str


class SessionRollover(BaseModel):
    """A successor started from an ended session's summary or the application's seed.

    ``successor_session_id`` is a fork of ``source_session_id`` (its
    ``parent_session_id``, with a ``session.forked`` event naming the source) that
    holds only ``transcript_cursor`` of the source's messages and starts from a
    ``context_compaction`` summary of the rest. ``summarized_through`` is where the
    source's own summary ended, ``carried_message_count`` how many later source
    messages were written into the successor's summary after it, and
    ``summary_chars`` that summary's length.

    ``context_bound_tokens`` is the input the successor's first request may hold
    before its policy would compact it, ``context_bound_source`` where that comes
    from (``model_catalog`` or ``fallback`` for the adaptive policy's context window,
    ``policy_setting`` for a fixed trigger), and ``context_tokens`` that request's
    reading, below the bound. All three are ``None`` under turn-based selection,
    which sets no bound. ``compacted_source`` is true when the source had to be
    compacted first for the seed to fit.

    ``seed_source`` says who wrote what the successor starts from. For
    ``application`` it is the text given to ``roll_over_session``: ``summary_chars``
    is its length with Cayu's opening lines, ``carried_message_count`` is 0, and
    ``summarized_through`` is ``None``, since only the application knows what it covers.

    ``unknown_tool_calls`` names the calls that nobody knows the outcome of: those a source
    closed for good, or a session below it, had left open. The successor's context names
    them too.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_session_id: str
    successor_session_id: str
    transcript_cursor: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    summarized_through: StrictInt | None = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    carried_message_count: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    summary_chars: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    compacted_source: StrictBool = False
    seed_source: Literal["summary", "application"] = "summary"
    context_tokens: StrictInt | None = Field(default=None, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    context_bound_tokens: StrictInt | None = Field(default=None, ge=1, le=MAX_DURABLE_JSON_INTEGER)
    context_bound_source: str | None = None
    unknown_tool_calls: tuple[UnknownToolCall, ...] = ()

    def with_session_ids(self, project: Callable[[str], str]) -> SessionRollover:
        """Return a copy with both session ids passed through ``project``."""

        return self.model_copy(
            update={
                "source_session_id": project(self.source_session_id),
                "successor_session_id": project(self.successor_session_id),
                "unknown_tool_calls": tuple(
                    call.model_copy(update={"session_id": project(call.session_id)})
                    for call in self.unknown_tool_calls
                ),
            }
        )
