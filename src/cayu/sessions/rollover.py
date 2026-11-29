"""The outcome of rolling a long-lived session over into a successor."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from cayu._validation import MAX_DURABLE_JSON_INTEGER

SESSION_ROLLOVER_DEFAULT_MAX_SUMMARY_CHARS = 32_000
SESSION_ROLLOVER_CHECKPOINT_REASON = "session_rollover"
#: Successor metadata naming the source position and seed it was started from.
SESSION_ROLLOVER_METADATA_KEY = "cayu:session_rollover"


class SessionRollover(BaseModel):
    """A successor started from a completed session's context summary.

    ``successor_session_id`` is a fork of ``source_session_id`` (its
    ``parent_session_id``, with a ``session.forked`` event naming the source) that
    holds only ``transcript_cursor`` of the source's messages and starts from a
    ``context_compaction`` summary of the rest. ``summarized_through`` is where the
    source's own summary ended, ``carried_message_count`` how many later source
    messages were written into the successor's summary after it, and
    ``summary_chars`` that summary's length.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_session_id: str
    successor_session_id: str
    transcript_cursor: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    summarized_through: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    carried_message_count: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    summary_chars: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)

    def with_session_ids(self, project: Callable[[str], str]) -> SessionRollover:
        """Return a copy with both session ids passed through ``project``."""

        return self.model_copy(
            update={
                "source_session_id": project(self.source_session_id),
                "successor_session_id": project(self.successor_session_id),
            }
        )
