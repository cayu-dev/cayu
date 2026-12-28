"""The context a rollover hands to the fork that creates its successor.

The fork writes the successor, its ``context_compaction`` checkpoint and the
``session.checkpointed`` event that records it in one store transaction, so a
successor never exists without the context it was started for.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu._validation import canonical_durable_json_bytes
from cayu.events import (
    Event,
    EventType,
    event_with_runtime_envelope_authority,
    event_with_runtime_generated_id,
)
from cayu.sessions._fork_evidence import SUCCESSOR_SEED_EVENT_SUFFIX
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.checkpoints import CHECKPOINT_SCHEMA_VERSION_KEY
from cayu.sessions.records import (
    Session,
    _fork_source_session_instance_fingerprint,
)
from cayu.sessions.rollover import (
    ROLLOVER_SOURCE_STATUSES,
    SESSION_ROLLOVER_CHECKPOINT_REASON,
    SESSION_ROLLOVER_METADATA_KEY,
    UnknownToolCall,
)

if TYPE_CHECKING:
    from cayu.sessions._source_ending import SourceEnding
    from cayu.sessions.forks import SessionForkProfileRelationship

_SEED_CHECKPOINT_KEY = "context_compaction"
_SEED_SOURCE_KEY = "seed_source"


@dataclass(frozen=True, slots=True)
class SuccessorSeed:
    """One seed and the exact source position it was built from.

    Fork preparation copies its request deeply, so the checkpoint is held as text.
    """

    checkpoint_json: str
    source_instance_fingerprint: str
    source_run_epoch: int
    source_transcript_cursor: int
    from_application: bool = False
    # The source's own calls among those the seed names as unknown.
    source_unknown_calls: tuple[UnknownToolCall, ...] = ()
    # What the fork writes on a source that did not complete.
    ending: SourceEnding | None = None

    @classmethod
    def build(
        cls,
        source: Session,
        checkpoint: dict[str, Any],
        *,
        transcript_cursor: int,
        from_application: bool = False,
        source_unknown_calls: tuple[UnknownToolCall, ...] = (),
        ending: SourceEnding | None = None,
    ) -> SuccessorSeed:
        return cls(
            checkpoint_json=canonical_durable_json_bytes(checkpoint, "seed").decode("utf-8"),
            source_instance_fingerprint=_fork_source_session_instance_fingerprint(source),
            source_run_epoch=source.run_epoch,
            source_transcript_cursor=transcript_cursor,
            from_application=from_application,
            source_unknown_calls=source_unknown_calls,
            ending=ending,
        )

    def checkpoint(self) -> dict[str, Any]:
        return json.loads(self.checkpoint_json)

    def position(self) -> dict[str, Any]:
        """The successor metadata naming this seed; part of the fork's identity."""

        return {
            "source_instance_fingerprint": self.source_instance_fingerprint,
            "source_run_epoch": self.source_run_epoch,
            "source_transcript_cursor": self.source_transcript_cursor,
            "seed_sha256": _seed_sha256(self.checkpoint()),
            **self._source_mark(),
        }

    def _source_mark(self) -> dict[str, str]:
        """Who wrote the seed, when it isn't the source's own summary."""

        return {_SEED_SOURCE_KEY: "application"} if self.from_application else {}

    def require_source(self, source: Session) -> None:
        """Refuse a source that is no longer the one the seed was built from."""

        if (
            source.status not in ROLLOVER_SOURCE_STATUSES
            or source.run_epoch != self.source_run_epoch
            or _fork_source_session_instance_fingerprint(source) != self.source_instance_fingerprint
        ):
            raise source_moved()

    @property
    def compacted_transcript_cursor(self) -> int:
        return self.checkpoint()[_SEED_CHECKPOINT_KEY]["compacted_transcript_cursor"]

    def event(self, successor: Session, *, fork_event_id: str) -> Event:
        """The event that records this seed in ``successor``; part of the fork's evidence."""

        event = Event(
            id=f"{fork_event_id}{SUCCESSOR_SEED_EVENT_SUFFIX}",
            type=EventType.SESSION_CHECKPOINTED,
            session_id=successor.id,
            timestamp=successor.created_at,
            agent_name=successor.agent_name,
            environment_name=successor.environment_name,
            payload=_seed_event_payload(
                self.compacted_transcript_cursor, self.source_transcript_cursor, self._source_mark()
            ),
        )
        return event_with_runtime_envelope_authority(
            event_with_runtime_generated_id(event), "session_id"
        )


def source_moved() -> SessionRunFenced:
    return SessionRunFenced(
        "The source session changed while it was rolled over; no successor was "
        "created. Roll it over again from where it is now."
    )


def _seed_event_payload(
    compacted_transcript_cursor: int | None,
    source_transcript_cursor: int | None,
    source_mark: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "checkpoint": _SEED_CHECKPOINT_KEY,
        "reason": SESSION_ROLLOVER_CHECKPOINT_REASON,
        "compacted_transcript_cursor": compacted_transcript_cursor,
        "source_transcript_cursor": source_transcript_cursor,
        **source_mark,
    }


def _position(fork: Session) -> Mapping[str, Any]:
    position = fork.metadata.get(SESSION_ROLLOVER_METADATA_KEY)
    return position if isinstance(position, Mapping) else {}


def split_successor_seed_evidence(
    fork: Session,
    relationship: SessionForkProfileRelationship,
    events: tuple[Event, ...],
) -> tuple[Event, ...]:
    """Validate a trailing seed event and return the fork's other evidence."""

    if not events or events[-1].type != EventType.SESSION_CHECKPOINTED:
        return events
    seed_event = events[-1]
    position = _position(fork)
    if (
        seed_event.id != f"{relationship.fork_event_id}{SUCCESSOR_SEED_EVENT_SUFFIX}"
        or seed_event.session_id != fork.id
        or seed_event.timestamp != fork.created_at
        or relationship.copy_checkpoint
        or relationship.transcript_cursor is None
        or relationship.source_run_epoch != position.get("source_run_epoch")
        or seed_event.payload
        != _seed_event_payload(
            relationship.transcript_cursor,
            position.get("source_transcript_cursor"),
            {_SEED_SOURCE_KEY: position[_SEED_SOURCE_KEY]} if _SEED_SOURCE_KEY in position else {},
        )
    ):
        raise ValueError("Successor seed evidence conflicts with its fork.")
    return events[:-1]


def is_successor_seed(fork: Session, checkpoint: Mapping[str, Any]) -> bool:
    """Whether ``checkpoint`` holds the seed the successor's metadata names and no more."""

    seed = {k: v for k, v in checkpoint.items() if k != CHECKPOINT_SCHEMA_VERSION_KEY}
    return set(seed) == {_SEED_CHECKPOINT_KEY} and _seed_sha256(seed) == _position(fork).get(
        "seed_sha256"
    )


def started_by_an_earlier_release(successor: Session) -> bool:
    """Whether a rollover that wrote the seed after the fork started ``successor``.

    Its metadata names no source instance; ``SuccessorSeed.position`` always does.
    """

    position = _position(successor)
    return bool(position) and "source_instance_fingerprint" not in position


def _seed_sha256(checkpoint: dict[str, Any]) -> str:
    return sha256(canonical_durable_json_bytes(checkpoint, "seed")).hexdigest()
