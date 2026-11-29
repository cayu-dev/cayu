"""``CayuApp`` entrance that rolls a long-lived session over into a fresh successor."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_record,
    require_clean_nonblank,
)
from cayu.context._rollover_seed import successor_context_seed
from cayu.context.base import _COMPACTION_CHECKPOINT_KEY
from cayu.events import Event, EventType
from cayu.runtime._checkpoint_store import load_runtime_session_checkpoint_snapshot
from cayu.runtime.application_lifecycle import _admitted_entrance
from cayu.sessions._checkpoint_secret_validation import require_secret_free_durable_object
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.requests import ForkSessionRequest
from cayu.sessions.rollover import (
    SESSION_ROLLOVER_CHECKPOINT_REASON,
    SESSION_ROLLOVER_DEFAULT_MAX_SUMMARY_CHARS,
    SESSION_ROLLOVER_METADATA_KEY,
    SessionRollover,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp


class SessionRolloverEntrances:
    @_admitted_entrance
    async def roll_over_session(
        self: CayuApp,
        session_id: str,
        *,
        successor_session_id: str | None = None,
        max_summary_chars: int = SESSION_ROLLOVER_DEFAULT_MAX_SUMMARY_CHARS,
    ) -> SessionRollover:
        """Start a fresh successor of a completed session from its context summary.

        The source must be ``completed`` and must not be waiting on anything: an
        approval, a person's answer, a tool round or a sleep. Its agent must use
        ``CheckpointCompactionContextPolicy`` or ``AdaptiveCompactionContextPolicy``
        and its checkpoint must hold a compaction summary (``compact_session`` makes one). The successor is an
        ordinary fork with the source's agent, execution profile, labels, task and
        budget lineage that keeps only the source's system prefix (and, under
        size-based compaction, its original user task). Its ``context_compaction``
        checkpoint starts from the source's summary followed by the source messages
        after that summary, so the model sees the same history in far fewer
        messages.

        The source is left as it was. A successor belongs to the source's exact
        position (run epoch, transcript length and summary): calling again from the
        same position returns the same successor, while a rollover after the source
        moved on starts a new one. Reusing a ``successor_session_id`` from another
        position is refused as a fork conflict.
        """

        public_source_id = require_clean_nonblank(session_id, "session_id")
        source_id = await self._resolve_public_session_id(public_source_id)
        source, checkpoint = await load_runtime_session_checkpoint_snapshot(
            self._runtime_session_store, source_id
        )
        if source.status is not SessionStatus.COMPLETED:
            raise ValueError(
                "Only a completed session can be rolled over; this one is "
                f"{source.status.value}. Resume or settle it first."
            )
        await self._session_fork.preflight_source(source_id)
        await self._session_fork.preflight_fork_source_checkpoint_state(source, checkpoint)
        transcript = await self.session_store.load_transcript_snapshot(source_id)
        seed = successor_context_seed(
            self._get_registered_agent(source.agent_name).context_policy,
            [record.message for record in transcript.records],
            checkpoint,
            max_summary_chars=max_summary_chars,
        )
        require_secret_free_durable_object(
            seed.checkpoint,
            redactor=self._secret_redactor,
            field_name="successor checkpoint",
        )
        # The fork request, and so a generated successor id, names the source's
        # position and the exact seed, so a successor never stands for another one.
        position = {
            "source_run_epoch": source.run_epoch,
            "source_transcript_cursor": transcript.cursor,
            "seed_sha256": sha256(
                canonical_durable_json_bytes(seed.checkpoint, "seed")
            ).hexdigest(),
        }
        forked: Event | None = None
        async for event in self.fork_session(
            ForkSessionRequest(
                source_session_id=public_source_id,
                session_id=successor_session_id,
                transcript_cursor=seed.transcript_cursor,
                copy_checkpoint=False,
                metadata={SESSION_ROLLOVER_METADATA_KEY: position},
            )
        ):
            if event.type == EventType.SESSION_FORKED:
                forked = event
        if forked is None:
            raise RuntimeError("The successor fork ended without a session.forked event.")
        successor_id = await self._resolve_public_session_id(forked.session_id)
        current = await self.session_store.load(source_id)
        if (
            current is None
            or current.run_epoch != source.run_epoch
            or current.status is not SessionStatus.COMPLETED
            or await self.session_store.load_transcript_cursor(source_id) != transcript.cursor
        ):
            raise SessionRunFenced(
                "The source session changed while it was rolled over; its successor "
                f"{forked.session_id} was not seeded. Roll it over again from where it is now."
            )
        successor, successor_checkpoint = await load_runtime_session_checkpoint_snapshot(
            self._runtime_session_store, successor_id
        )
        if successor_checkpoint is None or _COMPACTION_CHECKPOINT_KEY not in successor_checkpoint:
            await self._seed_successor(
                successor, seed.checkpoint, transcript_cursor=transcript.cursor
            )
        return SessionRollover(
            source_session_id=source_id,
            successor_session_id=successor_id,
            transcript_cursor=seed.transcript_cursor,
            summarized_through=seed.summarized_through,
            carried_message_count=seed.carried_message_count,
            summary_chars=seed.summary_chars,
        ).with_session_ids(self.project_session_id_for_exposure)

    async def _seed_successor(
        self: CayuApp,
        successor: Session,
        seed: dict[str, Any],
        *,
        transcript_cursor: int,
    ) -> None:
        compaction = seed[_COMPACTION_CHECKPOINT_KEY]

        def install_seed(
            _session: Session,
            current: dict[str, Any] | None,
        ) -> dict[str, Any]:
            updated = {} if current is None else copy_durable_record(current, "checkpoint")
            updated[_COMPACTION_CHECKPOINT_KEY] = copy_durable_record(compaction, "seed")
            return updated

        event = Event(
            type=EventType.SESSION_CHECKPOINTED,
            session_id=successor.id,
            agent_name=successor.agent_name,
            environment_name=successor.environment_name,
            payload={
                "checkpoint": _COMPACTION_CHECKPOINT_KEY,
                "reason": SESSION_ROLLOVER_CHECKPOINT_REASON,
                "compacted_transcript_cursor": compaction["compacted_transcript_cursor"],
                "source_transcript_cursor": transcript_cursor,
            },
        )
        events = self._event_writer.prepare_many([event])
        await self._runtime_session_store.publish_checkpoint_and_events(
            successor.id,
            checkpoint_transform=install_seed,
            events=events,
            expected_statuses={SessionStatus.COMPLETED},
            expected_run_epoch=successor.run_epoch,
            expected_transcript_cursor=compaction["compacted_transcript_cursor"],
        )
        await self._event_writer.fan_out_persisted(events)
