"""``CayuApp`` entrance that rolls a long-lived session over into a fresh successor."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_record,
    require_clean_nonblank,
)
from cayu.context._rollover_seed import (
    SuccessorContextFit,
    SuccessorContextSeed,
    successor_context_fit,
    successor_context_seed,
)
from cayu.context.base import _COMPACTION_CHECKPOINT_KEY, ContextBuildError
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.providers.base import ModelRequest
from cayu.runtime._checkpoint_store import load_runtime_session_checkpoint_snapshot
from cayu.runtime._context_request import agent_request_options, runtime_context_request
from cayu.runtime._model_execution_selection import _session_agent_spec
from cayu.runtime.application_lifecycle import _admitted_entrance
from cayu.sessions._checkpoint_secret_validation import require_secret_free_durable_object
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.requests import CompactSessionRequest, ForkSessionRequest
from cayu.sessions.rollover import (
    SESSION_ROLLOVER_CHECKPOINT_REASON,
    SESSION_ROLLOVER_METADATA_KEY,
    SessionRollover,
    SuccessorContextTooLarge,
)
from cayu.sessions.transcript_queries import TranscriptSnapshot

if TYPE_CHECKING:
    from cayu.applications import CayuApp


class SessionRolloverEntrances:
    @_admitted_entrance
    async def roll_over_session(
        self: CayuApp,
        session_id: str,
        *,
        successor_session_id: str | None = None,
    ) -> SessionRollover:
        """Start a fresh successor of a completed session from its context summary.

        The source must be ``completed`` and must not be waiting on anything: an
        approval, a person's answer, a tool round or a sleep. Its agent must use
        ``CheckpointCompactionContextPolicy`` or ``AdaptiveCompactionContextPolicy``
        and its checkpoint must hold a compaction summary (``compact_session`` makes
        one). The successor is an ordinary fork with the source's agent, execution
        profile, labels, task and budget lineage that keeps only the source's system
        prefix (and, under size-based compaction, its original user task). Its
        ``context_compaction`` checkpoint starts from the source's summary followed by
        the source messages after that summary, so the model sees the same history in
        far fewer messages.

        The seed must fit what the successor's first request may hold before its
        policy would compact it (``successor_context_fit``): under
        ``AdaptiveCompactionContextPolicy`` the trigger worked out from the model's
        context window and reply reserve, under size-based
        ``CheckpointCompactionContextPolicy`` its fixed trigger. When it doesn't, the
        source is compacted first (``compact_session``) and the seed built again from
        the new summary; when it still doesn't, ``SuccessorContextTooLarge`` names the
        bound and where it comes from. Turn-based selection sets no bound, and the
        result's ``context_bound_tokens`` is then ``None``.

        Apart from that compaction the source is left as it was. A successor belongs
        to the source's exact position (run epoch, transcript length and summary):
        calling again from the same position returns the same successor, while a
        rollover after the source moved on starts a new one. Reusing a
        ``successor_session_id`` from another position is refused as a fork conflict.
        """

        public_source_id = require_clean_nonblank(session_id, "session_id")
        source_id = await self._resolve_public_session_id(public_source_id)
        source, transcript, seed, fit = await self._rollover_seed(source_id)
        compacted = False
        if fit is not None and not fit.fits:
            # The successor would start past what its policy lets a request hold, and
            # its seed alone can't be compacted there. Compact the source the way the
            # policy compacts, then build the seed again from the new summary.
            compaction_error: ContextBuildError | None = None
            before = seed.checkpoint
            try:
                async for _event in self.compact_session(
                    CompactSessionRequest(
                        session_id=public_source_id,
                        idempotency_key=await self._rollover_compaction_key(
                            source_id, source, transcript.cursor
                        ),
                        expected_run_epoch=source.run_epoch,
                        expected_transcript_cursor=transcript.cursor,
                    )
                ):
                    pass
            except ContextBuildError as error:
                # Compaction refuses a result it can't fit either; what it kept is
                # durable, so check the seed again either way.
                compaction_error = error
            compacted = True
            source, transcript, seed, fit = await self._rollover_seed(source_id)
            if fit is not None and not fit.fits:
                if compaction_error is not None:
                    outcome = "Compacting the session first failed (see the cause)."
                elif seed.checkpoint == before:
                    outcome = (
                        "Compacting the session first changed nothing: the policy found "
                        "nothing more it could compact."
                    )
                else:
                    outcome = (
                        "Compacting the session first did not bring it under: its summary "
                        "and the messages the policy keeps verbatim are too long for that "
                        "bound."
                    )
                raise SuccessorContextTooLarge(
                    f"The successor would start at {fit.input_tokens} input tokens "
                    f"(read as {fit.reading}), at or over its bound of {fit.bound_tokens}: "
                    f"{fit.basis}. {outcome} Use a compactor with a smaller summary bound, "
                    "keep less recent context verbatim, or run the agent on a model with a "
                    "larger context window."
                ) from compaction_error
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
            compacted_source=compacted,
            context_tokens=None if fit is None else fit.input_tokens,
            context_bound_tokens=None if fit is None else fit.bound_tokens,
            context_bound_source=None if fit is None else fit.bound_source,
        ).with_session_ids(self.project_session_id_for_exposure)

    async def _rollover_compaction_key(
        self: CayuApp, source_id: str, source: Session, transcript_cursor: int
    ) -> str:
        """The idempotency key for a rollover's compaction of the source.

        A call that repeats one still running from the same source position reuses
        its key and joins it. A rollover only compacts when the seed doesn't fit, so
        a finished compaction at this position either failed or left the seed too
        large; a retry gets a new key and compacts again instead of replaying that
        outcome. One that helped is never repeated: the seed then fits.
        """

        base = f"{SESSION_ROLLOVER_CHECKPOINT_REASON}:{source.run_epoch}:{transcript_cursor}"
        attempt = 1
        while True:
            key = base if attempt == 1 else f"{base}:{attempt}"
            record = await self.session_store.load_session_operation(source_id, key)
            if not isinstance(record, dict) or record.get("status") == "running":
                return key
            attempt += 1

    async def _rollover_seed(
        self: CayuApp, source_id: str
    ) -> tuple[Session, TranscriptSnapshot, SuccessorContextSeed, SuccessorContextFit | None]:
        """Load a completed source, build its successor's seed and check it fits."""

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
        messages = [record.message for record in transcript.records]
        registered_agent = self._get_registered_agent(source.agent_name)
        seed = successor_context_seed(registered_agent.context_policy, messages, checkpoint)
        try:
            provider = self._get_registered_provider(source.provider_name).provider
        except KeyError:
            provider = None
        # The session fixes the model and provider; everything else the adapter's
        # output cap reads (provider options and thinking) is the registered agent's,
        # as for the session's own requests and explicit compaction.
        agent = _session_agent_spec(registered_agent=registered_agent, session=source)
        request_options = agent_request_options(registered_agent.spec)

        async def count_input_tokens(context_messages: list[Message]) -> int | None:
            # Tools are left out, so this counts no more than the successor's request.
            if provider is None:
                return None
            counted = await provider.count_input_tokens(
                ModelRequest(
                    model=agent.model,
                    messages=context_messages,
                    options=dict(request_options),
                )
            )
            return None if counted is None else counted.input_tokens

        fit = await successor_context_fit(
            registered_agent.context_policy,
            runtime_context_request(
                provider=provider,
                request_options=request_options,
                agent=agent,
                session=source,
                messages=messages[: seed.transcript_cursor],
                step=1,
                count_input_tokens=count_input_tokens,
            ),
            seed,
        )
        return source, transcript, seed, fit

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
