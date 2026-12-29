"""``CayuApp`` entrance that rolls a long-lived session over into a fresh successor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cayu._validation import require_clean_nonblank, require_durable_nonblank
from cayu.context._rollover_seed import (
    NoSummaryToCarry,
    SuccessorContextFit,
    SuccessorContextSeed,
    successor_context_fit,
    successor_context_seed,
)
from cayu.context.base import ContextBuildError
from cayu.deadlines import current_execution_deadline, effective_deadline
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import ModelRequest
from cayu.runtime._checkpoint_store import load_runtime_session_checkpoint_snapshot
from cayu.runtime._context_request import agent_request_options, runtime_context_request
from cayu.runtime._interruption_coordinator import _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY
from cayu.runtime._model_execution_selection import _session_agent_spec
from cayu.runtime._own_ending import superseded_record
from cayu.runtime._rollover_source import (
    read_below,
    require_work_not_elsewhere,
    source_refusal,
    unknown_calls_of,
)
from cayu.runtime._session_fork import generated_fork_session_id
from cayu.runtime._session_request_boundary import prepare_fork_session_request_with_identity
from cayu.runtime._task_execution_admission import require_unretired_task_session_identity
from cayu.runtime._transcript_view import (
    DurableTranscript,
    checkpoint_projection_cursor,
    model_transcript_view,
)
from cayu.runtime.application_lifecycle import _admitted_entrance
from cayu.sessions._abandonment_checkpoint import (
    ABANDONED_SESSION_CHECKPOINT_KEY,
    SessionPosition,
)
from cayu.sessions._checkpoint_secret_validation import require_secret_free_durable_object
from cayu.sessions._source_ending import ENDED_FOR_ANOTHER_STATUSES, SourceEnding
from cayu.sessions._successor_seed import SuccessorSeed, started_by_an_earlier_release
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.forks import ForkRequestConflict, session_fork_profile_relationship
from cayu.sessions.records import Session
from cayu.sessions.requests import (
    CompactSessionRequest,
    ForkSessionRequest,
    bind_successor_seed,
)
from cayu.sessions.rollover import (
    ROLLOVER_SOURCE_STATUSES,
    SESSION_ROLLOVER_CHECKPOINT_REASON,
    SESSION_ROLLOVER_METADATA_KEY,
    SessionRollover,
    SuccessorContextTooLarge,
    UnknownToolCall,
)
from cayu.sessions.transcript_queries import TranscriptSnapshot

if TYPE_CHECKING:
    from cayu.applications import CayuApp


def _over_bound(fit: SuccessorContextFit) -> str:
    return (
        f"The successor would start at {fit.input_tokens} input tokens (read as "
        f"{fit.reading}), at or over its bound of {fit.bound_tokens}: {fit.basis}."
    )


@dataclass(frozen=True, slots=True)
class _Plan:
    """The fork that starts one successor, from one reading of its source.

    ``exists`` is true when that very fork already started ``successor_id``.
    ``closed`` is true when the source was closed for good, so nothing can compact it.
    """

    source: Session
    transcript: TranscriptSnapshot
    kept_messages: tuple[Message, ...]
    context: SuccessorContextSeed
    request: ForkSessionRequest
    successor_id: str
    exists: bool
    unknown_calls: tuple[UnknownToolCall, ...]
    closed: bool


def _started_by_request(
    taken: Session | None,
    successor_id: str,
    source_id: str,
    request_sha256s: tuple[str, ...],
    *,
    cause: Exception | None = None,
) -> bool:
    """Whether the fork request with one of these digests started ``taken``.

    ``taken`` is the session stored under ``successor_id``, or None. Raises
    ``ForkRequestConflict`` when anything else started it. Only the digest its fork
    stored is compared, which never changes: the session may have run, been compacted
    or been closed since.
    """

    if taken is None:
        return False
    try:
        relationship = session_fork_profile_relationship(taken)
    except ValueError:
        relationship = None
    if (
        relationship is not None
        and relationship.source_session_id == source_id
        and relationship.request_sha256 in request_sha256s
    ):
        return True
    if taken.parent_session_id == source_id and started_by_an_earlier_release(taken):
        raise ForkRequestConflict(
            f"Session {successor_id} was started from this source by a rollover of "
            "an earlier release, which may have ended before it wrote the summary there. "
            "It was left as it is. Read it to decide whether to use it, or roll the source "
            "over again with another successor id."
        ) from cause
    raise ForkRequestConflict(
        f"Session {successor_id} already exists and was not started by "
        "this rollover: the source has moved on since, or the seed or metadata "
        "differs. It was left as it is. Send what it was started with to get it "
        "back, or use another successor id."
    ) from cause


class SessionRolloverEntrances:
    @_admitted_entrance
    async def roll_over_session(
        self: CayuApp,
        session_id: str,
        *,
        successor_session_id: str | None = None,
        seed: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SessionRollover:
        """Start a fresh successor of an ended session from its summary or your seed.

        The source must be ``completed``, ``failed`` or ``interrupted`` and must not be
        waiting on anything: an approval, a person's answer, a tool round or a sleep.
        One that didn't complete must have no open model request and no unread message
        either, and every session below it must have ended, except forks. An interrupted
        one that still keeps a sandbox is closed first (``close_session``). Such a source
        is closed for good in the write that starts the successor: any start of it, and
        another successor, raise ``SessionClosedConflict``, naming the first one. A session
        below it that has ended can still be resumed by hand. The successor's context and
        the result's ``unknown_tool_calls`` name the calls of unknown outcome that a closed
        source, or a closed session below it, has left. A session that ``run_once`` followed
        with another attempt raises ``SessionClosedConflict``, and one that was rolled over
        gets no further attempt. The source's agent must use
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

        ``seed`` replaces the summary with text the application wrote, so the source
        needs none and no model is called. It stands where the summary would, in the
        user message after what the successor keeps, under lines that say the
        application handed it over and no user wrote it; it is never a transcript
        message. It must fit the same bound, but one too large is refused at once,
        since compacting the source can't shorten it. Like a summary, a seed holding a
        workload secret is refused, not redacted: the model would otherwise start from
        a text nobody checked. ``metadata`` is the successor's own session metadata.

        Apart from that compaction and that closing the source is left as it was. A successor belongs
        to the source's exact position (its instance, run epoch, transcript length and
        summary, or your seed) and is created together with its context, so it never
        exists without it:
        calling again from the same position returns the same successor, while a
        rollover after the source moved on starts a new one. Reusing a
        ``successor_session_id`` from another position, or with another seed or other
        metadata, raises ``ForkRequestConflict`` before anything is counted or compacted.
        """

        public_source_id = require_clean_nonblank(session_id, "session_id")
        if seed is not None:
            seed = require_durable_nonblank(seed, "seed")
        if metadata and SESSION_ROLLOVER_METADATA_KEY in metadata:
            raise ValueError(f"Cayu writes the {SESSION_ROLLOVER_METADATA_KEY} metadata itself.")
        source_id, store_resolved_id = await self._resolve_public_session_authority(
            public_source_id
        )

        async def plan() -> _Plan:
            return await self._plan_rollover(
                source_id,
                public_source_id=public_source_id,
                store_resolved_id=store_resolved_id,
                successor_session_id=successor_session_id,
                seed=seed,
                metadata=metadata or {},
            )

        planned = await plan()
        fit = await self._successor_fit(planned)
        compacted = False
        while not planned.exists and fit is not None and not fit.fits:
            if seed is not None:
                raise SuccessorContextTooLarge(
                    f"{_over_bound(fit)} Compacting the source can't shorten a seed the "
                    "application wrote: give a shorter one, or run the agent on a model with a "
                    "larger context window."
                )
            if planned.closed:
                raise SuccessorContextTooLarge(
                    f"{_over_bound(fit)} The source is closed for good, so it can't be compacted: "
                    "give the successor a shorter seed of your own, or run the agent on a model "
                    "with a larger context window."
                )
            # The successor would start past what its policy lets a request hold, and
            # its seed alone can't be compacted there. Compact the source the way the
            # policy compacts, then build the seed again from the new summary.
            before = planned
            compaction_key = await self._rollover_compaction_key(
                source_id, before.source, before.transcript.cursor
            )
            # An identical call may have compacted the source since it was read. Look
            # again after choosing the key: one that ends later still is joined by it.
            planned = await plan()
            if planned.request != before.request:
                fit = await self._successor_fit(planned)
                continue
            compaction_error: ContextBuildError | None = None
            try:
                async for _event in self.compact_session(
                    CompactSessionRequest(
                        session_id=public_source_id,
                        idempotency_key=compaction_key,
                        expected_run_epoch=before.source.run_epoch,
                        expected_transcript_cursor=before.transcript.cursor,
                    )
                ):
                    pass
            except ContextBuildError as error:
                # Compaction refuses a result it can't fit either; what it kept is
                # durable, so check the seed again either way.
                compaction_error = error
            compacted = True
            planned = await plan()
            fit = await self._successor_fit(planned)
            if not planned.exists and fit is not None and not fit.fits:
                if compaction_error is not None:
                    outcome = "Compacting the session first failed (see the cause)."
                elif planned.context.checkpoint == before.context.checkpoint:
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
                    f"{_over_bound(fit)} {outcome} Use a compactor with a smaller summary bound, "
                    "keep less recent context verbatim, or run the agent on a model with a "
                    "larger context window."
                ) from compaction_error
            break
        # The fork answers a race for the id: the successor this same request started, or a
        # conflict.
        successor_id = await self._fork_successor(planned.request)
        context = planned.context
        return SessionRollover(
            source_session_id=source_id,
            successor_session_id=successor_id,
            transcript_cursor=context.transcript_cursor,
            summarized_through=context.summarized_through,
            carried_message_count=context.carried_message_count,
            summary_chars=context.summary_chars,
            compacted_source=compacted,
            seed_source="summary" if seed is None else "application",
            context_tokens=None if fit is None else fit.input_tokens,
            context_bound_tokens=None if fit is None else fit.bound_tokens,
            context_bound_source=None if fit is None else fit.bound_source,
            unknown_tool_calls=planned.unknown_calls,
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

    async def _fork_successor(self: CayuApp, request: ForkSessionRequest) -> str:
        """Create the successor, or replay the fork that created it."""

        successor_id = None
        async for event in self.fork_session(request):
            if event.type == EventType.SESSION_FORKED:
                successor_id = await self._resolve_public_session_id(event.session_id)
        if successor_id is None:
            raise RuntimeError("The successor fork ended without a session.forked event.")
        return successor_id

    async def _plan_rollover(
        self: CayuApp,
        source_id: str,
        *,
        public_source_id: str,
        store_resolved_id: str | None,
        successor_session_id: str | None,
        seed: str | None,
        metadata: dict[str, Any],
    ) -> _Plan:
        """Read the source and say which fork starts its successor, changing nothing.

        Calls no provider. Refuses a source that can't be rolled over, a seed holding a
        workload secret and a successor id that another request already used.
        """

        # The successor is read before the source: a call like this one compacts the
        # source, if at all, before it creates the successor, so a successor seen here
        # is never compared with a seed from before that compaction.
        taken = (
            None
            if successor_session_id is None
            else await self.session_store.load(successor_session_id)
        )
        # Read before all else, so whatever happens to the source from here on shows in the
        # write that ends it.
        latest = await self.session_store.query_events(
            EventQuery(session_id=source_id, order_by=EventOrder.SEQUENCE_DESC, limit=1)
        )
        source, checkpoint = await load_runtime_session_checkpoint_snapshot(
            self._runtime_session_store, source_id
        )
        if (
            source.status in ENDED_FOR_ANOTHER_STATUSES
            and not self.session_store.supports_fork_source_ending
        ):
            raise ValueError(
                "This SessionStore can only roll over a completed session: it can't end the "
                "source in the write that starts the successor (supports_fork_source_ending)."
            )
        if source.status not in ROLLOVER_SOURCE_STATUSES:
            endings = " or ".join(status.value for status in ROLLOVER_SOURCE_STATUSES)
            raise ValueError(
                f"Only a {endings} session can be rolled over; this one is "
                f"{source.status.value}. Resume or settle it first."
            )
        await self._session_fork.preflight_source(source_id)
        if checkpoint is not None and _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY in checkpoint:
            rollover_deadline = effective_deadline(
                current_execution_deadline(), source.execution_deadline
            )
            cascade_state = await self._session_fork.wait_for_source_interruption_cascade(
                source_id, deadline=rollover_deadline
            )
            if cascade_state == "none":
                latest = await self.session_store.query_events(
                    EventQuery(session_id=source_id, order_by=EventOrder.SEQUENCE_DESC, limit=1)
                )
                source, checkpoint = await load_runtime_session_checkpoint_snapshot(
                    self._runtime_session_store, source_id
                )
                if (
                    source.status in ENDED_FOR_ANOTHER_STATUSES
                    and not self.session_store.supports_fork_source_ending
                ):
                    raise ValueError(
                        "This SessionStore can only roll over a completed session: it can't end "
                        "the source in the write that starts the successor "
                        "(supports_fork_source_ending)."
                    )
                if source.status not in ROLLOVER_SOURCE_STATUSES:
                    endings = " or ".join(status.value for status in ROLLOVER_SOURCE_STATUSES)
                    raise ValueError(
                        f"Only a {endings} session can be rolled over; this one is "
                        f"{source.status.value}. Resume or settle it first."
                    )
        await self._session_fork.preflight_fork_source_checkpoint_state(source, checkpoint)
        transcript = await self.session_store.load_transcript_snapshot(source_id)
        # The summary ends at a model position; the fork still fences the durable cursor.
        view = model_transcript_view(
            DurableTranscript.from_snapshot(transcript),
            checkpoint_projection_cursor(source, checkpoint),
        )
        own_unknown = tuple(unknown_calls_of(source_id, checkpoint))
        below_refusal, unknown_below = await read_below(self, source)
        refusal = await source_refusal(self, source, checkpoint) or below_refusal
        unknown_calls = (*own_unknown, *unknown_below)
        try:
            context = successor_context_seed(
                self._get_registered_agent(source.agent_name).context_policy,
                view.messages,
                checkpoint,
                application_seed=seed,
                unknown_calls=unknown_calls,
            )
        except NoSummaryToCarry as error:
            require_work_not_elsewhere(checkpoint)
            if successor_session_id is not None:
                # Without a summary there is no request that could have started it.
                _started_by_request(taken, successor_session_id, source_id, (), cause=error)
            if refusal is not None:
                raise refusal from None
            raise
        # Before anything counts, stores or quotes the seed.
        require_secret_free_durable_object(
            context.checkpoint,
            redactor=self._secret_redactor,
            field_name="successor checkpoint",
        )
        # The fork request, and so a generated successor id, names the source's
        # position and the exact seed, so a successor never stands for another one.
        bound_seed = SuccessorSeed.build(
            source,
            context.checkpoint,
            transcript_cursor=transcript.cursor,
            from_application=seed is not None,
            source_unknown_calls=own_unknown,
            ending=(
                SourceEnding(
                    superseded_record(self),
                    SessionPosition.of(source, latest[0].sequence if latest else None),
                )
                if source.status in ENDED_FOR_ANOTHER_STATUSES
                else None
            ),
        )
        request = ForkSessionRequest(
            source_session_id=source_id,
            session_id=successor_session_id,
            transcript_cursor=context.transcript_cursor,
            copy_checkpoint=False,
            metadata={**metadata, SESSION_ROLLOVER_METADATA_KEY: bound_seed.position()},
        )
        bind_successor_seed(request, bound_seed)
        prepared = prepare_fork_session_request_with_identity(
            request,
            redactor=self._secret_redactor,
            public_authority_alias_codec=self._public_authority_alias_codec,
            store_resolved_source_session_id=store_resolved_id,
        )
        if successor_session_id is None:
            successor_id = generated_fork_session_id(prepared.request)
            taken = await self.session_store.load(successor_id)
        else:
            successor_id = successor_session_id
        try:
            exists = _started_by_request(
                taken, successor_id, source_id, prepared.accepted_request_sha256s
            )
        except ForkRequestConflict:
            # Another successor id wouldn't help where one session follows for good.
            require_work_not_elsewhere(checkpoint)
            raise
        if not exists:
            require_work_not_elsewhere(checkpoint)
            if refusal is not None:
                raise refusal
            await require_unretired_task_session_identity(
                successor_id, task_store=self._task_store, redactor=self._secret_redactor
            )
        return _Plan(
            source=source,
            transcript=transcript,
            kept_messages=view.messages[: context.transcript_cursor],
            context=context,
            request=request.model_copy(update={"source_session_id": public_source_id}),
            successor_id=successor_id,
            exists=exists,
            unknown_calls=unknown_calls,
            closed=ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {}),
        )

    async def _successor_fit(self: CayuApp, planned: _Plan) -> SuccessorContextFit | None:
        """Check a planned successor's first request; this may ask the provider to count."""

        source, seed = planned.source, planned.context
        registered_agent = self._get_registered_agent(source.agent_name)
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

        context_policy, _ = registered_agent.session_context_policies(
            provider_name=source.provider_name, provider=provider, model=source.model
        )
        return await successor_context_fit(
            context_policy,
            runtime_context_request(
                provider=provider,
                request_options=request_options,
                agent=agent,
                session=source,
                messages=list(planned.kept_messages),
                step=1,
                count_input_tokens=count_input_tokens,
            ),
            seed,
        )
