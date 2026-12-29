"""How the runtime holds a tool call for a person while its conversation goes on.

``ToolPolicyDecision.HOLD`` exists only between a tool policy and the round's plan. The plan
stores a held call as a denial with a mark that only the runtime writes, so every reader of
the round sees a call that never runs. The mark names the session of an ordinary tool-call
proposal, which asks a person and runs the call once it is approved.

The order is: the plan is stored, the proposal is created under the ID in the plan, its state
is read back, and only then does the model's result say that the call waits. A process that
dies in between leaves the ID, so whoever continues the round finds the proposal or creates it.
A stop ends that: ``_held_tool_call_stop`` says how it and the proposal agree.

The proposals of one call in one conversation (same agent, tool and arguments) have numbered
IDs, and at most one of them can still run at any time. The same call made again joins the one
that waits or was approved and isn't finished. After that one settled it gets the next number, and
a person is asked again. One that nobody here can approve any more is closed first, since another
build of the application might: the plan names it, and only once it is closed is the next one
created. When a person decided it in that moment, the call gets what became of that one instead.

``read_held_call`` says how a proposal stands now. Whether a call joins one and what the model
is told of it both follow from that, and so does what the events' readers count: only a call
that waits, is being carried out or ran is marked as held.

A held call runs in a session that isn't its conversation, so only a tool that declares
``runs_in_any_session`` can be held. The proposal has the conversation's agent, environment
name, labels, resource access, origin (as verified or as claimed), causal budget with its
limits, and the taint labels the call was held for.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from enum import StrEnum
from functools import partial
from hashlib import sha256
from typing import TYPE_CHECKING, Any, NamedTuple

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._runtime_notes import with_runtime_note
from cayu._validation import canonical_durable_json_bytes
from cayu.approvals._recorded_decision import closed_approval_decision
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.proposals import ToolCallProposalOutcome, ToolCallProposalStatus
from cayu.approvals.tools import ToolApprovalDecision
from cayu.budgets.base import BudgetLimit, inherited_causal_budget_limits
from cayu.deadlines import leave_enclosing_deadlines
from cayu.events import Event, EventType
from cayu.messages import Message, MessageRole
from cayu.resource_access import effective_bounds
from cayu.runtime._approval_support import pending_approval_expired
from cayu.runtime._held_tool_call_outcomes import remember_told, tell_outcomes
from cayu.runtime._held_tool_call_stop import (
    HELD_IN_KEY,
    REPLACES_KEY,
    forget_taken,
    record_waiting,
    taken_calls,
    was_asked,
    withdraw,
    withdrawn,
)
from cayu.runtime._tool_call_once import run_tool_call_once
from cayu.runtime._tool_call_subjects import _close, _Subject
from cayu.runtime._tool_execution import (
    APPROVED_ARGUMENTS_NOTICE,
    APPROVED_ARGUMENTS_TERMINAL_FIELD,
)
from cayu.sessions._invocation_scope import _deactivate_session_run_fence
from cayu.sessions._pending_approval_reader import (
    approval_resolution_intent_from_checkpoint,
    pending_approval_from_checkpoint,
)
from cayu.sessions._tool_call_proposal_record import (
    held_in,
    proposal_arguments_sha256,
    session_held_tool_call,
    session_tool_call_proposal,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.fork_overlays import session_metadata_in_fork_lineage
from cayu.sessions.idempotent_runs import RunOnceMismatch, RunOnceSessionDeleted
from cayu.sessions.invocation import InvocationOriginClaim, InvocationOriginTrust
from cayu.sessions.records import SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import SessionExecutionInProgress
from cayu.tools.base import _HELD_DENIAL_SOURCE, tool_pauses_session
from cayu.tools.outcomes import (
    HELD_TOOL_CALL_KEY,
    HELD_TOOL_CALL_STATUS_KEY,
    STATUSES_STILL_HELD,
)
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyResult

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.runtime._runtime_records import (
        RegisteredAgentState,
        RegisteredTool,
        ToolCallRequest,
    )
    from cayu.sessions.records import Session

HELD = _HELD_DENIAL_SOURCE
# Beside a denial of a call nobody could be asked about: its reason is the runtime's own text.
_REFUSED_KEY = "hold_refused"
_MARKS = frozenset({HELD_TOOL_CALL_KEY, HELD_TOOL_CALL_STATUS_KEY, _REFUSED_KEY, REPLACES_KEY})
_CLOSER = ResolutionActor(subject="cayu:held-tool-call", source=ResolutionActorSource.SYSTEM)
_REPLACED = "The conversation made this call again, and a later request replaces this one: "
_LAPSED = "the time to answer it was over."
_TAKEN = "The conversation that made this call was stopped or closed as a person was to be asked."
_BROKE_OFF = "it broke off before a person was asked."
_CHANGED_NOT_RUN = (
    "A person changed this call's arguments before approving it, and it didn't run with "
    "theirs or with yours."
)
_CHANGED = (
    "A person changed this call's arguments before approving it. If it ran, or still runs, it "
    "is with their arguments, not the ones you proposed."
)

# A proposal in one of these may still come to wait for a person, or is being carried out.
_AT_WORK = frozenset({SessionStatus.PENDING, SessionStatus.RUNNING, SessionStatus.INTERRUPTING})
# How a call ends without its tool being called.
_NEVER_RAN = frozenset(
    {
        ToolCallProposalStatus.BLOCKED,
        ToolCallProposalStatus.DENIED,
        ToolCallProposalStatus.EXPIRED,
        ToolCallProposalStatus.CLOSED,
    }
)
# What a proposal that can't be created raises. Anything else, such as a store that doesn't
# answer, passes, and leaves the round to be continued.
_REFUSALS = (ValueError, LookupError, PermissionError)


def is_held(result: ToolPolicyResult | None) -> bool:
    """Whether ``result`` is what a round planned for a held call, still to be settled."""

    return (
        result is not None
        and result.decision is ToolPolicyDecision.DENY
        and type(result.metadata.get(HELD_TOOL_CALL_KEY)) is str
    )


def runtime_hold_denial(result: ToolPolicyResult) -> str | None:
    """The ``denied_by`` of a denial whose text about a hold is the runtime's own, or None."""

    if is_held(result):
        status = result.metadata.get(HELD_TOOL_CALL_STATUS_KEY)
        return HELD if status in STATUSES_STILL_HELD else "tool_policy"
    return "tool_policy" if type(result.metadata.get(_REFUSED_KEY)) is str else None


def without_hold_marks(result: ToolPolicyResult) -> ToolPolicyResult:
    """A policy's own result without the runtime's marks, so that it can't forge them."""

    if _MARKS.isdisjoint(result.metadata):
        return result
    metadata = {key: value for key, value in result.metadata.items() if key not in _MARKS}
    return result.model_copy(update={"metadata": metadata})


def _refused(code: str, why: str) -> ToolPolicyResult:
    return ToolPolicyResult(
        decision=ToolPolicyDecision.DENY,
        reason=f"Not run: this call needs a person's approval, and asking for it failed: {why}",
        metadata={_REFUSED_KEY: code},
    )


def can_be_held(
    session: Session, registered_agent: RegisteredAgentState, tool_call: ToolCallRequest
) -> bool:
    """Whether the call could run later in a session of its own, and mean the same there.

    Any other call that needs a person asks for an approval in its conversation.
    """

    registered = registered_agent.tools.get(tool_call.name)
    return (
        registered is not None
        and why_never_held(registered) is None
        # Made through another tool, which waits for its result.
        and tool_call.targeted_tool_invocation is None
        # Nobody can decide a proposal of a fork.
        and not session_metadata_in_fork_lineage(session.metadata)
    )


def why_never_held(registered: RegisteredTool) -> str | None:
    """Why no call of the tool can be held, whatever the call; ``None`` when one can be."""

    # What says that a tool acts on its conversation or its workspace is believed first.
    if tool_pauses_session(registered.tool):
        return "it pauses its session"
    if registered.child_session_recovery is not None:
        return "it starts a session of its own"
    if registered.execution_requirements:
        return "it has execution requirements"
    if registered.workspace_mutation:
        return "it changes the workspace"
    if registered.tool.runs_in_any_session is not True:
        return "it doesn't declare runs_in_any_session"
    return None


class HeldCallStanding(StrEnum):
    """How the proposal of a held call stands."""

    COMING = "coming"
    """It is being created and will come to wait."""
    WAITS = "waits"
    """A person can still approve it."""
    APPROVED = "approved"
    """A person approved it. It is being carried out, or can still be, or broke off in the tool."""
    LAPSED = "lapsed"
    """Its window closed, and nothing has recorded that yet."""
    BROKE_OFF = "broke_off"
    """It stopped before a person decided. It doesn't wait, but its session can be continued."""
    SETTLED = "settled"
    """Whatever became of it, it never runs from here on."""


class HeldCallRan(StrEnum):
    """What the record of a held call says about its tool."""

    NOT_YET = "not_yet"
    """No start is recorded, and one can still come."""
    MAYBE = "maybe"
    """It was started, or ended in a way that doesn't say whether the tool did anything."""
    YES = "yes"
    """The tool returned a result that is no error."""
    NEVER = "never"
    """It ended, and the tool was not called."""


class HeldCall(NamedTuple):
    standing: HeldCallStanding
    outcome: ToolCallProposalOutcome
    ran: HeldCallRan = HeldCallRan.NOT_YET
    edited: bool = False
    """Whether a person approved it with other arguments than the model's."""


def _reads(
    standing: HeldCallStanding, outcome: ToolCallProposalOutcome, status: ToolCallProposalStatus
) -> HeldCall:
    """The call with the status its events don't tell yet."""

    return HeldCall(standing, outcome.model_copy(update={"status": status}))


async def read_held_call(app: CayuApp, session_id: str) -> HeldCall | None:
    """How the proposal ``session_id`` stands now, or None when it doesn't exist.

    The events of a proposal say that it waits until its decision was carried out, and nothing
    is written when its window closes, so this reads its checkpoint and the clock too.
    """

    call = await _read_standing(app, session_id)
    if call is None or call.standing in {HeldCallStanding.COMING, HeldCallStanding.WAITS}:
        return call
    # The decision holds changed arguments until it is carried out or its session is closed. From
    # then on the call's events, or the close, say that they were changed.
    checkpoint = await app.session_store.load_checkpoint(session_id)
    intent = approval_resolution_intent_from_checkpoint(checkpoint)
    records = await app.session_store.query_events(
        EventQuery(
            session_id=session_id,
            event_types=(
                EventType.TOOL_CALL_STARTED,
                EventType.TOOL_CALL_APPROVED,
                EventType.TOOL_CALL_COMPLETED,
                EventType.TOOL_CALL_FAILED,
                EventType.TOOL_CALL_BLOCKED,
                EventType.SESSION_FAILED,
            ),
        )
    )
    events = [record.event for record in records]
    edited = (intent is not None and intent.approved_arguments is not None) or any(
        "arguments_revision" in event.payload
        or event.payload.get(APPROVED_ARGUMENTS_TERMINAL_FIELD) is True
        or (closed_approval_decision(event) or {}).get("changed_by_approver") is True
        for event in events
    )
    return call._replace(ran=_ran(call, events), edited=edited)


def _ran(call: HeldCall, events: list[Event]) -> HeldCallRan:
    """What is stored about the tool of a call that no longer waits.

    A start is stored before the hooks and the tool, so without one the tool wasn't called. With
    one, only a refusal, or a result that says so, tells that it wasn't.
    """

    status = call.outcome.status
    if status is ToolCallProposalStatus.COMPLETED:
        return HeldCallRan.YES
    if status in _NEVER_RAN or call.standing in {
        HeldCallStanding.LAPSED,
        HeldCallStanding.BROKE_OFF,
    }:
        return HeldCallRan.NEVER
    started = any(event.type == EventType.TOOL_CALL_STARTED for event in events)
    if status is ToolCallProposalStatus.FAILED:
        return HeldCallRan.NEVER if _skipped(events, started) else HeldCallRan.MAYBE
    if call.standing is HeldCallStanding.APPROVED and not started:
        return HeldCallRan.NOT_YET
    return HeldCallRan.MAYBE


def _skipped(events: list[Event], started: bool) -> bool:
    """Whether the failure on record is one of a call whose tool was not called."""

    [*_, failed] = [event.payload for event in events if event.type == EventType.TOOL_CALL_FAILED]
    result = failed.get("result")
    structured = result.get("structured") if type(result) is dict else None
    if type(structured) is dict and structured.get("executed") is False:
        return True
    # A limit of the run ended the round before the call.
    return not started and failed.get("reason") == "limit_reached" and "limit" in failed


async def _read_standing(app: CayuApp, session_id: str) -> HeldCall | None:
    while True:
        outcome = await app.read_tool_call_proposal(session_id)
        if outcome is None:
            return None
        status = outcome.status
        waits = status is ToolCallProposalStatus.PENDING_APPROVAL
        if outcome.abandoned or not (waits or status is ToolCallProposalStatus.UNSETTLED):
            return HeldCall(HeldCallStanding.SETTLED, outcome)
        checkpoint = await app.session_store.load_checkpoint(session_id)
        approval = pending_approval_from_checkpoint(checkpoint)
        intent = approval_resolution_intent_from_checkpoint(checkpoint)
        if approval is None:
            if waits:
                # It was carried out since the events were read; they say so now.
                continue
            if outcome.decided_at is not None:
                return HeldCall(HeldCallStanding.APPROVED, outcome)
            if withdrawn(checkpoint):
                return HeldCall(HeldCallStanding.SETTLED, outcome)
            session = await app.session_store.load(session_id)
            if session is not None and session.status in _AT_WORK:
                return HeldCall(HeldCallStanding.COMING, outcome)
            if session is not None and session.status is SessionStatus.FAILED:
                # Nothing continues a failed proposal.
                return HeldCall(HeldCallStanding.SETTLED, outcome)
            return HeldCall(HeldCallStanding.BROKE_OFF, outcome)
        if intent is None:
            if pending_approval_expired(approval, app._clock()):
                return _reads(HeldCallStanding.LAPSED, outcome, ToolCallProposalStatus.EXPIRED)
            if waits:
                return HeldCall(HeldCallStanding.WAITS, outcome)
            latest = await app.read_tool_call_proposal(session_id)
            if latest is None or latest.status is not status:
                # It came to wait since the events were read.
                continue
            # Its session was stopped, and that ends the wait.
            return HeldCall(HeldCallStanding.BROKE_OFF, outcome)
        # A decision is judged at its own time, whatever the clock says now.
        if pending_approval_expired(approval, intent.pause_resolved_at or app._clock()):
            return _reads(HeldCallStanding.SETTLED, outcome, ToolCallProposalStatus.EXPIRED)
        if intent.decision is ToolApprovalDecision.DENY:
            return _reads(HeldCallStanding.SETTLED, outcome, ToolCallProposalStatus.DENIED)
        return _reads(HeldCallStanding.APPROVED, outcome, ToolCallProposalStatus.UNSETTLED)


# One that is still being created belongs to a round that is over, so it won't ask anybody.
_NOT_JOINED = frozenset({HeldCallStanding.SETTLED, HeldCallStanding.COMING})


def _why_replaced(call: HeldCall) -> str | None:
    """Why nobody here can approve the proposal any more, though it could still run elsewhere."""

    if call.standing is HeldCallStanding.LAPSED:
        # A process whose clock is behind would still take an approval.
        return _LAPSED
    if call.standing is HeldCallStanding.BROKE_OFF:
        return _BROKE_OFF
    return call.outcome.approval_refusal if call.standing is HeldCallStanding.WAITS else None


def _row(
    session: Session, registered_agent: RegisteredAgentState, call: ToolCallRequest
) -> _Subject:
    """The numbered IDs of this conversation's proposals of exactly this call."""

    agent_name = registered_agent.spec.name
    named = [session.instance_id, agent_name, call.name, proposal_arguments_sha256(call.arguments)]
    digest = sha256(canonical_durable_json_bytes(named, "held call")).hexdigest()
    return _Subject(agent_name, call.name, f"held-tool-call-{digest}-")


class HeldToolCalls:
    """Plans held calls, and creates and reads the proposals they wait as."""

    def __init__(self, app: CayuApp) -> None:
        self._app = app
        # By session ID, which names one call of one conversation: two identical calls of a
        # round ask for the same proposal at once.
        self._settling: dict[str, asyncio.Task[ToolPolicyResult]] = {}

    async def plan(
        self,
        session: Session,
        registered_agent: RegisteredAgentState,
        tool_call: ToolCallRequest,
        decided: ToolPolicyResult,
    ) -> ToolPolicyResult:
        """The denial a round stores for a call its policy holds, naming the proposal.

        With a session store that can't number it, the call asks for an approval as usual.

        The round's place in the transcript numbers a new proposal. A later round has a later
        place, so no ID is planned twice, also when its proposal was never created. Whoever
        still withdraws the calls of a round that is over, from what it read long ago, then
        can't withdraw a call of this one.
        """

        row = _row(session, registered_agent, tool_call)
        try:
            last = await row.last(self._app)
            place = await self._app.session_store.load_transcript_cursor(session.id)
        except NotImplementedError:
            return decided.model_copy(update={"decision": ToolPolicyDecision.REQUIRE_APPROVAL})
        metadata: dict[str, Any] = {}
        number = 0 if last is None else row.number(last.id) or 0
        call = None if last is None else await read_held_call(self._app, last.id)
        if last is not None and call is not None and _why_replaced(call) is not None:
            metadata[REPLACES_KEY] = last.id
        if call is None or call.standing in _NOT_JOINED or metadata:
            number = max(number, place) + 1
        metadata[HELD_TOOL_CALL_KEY] = row.session_id(number)
        return ToolPolicyResult(
            decision=ToolPolicyDecision.DENY,
            reason="Held until a person approves it.",
            metadata=metadata,
        )

    async def settle(
        self,
        session: Session,
        registered_agent: RegisteredAgentState,
        tool_call: ToolCallRequest,
        planned: ToolPolicyResult,
        *,
        taint_labels: Iterable[str],
        budget_limits: Iterable[BudgetLimit],
    ) -> ToolPolicyResult:
        """What the model is told of a held call, once its proposal exists and was read.

        This and ``settle_stopped`` are the only ways to a held call's answer. Both remember what
        it leaves open before anyone can store it, so a later turn tells how the call ended.

        Safe to repeat: the ID is in the plan. An error of the store passes, so that the round
        can be continued; a proposal that can't be created makes the call an ordinary denial.
        """

        told = await self._ask(
            session,
            registered_agent,
            tool_call,
            planned,
            taint_labels=taint_labels,
            budget_limits=budget_limits,
        )
        await remember_told(self._app.session_store, session.id, tool_call.name, told)
        return told

    async def ask(
        self,
        session: Session,
        registered_agent: RegisteredAgentState,
        tool_call: ToolCallRequest,
        planned: ToolPolicyResult,
        *,
        taint_labels: Iterable[str],
        budget_limits: Iterable[BudgetLimit],
    ) -> None:
        """Ask a person about a held call whose round stays open. ``settle`` answers it later."""

        await self._ask(
            session,
            registered_agent,
            tool_call,
            planned,
            taint_labels=taint_labels,
            budget_limits=budget_limits,
        )

    async def _ask(
        self,
        session: Session,
        registered_agent: RegisteredAgentState,
        tool_call: ToolCallRequest,
        planned: ToolPolicyResult,
        *,
        taint_labels: Iterable[str],
        budget_limits: Iterable[BudgetLimit],
    ) -> ToolPolicyResult:
        session_id = planned.metadata[HELD_TOOL_CALL_KEY]
        task = self._settling.get(session_id)
        if task is None:
            # A task of its own: a conversation that is stopped meanwhile must not leave the
            # proposal half made, where nobody could answer it.
            task = asyncio.create_task(
                self._propose(
                    session,
                    registered_agent.spec.name,
                    tool_call,
                    session_id,
                    replaces=planned.metadata.get(REPLACES_KEY),
                    taint_labels=taint_labels,
                    # What the call spends counts against the conversation's causal budget. Its
                    # own limits of a run or a session aren't about another session.
                    budget_limits=inherited_causal_budget_limits(
                        budget_limits, session.causal_budget_id
                    ),
                )
            )
            self._settling[session_id] = task
            task.add_done_callback(lambda done: self._settled(session_id, done))
        return await asyncio.shield(task)

    async def settle_stopped(
        self, session: Session, tool_name: str, planned: ToolPolicyResult
    ) -> ToolPolicyResult | None:
        """What became of a held call whose round a stop closed, or None: nobody was asked.

        After None nobody is asked later either. The round must be marked as closed before.
        """

        told = await self._stopped_answer(planned)
        if told is not None:
            await remember_told(self._app.session_store, session.id, tool_name, told)
        return told

    async def _stopped_answer(self, planned: ToolPolicyResult) -> ToolPolicyResult | None:
        planned_id = planned.metadata[HELD_TOOL_CALL_KEY]
        call = await self._read_stopped(planned_id)
        if call is not None:
            return None if _nobody_asked(call) else _told(call)
        # The call may have joined the one it was to replace.
        replaced_id = planned.metadata.get(REPLACES_KEY)
        if replaced_id is None:
            return None
        call = await self._read_stopped(replaced_id)
        if (
            call is None
            or _nobody_asked(call)
            or _nobody_answered(call)
            or _why_replaced(call) is not None
        ):
            return None
        return _told(call)

    async def tell(
        self, session: Session, checkpoint: dict[str, Any], messages: list[Message]
    ) -> dict[str, Any]:
        """Begin the turn's last message of the user with how held calls ended.

        Returns the checkpoint that admits the turn, without the calls that the note tells.
        """

        users = [index for index, each in enumerate(messages) if each.role is MessageRole.USER]
        if not users:
            return checkpoint
        note, checkpoint = await tell_outcomes(checkpoint, partial(self.outcomes, session))
        if note is not None:
            messages[users[-1]] = with_runtime_note(messages[users[-1]], note)
        return checkpoint

    async def outcomes(self, session: Session, untold: Mapping[str, str]) -> dict[str, str | None]:
        """How each of these ended, in the words of its result, by the proposal's ID.

        A call that can still run, or be asked about again, isn't in it. ``session`` may go on
        from the one that held the call, for somebody else. What its own access doesn't let it
        read is None at once, as a deleted one is, so not even whether the call ended is learned.
        """

        ended: dict[str, str | None] = {}
        may_read = await self._reads_of(session)
        for session_id in untold:
            held = await self._app.session_store.load(session_id)
            readable = held is not None and may_read(held.labels)
            call = await read_held_call(self._app, session_id) if readable else None
            if call is None:
                ended[session_id] = None
            elif call.standing in {HeldCallStanding.SETTLED, HeldCallStanding.LAPSED}:
                told = _told(call).reason
                assert told is not None
                ended[session_id] = told
        return ended

    async def withdraw_taken(self, conversation_id: str) -> bool:
        """Ask nobody any more for the calls that a stop or a close took with their round.

        False if one just came to wait and its worker is still ending its run. That worker then
        withdraws it, and it stays on record in case the worker is lost.
        """

        store = self._app.session_store
        taken = taken_calls(await store.load_checkpoint(conversation_id))
        done = {each for each in taken if await self._withdraw_taken(each)}
        if done:
            await forget_taken(store, conversation_id, done)
        return len(done) == len(taken)

    async def before_turn(
        self, conversation_id: str, checkpoint: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """The conversation's checkpoint, once nobody can approve a call of a round it lost.

        No turn starts before that: a sweep finds the calls of an interrupted or closed
        conversation, but not of one that a turn completed. That takes as long as the worker
        needs to end the proposal's run. A lost worker is waited for only until the store can
        say that it is lost, so for its execution lease at most.
        """

        store = self._app.session_store
        if not taken_calls(checkpoint):
            return checkpoint
        if not await self.withdraw_taken(conversation_id):
            for each in taken_calls(await store.load_checkpoint(conversation_id)):
                if (proposal := await store.load(each)) is not None:
                    await self._app._reconcile_orphaned_session(proposal)
            if not await self.withdraw_taken(conversation_id):
                raise SessionStatusConflict(
                    "A tool call of this session was about to wait for a person's approval when "
                    "the session was stopped, and it can't be withdrawn yet. Nothing was "
                    "started; try again in a moment."
                )
        return await store.load_checkpoint(conversation_id)

    async def _withdraw_taken(self, session_id: str) -> bool:
        """Whether nobody can approve the call from here on. An answer it already has counts."""

        store = self._app.session_store
        await withdraw(store, session_id)
        if not await was_asked(store, session_id):
            return True
        call = await read_held_call(self._app, session_id)
        if call is not None and call.standing is HeldCallStanding.WAITS:
            with suppress(RunOnceSessionDeleted):
                await _close(self._app, session_id, _TAKEN, closed_by=_CLOSER)
            call = await read_held_call(self._app, session_id)
        return call is None or call.standing is not HeldCallStanding.WAITS

    async def _reads_of(self, session: Session) -> Callable[[Mapping[str, str]], bool]:
        binding = session.invocation.resource_access
        if binding is None:
            return lambda labels: True
        try:
            bounds = await effective_bounds(binding, self._app.resource_access_policy)
        except ResourceAccessDenied:
            return lambda labels: False
        return bounds.matches

    async def _read_stopped(self, session_id: str) -> HeldCall | None:
        call = await read_held_call(self._app, session_id)
        if call is None or not _nobody_asked(call):
            return call
        await withdraw(self._app.session_store, session_id)
        return await read_held_call(self._app, session_id)

    def _settled(self, session_id: str, task: asyncio.Task[ToolPolicyResult]) -> None:
        self._settling.pop(session_id, None)
        if not task.cancelled():
            # Whoever waited has it; nobody may be left waiting.
            task.exception()

    async def _propose(
        self,
        session: Session,
        agent_name: str,
        tool_call: ToolCallRequest,
        session_id: str,
        *,
        replaces: str | None,
        taint_labels: Iterable[str],
        budget_limits: tuple[BudgetLimit, ...],
    ) -> ToolPolicyResult:
        try:
            return await self._create(
                session,
                agent_name,
                tool_call,
                session_id,
                replaces=replaces,
                taint_labels=taint_labels,
                budget_limits=budget_limits,
            )
        finally:
            # Its run has let go now, also when an error came after the approval was stored.
            await self._agree(session.id, session_id)
            if replaces is not None:
                await self._agree(session.id, replaces)

    async def _agree(self, conversation_id: str, session_id: str) -> None:
        """Agree with the conversation on a call that came to wait: it does, or it's withdrawn.

        A call that a person decided meanwhile is neither.
        """

        store = self._app.session_store
        if not await was_asked(store, session_id):
            return
        # The conversation's run may be over, and another worker may own the session by now.
        # This task has a context of its own, and nothing of that run follows in it.
        for each in (conversation_id, session_id):
            _deactivate_session_run_fence(each)
        call = await read_held_call(self._app, session_id)
        waits = call is not None and call.standing is HeldCallStanding.WAITS
        if not await record_waiting(store, conversation_id, session_id, waits=waits):
            await self.withdraw_taken(conversation_id)

    async def _create(
        self,
        session: Session,
        agent_name: str,
        tool_call: ToolCallRequest,
        session_id: str,
        *,
        replaces: str | None,
        taint_labels: Iterable[str],
        budget_limits: tuple[BudgetLimit, ...],
    ) -> ToolPolicyResult:
        # A person may answer long after this turn's own time is over.
        leave_enclosing_deadlines()
        held = held_in(session, taint_labels)
        existing = await self._app.session_store.load(session_id)
        if existing is None and replaces is not None:
            earlier = await self._replace(replaces)
            if earlier is None:
                return _deleted(replaces)
            if earlier.standing is HeldCallStanding.COMING:
                # Another process continues it, so this call joins it.
                session_id = replaces
                existing = await self._app.session_store.load(session_id)
            elif not _nobody_answered(earlier):
                return _told(earlier)
        if existing is not None and session_tool_call_proposal(existing.metadata) is not None:
            # An open one that this call joined keeps the labels it was asked with.
            held = session_held_tool_call(existing) or held
        origin = session.invocation.origin
        fields: dict[str, Any] = {
            "labels": dict(session.labels),
            "environment_name": session.environment_name,
            "metadata": {HELD_IN_KEY: session.id},
            "causal_budget_id": session.causal_budget_id,
            "budget_limits": budget_limits,
            # One that Cayu's server verified goes with ``held``, as verified.
            "invocation_origin": (
                InvocationOriginClaim(subject=origin.subject, tenant=origin.tenant)
                if origin.trust is InvocationOriginTrust.HOST_ASSERTED and origin.subject
                else None
            ),
            "_held": held,
        }
        in_progress = None
        try:
            await run_tool_call_once(
                self._app,
                agent_name,
                tool_call.name,
                tool_call.arguments,
                session_id=session_id,
                fields=fields,
            )
        except SessionExecutionInProgress as error:
            in_progress = error
        except RunOnceSessionDeleted:
            return _deleted(session_id)
        except RunOnceMismatch:
            return _refused("id_taken", f"another session has the ID {session_id}.")
        except _REFUSALS:
            if await self._app.session_store.load(session_id) is not None:
                # It exists and may wait, so nothing else may be said of it.
                raise
            return _refused("not_accepted", "the request for the approval was not accepted.")
        call = await read_held_call(self._app, session_id)
        if call is None:
            return _deleted(session_id)
        if in_progress is not None and call.standing is HeldCallStanding.COMING:
            # Another process is creating it, so whether it will wait isn't known yet.
            raise in_progress
        return _told(call)

    async def _replace(self, session_id: str) -> HeldCall | None:
        """Close the proposal the plan replaces, and read what became of it.

        A person or another process may be first, and then what they did counts. A process that
        dies after this leaves the plan, and whoever continues it reads the closed proposal.
        """

        call = await read_held_call(self._app, session_id)
        if call is None or (why := _why_replaced(call)) is None:
            return call
        with suppress(RunOnceSessionDeleted):
            await _close(self._app, session_id, _REPLACED + why, closed_by=_CLOSER)
        return await read_held_call(self._app, session_id)


def _nobody_asked(call: HeldCall) -> bool:
    """Whether no person was asked yet: it is being created, or ended before it came to wait."""

    return call.outcome.approval_id is None and call.outcome.decided_at is None


def _nobody_answered(call: HeldCall) -> bool:
    """Whether the proposal can never run, and no person decided the call."""

    if call.standing is not HeldCallStanding.SETTLED:
        return False
    status = call.outcome.status
    return status in {ToolCallProposalStatus.CLOSED, ToolCallProposalStatus.EXPIRED} or (
        status is ToolCallProposalStatus.UNSETTLED
        and call.outcome.decided_at is None
        and not call.outcome.abandoned
    )


def _answer(session_id: str, status: str, text: str) -> ToolPolicyResult:
    return ToolPolicyResult(
        decision=ToolPolicyDecision.DENY,
        reason=text,
        metadata={HELD_TOOL_CALL_KEY: session_id, HELD_TOOL_CALL_STATUS_KEY: status},
    )


def _deleted(session_id: str) -> ToolPolicyResult:
    return _answer(
        session_id,
        "deleted",
        "The request to approve this call was deleted, so what became of the call is unknown. It "
        "may have run, so find out before you make it again.",
    )


def _told(call: HeldCall) -> ToolPolicyResult:
    """What the model is told, in the runtime's own words, from the record of the call alone.

    Every answer about a call that joined, was replaced or is continued comes from here. It says
    whether the tool ran or may have, and what making the call again does: one that may still run
    is joined, and any other asks a person again.
    """

    outcome, name = call.outcome, call.outcome.session_id
    status, ran = outcome.status, call.ran
    known = status.value
    approved = f"A person approved this call, which waited as {name}"
    again = "It had no effect. If you make it again, a person is asked again."
    if call.standing is HeldCallStanding.WAITS:
        text = (
            f"Not run yet: this call waits for a person's approval as {name}. It runs once it is "
            "approved. Don't make this call again. Go on without its result, and don't say that "
            "it was done."
        )
    elif status is ToolCallProposalStatus.COMPLETED:
        text = f"A person approved this call and it ran, as {name}. Don't make this call again."
    elif status is ToolCallProposalStatus.DENIED:
        text = (
            f"Not run: a person denied this call, which waited as {name}. Make it again only if "
            "something changed; a person is asked again then."
        )
    elif status is ToolCallProposalStatus.EXPIRED:
        text = f"Not run: nobody approved this call in time. It waited as {name}. {again}"
    elif status is ToolCallProposalStatus.CLOSED:
        text = f"Not run: the request to approve this call, {name}, was closed. {again}"
    elif call.standing is not HeldCallStanding.APPROVED and outcome.decided_at is None:
        # It never came to wait: the policy refused it there, or its session broke off.
        return _refused("not_asked", f"the request {name} ended before a person answered it.")
    elif status is ToolCallProposalStatus.BLOCKED:
        text = f"{approved}, but it was refused before it ran. {again}"
    elif status is ToolCallProposalStatus.FAILED and ran is HeldCallRan.NEVER:
        text = f"{approved}, but it was skipped before it ran. {again}"
    elif status is ToolCallProposalStatus.FAILED:
        text = (
            f"{approved}, but it did not succeed. It may still have had an effect, so find out "
            "before you make it again; a person is asked again then."
        )
    elif ran is HeldCallRan.NOT_YET:
        text = (
            f"{approved}. No start of it is recorded, so it hasn't run yet, but it still may. "
            "Don't make this call again. Go on without its result, and don't say that it was done."
        )
    elif call.standing is HeldCallStanding.APPROVED:
        text = (
            f"{approved}. It was started and its result isn't recorded, so it may have run or "
            "may still run. Don't make this call again, and don't say that it was done."
        )
    else:
        known = "unknown"
        text = (
            f"{approved}. It ended without a result on record, so whether it ran isn't known. "
            "Don't make this call again, and don't say that it was done."
        )
    if call.edited and status not in _TURNED_DOWN:
        text = f"{_CHANGED_NOTICES.get(ran, _CHANGED)}\n\n{text}"
    return _answer(name, known, text)


# Nobody approved these, so nobody's arguments could have been used.
_TURNED_DOWN = frozenset({ToolCallProposalStatus.DENIED, ToolCallProposalStatus.EXPIRED})
# For every other the record can't say whether the changed arguments were used.
_CHANGED_NOTICES = {
    HeldCallRan.YES: APPROVED_ARGUMENTS_NOTICE,
    HeldCallRan.NEVER: _CHANGED_NOT_RUN,
}


__all__ = [
    "HELD",
    "HeldCall",
    "HeldCallRan",
    "HeldCallStanding",
    "HeldToolCalls",
    "can_be_held",
    "is_held",
    "read_held_call",
    "runtime_hold_denial",
    "without_hold_marks",
]
