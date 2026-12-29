"""Asking loop policies about a response's tool calls before any of them runs."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing
from itertools import takewhile
from typing import TYPE_CHECKING, Any

from cayu._validation import copy_json_value
from cayu.events import Event, EventType
from cayu.execution_units import ToolRoundIdentity
from cayu.messages import Message, ToolCallPart, ToolResultPart
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._diagnostics import exception_diagnostic
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._invocation_lifecycle import InvocationContext
from cayu.runtime._loop_policy_closure import LOOP_POLICY_STOPPED, PolicyClosure
from cayu.runtime.loop_policies import (
    BeforeToolRoundContext,
    BeforeToolRoundDecision,
    LoopPolicy,
    tool_call_key,
)
from cayu.sessions._invocation_scope import _current_session_interaction_id
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import Session
from cayu.vaults import SecretRedactor

if TYPE_CHECKING:
    from cayu.runtime._session_finalization import SessionFinalization
    from cayu.runtime.execution_profiles import ExecutionProfileIdentity
    from cayu.sessions.store import SessionStore


class ToolRoundPolicyRun:
    """One run's ``before_tool_round`` policies and the turn they look at."""

    def __init__(
        self,
        session_store: SessionStore,
        event_writer: RuntimeEventWriter,
        redactor: SecretRedactor,
        context: InvocationContext,
        request_metadata: dict[str, Any],
    ) -> None:
        self._session_store, self._event_writer = session_store, event_writer
        self._redactor, self._request_metadata = redactor, request_metadata
        self._agent_name = context.registered_agent.spec.name
        #: Empty when no policy of the run implements ``before_tool_round``.
        self.policies = tuple(
            (scope, policy)
            for scope, group in (
                ("app", context.loop_policies),
                ("agent", context.registered_agent.loop_policies),
                ("request", context.request_loop_policies),
            )
            for policy in group
            if type(policy).before_tool_round is not LoopPolicy.before_tool_round
        )
        self._interaction_id: str | None = None
        self._earlier: tuple[Message, ...] = ()
        self._anchor: tuple[int, Message] | None = None
        #: Digests of this run's latest responses that asked for the same calls.
        self._asked: list[dict[str, object]] = []
        self._step: int | None = None
        self._consecutive = 0
        #: How to close the round last asked about; ``None`` runs its calls.
        self.closure: PolicyClosure | None = None
        #: What a policy raised; the run fails with it once the round is closed.
        self.failure: Exception | None = None

    async def before_tool_round(
        self,
        session: Session,
        tool_calls: list[runtime_records.ToolCallRequest],
        messages: list[Message],
        *,
        end: int,
        step: int,
        max_steps: int | None,
        identity: ToolRoundIdentity,
        environment_name: str | None,
    ) -> AsyncGenerator[Event, None]:
        """Ask every policy about a round; ``messages[:end]`` came before its response.

        The first decision to end the run wins, then the first answer.
        """

        self.closure = self.failure = None
        call_ids = {call.id for call in tool_calls}
        turn = await self._turn(session.id, messages, end, call_ids)
        if self._step is not None and step == self._step + 1:
            self._consecutive += 1
        else:
            self._asked.clear()
            names = {call.transcript_tool_name for call in tool_calls}
            self._consecutive = await self._proven_responses(session.id, turn, names, identity)
        self._step = step
        self._remember(tool_calls)
        chosen: tuple[str, LoopPolicy, BeforeToolRoundDecision] | None = None
        for scope, policy in self.policies:
            context = BeforeToolRoundContext(
                session=session.model_copy(deep=True),
                tool_calls=tuple(
                    ToolCallPart(
                        tool_call_id=call.id,
                        tool_name=call.transcript_tool_name,
                        arguments=call.transcript_arguments,
                    )
                    for call in tool_calls
                ),
                step=step,
                max_steps=max_steps,
                metadata=copy_json_value(self._request_metadata, "metadata"),
                _messages=turn,
                _asked=tuple(self._asked),
                _consecutive=self._consecutive,
            )
            try:
                decision = await policy.before_tool_round(context)
                if type(decision) is not BeforeToolRoundDecision:
                    raise TypeError("before_tool_round must return a BeforeToolRoundDecision.")
                if not call_ids.issuperset(decision.tool_call_ids):
                    raise ValueError("A decision can only answer tool calls of its own round.")
            except Exception as exc:
                self.failure = exc
                chosen = (scope, policy, BeforeToolRoundDecision.interrupt("loop_policy_failed"))
                break
            if decision.action == "interrupt" or (decision.action == "answer" and chosen is None):
                chosen = (scope, policy, decision)
            if decision.action == "interrupt":
                break
        if chosen is None:
            return
        scope, policy, decision = chosen
        answered = decision.tool_call_ids or call_ids if decision.message is not None else ()
        self.closure = PolicyClosure(
            reason=self._redactor.redact_text(decision.reason),
            metadata=self._redactor.redact_json(decision.metadata),
            answers=dict.fromkeys(answered, self._redactor.redact_text(decision.message or "")),
        )
        payload = {
            "policy": policy.name,
            "scope": scope,
            "step": step,
            "tool_round_id": identity.tool_round_id,
            "action": decision.action,
            "reason": self.closure.reason,
            "metadata": self.closure.metadata,
        }
        if self.failure is not None:
            payload |= exception_diagnostic(
                self.failure,
                empty_message="loop policy failed",
                nonportable_message="Loop policy failed with a non-portable diagnostic.",
                redactor=self._redactor,
            ).payload_fields()
        yield await self._event_writer.emit(
            Event(
                type="custom.loop.before_tool_round."
                + ("selected" if self.failure is None else "failed"),
                session_id=session.id,
                agent_name=self._agent_name,
                environment_name=environment_name,
                payload=payload,
            )
        )

    async def apply_before_tool_round(
        self,
        session: Session,
        tool_calls: list[runtime_records.ToolCallRequest],
        messages: list[Message],
        *,
        assistant_message: Message | None,
        step: int,
        max_steps: int | None,
        identity: ToolRoundIdentity,
        environment_name: str | None,
        finalization: SessionFinalization,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        execution_profile: ExecutionProfileIdentity | None,
        projection_cursor: int,
    ) -> AsyncGenerator[Event, None]:
        """Ask ``before_tool_round`` policies and close the round when one decides it."""

        from cayu.runtime._tool_round_executor import ToolRoundFinishCutoffRequest

        async for event in self.before_tool_round(
            session,
            tool_calls,
            messages,
            end=len(messages) - (messages[-1] is assistant_message),
            step=step,
            max_steps=max_steps,
            identity=identity,
            environment_name=environment_name,
        ):
            yield event
        if self.closure is None:
            return
        # None of the round's calls ran: close them as a limit does.
        closing = finalization.close_tool_round_at_finish_cutoff(
            ToolRoundFinishCutoffRequest(
                decision=self.closure,
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                messages=messages,
                tool_calls=tool_calls,
                completed_tool_outcomes=[],
                tool_round_identity=identity,
                execution_profile=execution_profile,
                projection_cursor=projection_cursor,
            )
        )
        async with aclosing(closing) as closing_events:
            async for event in closing_events:
                yield event

    def _remember(self, tool_calls: list[runtime_records.ToolCallRequest]) -> None:
        """Add this response's calls, after forgetting a row that it doesn't continue.

        The entries are in order, since call ids are unique only within a response, and
        of the arguments as the model wrote them, which a transcript may not show.
        """

        keys = {
            call.id: (
                object()
                if call.arguments_state != "finalized"
                else tool_call_key(call.transcript_tool_name, call.arguments)
            )
            for call in tool_calls
        }
        if self._asked and set(self._asked[-1].values()) != set(keys.values()):
            self._asked.clear()
        self._asked.append(keys)

    async def _proven_responses(
        self,
        session_id: str,
        turn: tuple[Message, ...],
        names: set[str],
        identity: ToolRoundIdentity,
    ) -> int:
        """How many of the turn's last responses directly precede this one.

        A response without calls may leave no message, but it leaves an event. So the
        last completed responses must be the steps that the messages name.
        """

        steps = [identity.model_step_id]
        for message in reversed(turn):
            if message.role == "assistant":
                calls = [part for part in message.content if type(part) is ToolCallPart]
                if {call.tool_name for call in calls} != names:
                    break
                steps.append(calls[0].model_step_id or "unknown")
        if len(steps) == 1:
            return 0
        completed = await self._session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_type=EventType.MODEL_COMPLETED,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=min(len(steps), 5000),
            )
        )
        named = (record.event.payload.get("model_step_id") for record in completed)
        proven = list(takewhile(lambda pair: pair[0] == pair[1], zip(named, steps, strict=False)))
        return max(len(proven) - 1, 0)

    async def _turn(
        self, session_id: str, messages: list[Message], end: int, call_ids: set[str]
    ) -> tuple[Message, ...]:
        """References to the turn's messages before this response.

        The transcript is read once per interaction, and again only after
        something replaced the run's own list of messages.
        """

        interaction_id = _current_session_interaction_id(session_id)
        if (
            self._anchor is None
            or interaction_id != self._interaction_id
            or end <= self._anchor[0]
            or messages[self._anchor[0]] is not self._anchor[1]
        ):
            self._earlier = await self._stored_turn(session_id, interaction_id, call_ids)
            if interaction_id != self._interaction_id:
                self._step = None
            self._interaction_id, self._anchor = interaction_id, (end - 1, messages[end - 1])
        return (*self._earlier, *messages[self._anchor[0] + 1 : end])

    async def _stored_turn(
        self, session_id: str, interaction_id: str | None, call_ids: set[str]
    ) -> tuple[Message, ...]:
        """Stored messages back to where the turn began.

        An earlier interaction belongs to the turn only if its stored ending says
        that it was interrupted or failed. Completed, or no ending here (a fork
        copies messages, not endings), means an earlier turn. A round whose policy
        ended the run closes a turn too.
        """

        snapshot = await self._session_store.load_transcript_snapshot(session_id)
        unfinished: dict[str | None, bool] = {interaction_id: True, None: False}
        turn: list[Message] = []
        for record in reversed(snapshot.records):
            owner, parts = record.interaction_id, record.message.content
            if owner not in unfinished:
                query = EventQuery(
                    session_id=session_id,
                    interaction_id=owner,
                    event_types=(
                        EventType.INTERACTION_COMPLETED,
                        EventType.INTERACTION_INTERRUPTED,
                        EventType.INTERACTION_FAILED,
                    ),
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
                endings = await self._session_store.query_events(query)
                unfinished[owner] = bool(endings) and (
                    endings[0].event.type != EventType.INTERACTION_COMPLETED
                )
            if not unfinished[owner] or any(
                type(part) is ToolResultPart
                and (part.structured or {}).get("reason") == LOOP_POLICY_STOPPED
                for part in parts
            ):
                break
            # The response being asked about may already be stored.
            if turn or not any(
                type(part) is ToolCallPart and part.tool_call_id in call_ids for part in parts
            ):
                turn.append(record.message)
        return tuple(reversed(turn))
