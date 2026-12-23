"""Asking an agent about an approval or question it is waiting on.

The paused session takes no part: a question goes to a fork of it that starts from the
conversation up to the pause and has no tools, or only those that change nothing and need no
approval where the managed setting ``inbox.ask_tools`` is on, so it can explain and
can't act. There is one fork for each person and item, and a follow-up question resumes it. The source's checkpoint
and pending action don't change, so the item can be decided at any point.

The fork's transcript doesn't hold the paused turn, so its first message says what is waiting,
in the words the inbox item already shows. It never holds the arguments a human-review policy
shows this person: a review has no transcript contract (``HumanReviewView``), and other people
may read the fork as they read any session.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from cayu._application_managed_settings import INBOX_ASK_TOOLS_KEY
from cayu.approvals.user_input import pending_user_input_from_checkpoint
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.events import EventType
from cayu.fork_controllers import effect_free_tools_without_approval
from cayu.messages import Message, MessageRole, StructuredOutputPart, TextPart, ToolCallPart
from cayu.server._provider_setup_errors import provider_setup_http_error
from cayu.server.inbox import InboxAskConversation, InboxAskMessage, InboxItem
from cayu.session_metadata import INBOX_ASK_METADATA_KEY
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions._pending_approval_reader import pending_approval_from_checkpoint
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.forks import ForkRefused, ForkRequestConflict
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import ForkSessionRequest, ResumeRequest, bind_inbox_ask
from cayu.sessions.transcript_queries import TranscriptQuery
from cayu.tools.exposure import (
    ToolCapabilityCeiling,
    tool_capability_ceiling_from_session_metadata,
)

if TYPE_CHECKING:
    from cayu.budgets.base import BudgetLimit
    from cayu.server.auth import AuthContext
    from cayu.sessions.records import Session
    from cayu.sessions.store import SessionStore

_PAGE = 1000
_BUSY = "The agent is still answering your last question."
_UNAVAILABLE = "The agent can't be asked about this right now."
_NO_AGENT = "This server no longer has the agent, so it can't be asked about this."
_OUT_OF_TIME = "The time its run was given has passed, so the agent can't be asked about this."


def ask_session_id(
    session: Session,
    attention_id: str,
    person: AuthContext | None,
    number: int = 0,
) -> str:
    """The fork of ``session`` that is ``person``'s conversation ``number`` about this item."""

    who = None if person is None else [person.subject, person.tenant]
    later = [number] if number else []
    named = json.dumps([session.id, session.instance_id, attention_id, who, *later])
    return f"inbox-ask-{hashlib.sha256(named.encode()).hexdigest()}"


def _briefing(item: InboxItem, tools: tuple[str, ...]) -> str:
    """What is waiting, as the item shows it, and what is asked of the agent."""

    if item.kind == "question":
        waiting = [f"You are paused on a question you asked a person: {item.question}"]
        if item.options:
            waiting.append(f"The answers you offered: {', '.join(item.options)}")
    else:
        waiting = [
            f"You are paused on a call to the tool {item.tool_name}, which a person decides."
        ]
        if item.detail:
            waiting.append(f"Why it needs approval: {item.detail}")
        waiting.append("Its arguments aren't shown here.")
    able = (
        "You can look things up with the tools you have here, which change nothing"
        if tools
        else "You have no tools here"
    )
    return "\n".join(
        [
            *waiting,
            "Before deciding, that person asks you about it in this side conversation. Answer "
            f"from what you already know. {able}, nothing said here decides the "
            "request, and your paused work won't see it. Say so when you don't know.",
        ]
    )


def _said(message: Message) -> str:
    return "".join(part.text for part in message.content if isinstance(part, TextPart)).strip()


def _structured(message: Message) -> str | None:
    """The answer of an agent whose output has a structure, as JSON."""

    for part in message.content:
        if isinstance(part, StructuredOutputPart):
            return json.dumps(part.output, ensure_ascii=False, indent=2)
    return None


def _held(session: Session) -> frozenset[str]:
    return frozenset(tool_capability_ceiling_from_session_metadata(session.metadata).tool_names)


class InboxAsk:
    """Reads and continues one person's conversation about one item."""

    def __init__(
        self,
        *,
        cayu_app: Any,
        session_store: SessionStore,
    ) -> None:
        self._app = cayu_app
        self._store = session_store

    def _tools(self, source: Session) -> tuple[str, ...]:
        """What an answer may use now: of the paused session's own tools, those the application
        allows for it."""

        try:
            registered = self._app._get_registered_agent(source.agent_name)
        except KeyError:
            raise HTTPException(status_code=409, detail=_NO_AGENT) from None
        if not self._app.managed_setting_value(INBOX_ASK_TOOLS_KEY):
            return ()
        own = _held(source)
        return tuple(name for name in effect_free_tools_without_approval(registered) if name in own)

    async def _fork(
        self, source: Session, attention_id: str, person: AuthContext | None
    ) -> tuple[Session, int, int] | None:
        """The person's newest conversation, where its own messages start and its number;
        ``None`` before the first ask."""

        fork, number = None, 0
        while (
            later := await self._store.load(ask_session_id(source, attention_id, person, number))
        ) is not None:
            fork, number = later, number + 1
        if fork is None:
            return None
        recorded = fork.metadata.get(INBOX_ASK_METADATA_KEY)
        if (
            fork.parent_session_id != source.id
            or not isinstance(recorded, dict)
            or recorded.get("attention_id") != attention_id
            or type(recorded.get("after")) is not int
        ):
            raise HTTPException(status_code=409, detail=_UNAVAILABLE)
        return fork, recorded["after"], number - 1

    async def _answering(self, fork: Session) -> bool:
        """Whether a run still holds the fork: its answer is stored a moment before it lets go,
        and until then another question is refused."""

        if fork.status in (SessionStatus.RUNNING, SessionStatus.INTERRUPTING):
            return True
        active = active_invocation_execution_profile_from_checkpoint(
            await self._store.load_checkpoint(fork.id)
        )
        return active is not None and not active_invocation_execution_profile_is_released(
            active, session_id=fork.id, run_epoch=fork.run_epoch
        )

    async def conversation(
        self, source: Session, item_id: str, attention_id: str, person: AuthContext | None
    ) -> InboxAskConversation:
        found = await self._fork(source, attention_id, person)
        if found is None:
            return InboxAskConversation(item_id=item_id)
        fork, after, _number = found
        # Read before the messages: what ends the answer is stored after it.
        answering = await self._answering(fork)
        messages: list[InboxAskMessage] = []
        answered = False
        # The first message after the fork point is the briefing.
        offset = after + 1
        while True:
            page = await self._store.query_transcript(
                TranscriptQuery(
                    session_id=fork.id, offset=offset, limit=_PAGE, include_thinking=False
                )
            )
            for record in page.records:
                structured = _structured(record.message)
                if structured is not None:
                    # It says what the text beside it says, if any.
                    if messages and messages[-1].sender == "agent":
                        messages.pop()
                    sender, text = "agent", structured
                    answered = True
                elif record.message.role in (MessageRole.USER, MessageRole.ASSISTANT):
                    sender = "person" if record.message.role is MessageRole.USER else "agent"
                    text = _said(record.message)
                    # What it says before a lookup isn't the answer yet.
                    answered = (
                        sender == "agent"
                        and bool(text)
                        and not any(
                            isinstance(part, ToolCallPart) for part in record.message.content
                        )
                    )
                else:
                    continue
                if text:
                    messages.append(
                        InboxAskMessage(sender=sender, text=self._app.redact_json(text))
                    )
            offset += _PAGE
            if offset >= page.total_records:
                break
        return InboxAskConversation(
            item_id=item_id,
            session_id=self._app.project_session_id_for_exposure(fork.id),
            messages=messages,
            answering=answering,
            # Its last question ended without a whole answer; asking again continues it.
            failed=not answering
            and bool(messages)
            and (fork.status is not SessionStatus.COMPLETED or not answered),
        )

    async def ask(
        self,
        source: Session,
        item: InboxItem,
        attention_id: str,
        person: AuthContext | None,
        question: str,
    ) -> InboxAskConversation:
        """Put ``question`` to the fork; returns once the Runtime accepted it."""

        from cayu.server.routes import _accepted_detached_mutation

        found = await self._fork(source, attention_id, person)
        if found is not None and await self._answering(found[0]):
            raise HTTPException(status_code=409, detail=_BUSY)
        # A fork keeps the tools it was made with, so once the application allows others the next
        # question starts another: nothing asked afterwards can reach a tool it withdrew.
        tools = self._tools(source)
        if found is None or _held(found[0]) != frozenset(tools):
            number = 0 if found is None else found[2] + 1
            await self._create(source, item, attention_id, person, tools, number)
            found = await self._fork(source, attention_id, person)
            if found is None or _held(found[0]) != frozenset(tools):
                raise HTTPException(status_code=409, detail=_UNAVAILABLE)
            if await self._answering(found[0]):
                # Asked twice at once: the other question was admitted first.
                raise HTTPException(status_code=409, detail=_BUSY)
        fork, after, _number = found
        kept = await self._store.query_transcript(TranscriptQuery(session_id=fork.id, limit=1))
        messages = [Message.text("user", question)]
        if kept.total_records <= after:
            messages.insert(0, Message.text("user", _briefing(item, tools)))
        request = ResumeRequest(
            session_id=fork.id,
            messages=messages,
            # Two questions at once: the second finds the first already admitted.
            expected_run_epoch=fork.run_epoch,
            budget_limits=await self._budget_limits(source, item),
        )
        try:
            await _accepted_detached_mutation(
                self._app.resume(request),
                cayu_app=self._app,
                session_id=fork.id,
                until=lambda event: event.type == EventType.SESSION_RESUMED,
                conflict_error_types=(RuntimeError, TimeoutError, ValueError),
            )
        except HTTPException as exc:
            if isinstance(exc.__cause__, SessionRunFenced):
                raise HTTPException(status_code=409, detail=_BUSY) from None
            raise
        return await self.conversation(source, item.id, attention_id, person)

    async def _create(
        self,
        source: Session,
        item: InboxItem,
        attention_id: str,
        person: AuthContext | None,
        tools: tuple[str, ...],
        number: int,
    ) -> None:
        kept = await self._store.query_transcript(TranscriptQuery(session_id=source.id, limit=1))
        request = ForkSessionRequest(
            source_session_id=source.id,
            session_id=ask_session_id(source, attention_id, person, number),
            # Past compacted messages, so not how many are kept.
            transcript_cursor=await self._store.load_transcript_cursor(source.id),
            copy_checkpoint=False,
            tool_capability_ceiling=ToolCapabilityCeiling(tool_names=tools),
        )
        bind_inbox_ask(
            request,
            {
                "attention_id": attention_id,
                "item_id": item.id,
                "asked_by": None if person is None else person.subject,
                "after": kept.total_records,
            },
        )
        try:
            async for _event in self._app.fork_session(request):
                pass
        except ForkRequestConflict:
            # Asked twice at once: the other call made it.
            return
        except ForkRefused as exc:
            raise HTTPException(
                status_code=409, detail=f"{_UNAVAILABLE} ({exc.reason.value})"
            ) from None
        except ExecutionDeadlineExceeded:
            raise HTTPException(status_code=409, detail=_OUT_OF_TIME) from None
        except Exception as exc:
            refusal = await provider_setup_http_error(self._app, exc, session_id=source.id)
            if refusal is None:
                raise
            raise refusal from exc

    async def _budget_limits(self, source: Session, item: InboxItem) -> tuple[BudgetLimit, ...]:
        """The paused run's budget limits, which a resume of a fork doesn't inherit."""

        checkpoint = await self._store.load_checkpoint(source.id)
        pending = (
            pending_user_input_from_checkpoint(checkpoint)
            if item.kind == "question"
            else pending_approval_from_checkpoint(checkpoint)
        )
        if pending is None:
            raise HTTPException(status_code=409, detail=_UNAVAILABLE)
        return pending.budget_limits or ()
