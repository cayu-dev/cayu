"""Bring a reply to mail a session sent back to that session.

The mail service sends the Agent an event for a reply, a bounce and a complaint, naming the
session whose mail it is about. ``resume_on_reply`` makes each one a task that adds it to that
session, which is resumed when its turn had ended (``cayu.sessions.deliver_outside_content``).

A reply belongs to the first session that confirms it, so the receiver, before it answers the
event, checks that the session is here and that something runs its task, keeps the task, and
confirms the reply for the session. Refused, the reply waits like any other mail, for the next
session that takes mail. The task confirms again before it does anything: where another session
has taken the reply since, it adds nothing.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from cayu.connections import ConnectionClient
from cayu.connectors import _common
from cayu.connectors.email.client import DEFAULT_SLOT, EmailClient, EmailError
from cayu.connectors.email.toolkit import READ_MAIL, _halves, _shown
from cayu.sessions.invocation import TaskExecutionSource
from cayu.sessions.messaging import SessionMessageAccessContext, SessionMessageQueueStatus
from cayu.sessions.outside_content import (
    OutsideContent,
    deliver_outside_content,
    takes_outside_content,
)
from cayu.tasks._own_tasks import handle_task_type, own_tasks_run
from cayu.tasks.creation import TaskCreate, task_create_with_execution_source
from cayu.tasks.operations import TaskCreationResultDeleted
from cayu.tasks.scheduling import TaskSchedulePolicy
from cayu.tasks.session_wakes import (
    _MAX_RETRY_BACKOFF,
    _RETRY_BACKOFF,
    SESSION_WAKE_RETRY_WINDOW,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.server.cloud_webhooks import CloudWebhookDelivery
    from cayu.sessions.requests import ResumeRequest
    from cayu.tasks.records import Task

EVENT_TASK_TYPE = "email-event.v1"
REPLY = "mail.reply"
#: The events that name the session whose mail they are about, and what each says to it.
_TITLES = {
    REPLY: "A mail arrived that answers one you sent.",
    "mail.bounced": "A recipient won't get a mail you sent.",
    "mail.complained": "A recipient reported a mail you sent as unwanted.",
}
#: What a session is told of a reply. ``email_read_mail`` answers the rest by its id.
_REPLY_FIELDS = (
    "id",
    "in_reply_to",
    "from",
    "sender_proven",
    "automatic",
    "subject",
    "new_text",
    "new_text_bytes",
    "attachments",
)
#: Refusals that end by themselves: a release that is still starting, and a busy service.
_PASSING = frozenset({"mail_not_declared", "mail_unavailable", "too_many_calls"})


class _MalformedEvent(ValueError):
    pass


@dataclass(frozen=True)
class _MailEvent:
    """An event's own JSON, or its task's input, read."""

    event: str
    event_id: str
    message_id: str
    session_id: str
    store_id: str | None
    recipient: int | None

    @classmethod
    def read(cls, delivery: CloudWebhookDelivery) -> _MailEvent:
        body = json.loads(delivery.body)
        session, message = body.get("session"), body.get("message")
        if not isinstance(session, dict) or not isinstance(message, dict):
            # A bounce of mail no session sent names none.
            raise _MalformedEvent("it names no session and message")
        return cls.checked(
            event=delivery.event,
            event_id=body.get("event_id"),
            message_id=message.get("id"),
            session_id=session.get("id"),
            store_id=session.get("store_id"),
            recipient=body.get("recipient"),
        )

    @classmethod
    def checked(cls, **fields: Any) -> _MailEvent:
        for name in ("event", "event_id", "message_id", "session_id"):
            if not isinstance(fields[name], str) or not fields[name].strip():
                raise _MalformedEvent(f"its {name} isn't a nonblank string")
        if fields["store_id"] is not None and not isinstance(fields["store_id"], str):
            raise _MalformedEvent("its session's store_id isn't a string")
        recipient = fields["recipient"]
        if fields["event"] != REPLY and (type(recipient) is not int or recipient < 0):
            raise _MalformedEvent("its recipient isn't a position")
        return cls(**fields)

    @property
    def session(self) -> dict[str, str | None]:
        return {"id": self.session_id, "store_id": self.store_id}


@dataclass
class _Slot:
    """What is known of a slot: its tools' client, and what the application said itself."""

    tools_client: ConnectionClient | None = None
    client: ConnectionClient | None = None
    context: SessionMessageAccessContext | None = None
    prepare_resume: Callable[[ResumeRequest], ResumeRequest] | None = None
    runs_tasks: bool = False


def resume_on_reply(
    app: CayuApp,
    slot: str = DEFAULT_SLOT,
    *,
    client: ConnectionClient | None = None,
    context: SessionMessageAccessContext | None = None,
    prepare_resume: Callable[[ResumeRequest], ResumeRequest] | None = None,
    runs_tasks: bool = False,
) -> None:
    """Give a session the replies to mail it sent, and the bounces and complaints about it.

    It handles ``mail.reply``, ``mail.bounced`` and ``mail.complained`` on ``slot``, except those
    the application handles itself, in whichever order the two are added. Registering an agent
    with ``email_send`` calls it for the tool's slot; call it to give what that can't know:

    - ``client``: the connection client, by default the tools' or else Cayu Cloud's broker;
    - ``context``: whom the application's ``SessionMessageAccessPolicy``, if it has one, is asked
      about. Without one such an application refuses every event;
    - ``prepare_resume``: a function that is given the resume of a session whose turn had ended
      and answers the one to make, as ``deliver_outside_content``'s: with a ``profile_adoption``,
      say, for sessions started before the agent last changed;
    - ``runs_tasks``: say that a worker runs this application's tasks. The Runtime knows it of a
      ``run_task_worker`` in this process and of a Release whose worker has run one of its tasks.
      Where it knows of none it refuses the event, so that a reply is never held for a session
      nothing would bring it to.

    The application needs a task store. Call it before ``create_agent_service``."""

    known = _events(app).slots.setdefault(slot, _Slot())
    known.client, known.context = client, context
    known.prepare_resume, known.runs_tasks = prepare_resume, runs_tasks
    _subscribe(app, slot)


def handle_by_default(app: CayuApp, slot: str, client: ConnectionClient | None) -> None:
    """``resume_on_reply`` for an agent's ``email_send``, where the application can take events."""

    if app.task_store is None:
        return
    events = _events(app)
    known = events.slots.setdefault(slot, _Slot())
    if known.tools_client is None:
        known.tools_client = client
    if app._cloud_webhooks_closed:
        return
    try:
        _subscribe(app, slot)
    except RuntimeError as error:
        # Without the server packages, which importing the receiver reports so, the process
        # serves no route and receives no event.
        if not isinstance(error.__cause__, ModuleNotFoundError):
            raise


def _events(app: CayuApp) -> _EmailEvents:
    found = app._own_task_handlers.get(EVENT_TASK_TYPE)
    if isinstance(found, _EmailEvents):
        return found
    made = _EmailEvents(app)
    handle_task_type(app, EVENT_TASK_TYPE, made)
    return made


def _subscribe(app: CayuApp, slot: str) -> None:
    events = _events(app)
    if slot in events.subscribed:
        return
    app.on_connection_event(
        slot,
        events=tuple(_TITLES),
        task=_event_task,
        check=events.check,
        confirm=events.confirm,
        default=True,
    )
    events.subscribed.add(slot)


def _event_task(delivery: CloudWebhookDelivery) -> TaskCreate:
    event = _MailEvent.read(delivery)
    fields = {
        "slot": delivery.slot,
        "event": event.event,
        # Not ``event_id``, by which a task would share one retry budget with its successors.
        "mail_event_id": event.event_id,
        "message_id": event.message_id,
        "session": event.session,
        "recipient": event.recipient,
        "attempt": 1,
        "retry_until": None,
    }
    return TaskCreate(
        type=EVENT_TASK_TYPE, title=_TITLES[event.event], input=fields, restartable=True
    )


class _EmailEvents:
    """The receiver's steps and the task handler of ``app``'s email events, by slot."""

    def __init__(self, app: CayuApp) -> None:
        self._app = app
        self.slots: dict[str, _Slot] = {}
        self.subscribed: set[str] = set()

    # -------------------------------------------------- before the receiver answers

    async def check(self, delivery: CloudWebhookDelivery) -> None:
        """Refuse an event no session here would get, before anything is kept or confirmed."""

        from cayu.server.cloud_webhooks import DeliveryRefused

        slot = self.slots[delivery.slot or ""]
        try:
            event = _MailEvent.read(delivery)
        except _MalformedEvent as error:
            raise DeliveryRefused(str(error)) from error
        if event.store_id != await self._store_id():
            raise DeliveryRefused("its session is in another store")
        if not await takes_outside_content(
            self._app, event.session_id, context=slot.context, prepare_resume=slot.prepare_resume
        ):
            raise DeliveryRefused("its session isn't here or can't go on")
        if event.event == REPLY:
            try:
                self._client(delivery.slot or "")
            except ValueError as error:
                raise DeliveryRefused("this process has no connection client") from error
        if not slot.runs_tasks and not await own_tasks_run(self._app, EVENT_TASK_TYPE):
            raise DeliveryRefused(
                "nothing is known to run this application's tasks: run a task worker, or say "
                "that one runs with email.resume_on_reply(app, runs_tasks=True)"
            )

    async def confirm(self, delivery: CloudWebhookDelivery) -> None:
        """Confirm a reply for its session, so that no other takes it from the waiting mail."""

        from cayu.server.cloud_webhooks import DeliveryRefused

        event = _MailEvent.read(delivery)
        if event.event != REPLY:
            return
        try:
            # Another session's reply is for the task to find: it ends without adding it.
            await self._confirmed(self._client(delivery.slot or ""), event)
        except EmailError as error:
            if _passes(error):
                raise
            raise DeliveryRefused(f"its mail can't be confirmed ({error.code})") from error

    async def _store_id(self) -> str | None:
        try:
            return await self._app.session_store.read_store_identity()
        except NotImplementedError:
            return None

    def _client(self, slot: str) -> EmailClient:
        # Resolved when used: a process that only registers the agent may have no broker.
        known = self.slots[slot]
        given = known.tools_client if known.client is None else known.client
        return EmailClient(_common.resolved_client(given), slot)

    @staticmethod
    async def _confirmed(client: EmailClient, event: _MailEvent) -> str:
        """The outcome of confirming the event's message for its session."""

        [item] = await client.confirm([event.message_id], event.session)
        return str(item.get("outcome"))

    # -------------------------------------------------- the task

    async def __call__(self, app: CayuApp, task: Task, worker_id: str) -> None:
        from cayu.tasks.worker import complete_managed_task

        assert app.task_store is not None
        try:
            result = await self._deliver(task)
        except Exception as error:
            # The failed task is the evidence; its successor tries again while that may help.
            if not isinstance(error, (_MalformedEvent, KeyError)) and _passes(error):
                await self._try_again(task)
            raise
        await complete_managed_task(app.task_store, task, worker_id, result)

    async def _deliver(self, task: Task) -> dict[str, Any]:
        fields = task.input
        session, slot_name = fields.get("session"), fields.get("slot")
        if not isinstance(session, dict) or slot_name not in self.slots:
            raise _MalformedEvent("The task names no session, or a slot nothing handles.")
        slot = self.slots[slot_name]
        event = _MailEvent.checked(
            event=fields.get("event"),
            event_id=fields.get("mail_event_id"),
            message_id=fields.get("message_id"),
            session_id=session.get("id"),
            store_id=session.get("store_id"),
            recipient=fields.get("recipient"),
        )
        if event.store_id != await self._store_id():
            # A worker on another store: a session of the same id there is another session.
            raise RuntimeError("The mail's session is in another session store.")
        if event.event == REPLY:
            client = self._client(slot_name)
            outcome = await self._confirmed(client, event)
            if outcome != "picked_up":
                return {"outcome": outcome}
            content = _reply(slot_name, event, await _read(client, event.message_id))
        else:
            data = {
                "event": event.event,
                "message_id": event.message_id,
                "recipient": event.recipient,
            }
            content = _content(event, f"mail-event:{slot_name}:{event.event_id}", data)
        delivery = await deliver_outside_content(
            self._app, content, context=slot.context, prepare_resume=slot.prepare_resume
        )
        if delivery.status is SessionMessageQueueStatus.QUEUED and delivery.run is not None:
            raise RuntimeError("The session's turn ended before it took the mail.")
        if delivery.awaits_run:
            # That run can be cut off before it takes the mail, and nothing else would notice.
            await self._try_again(task)
        return {
            "outcome": delivery.status.value,
            "resumed": None if delivery.run is None else delivery.run.status.value,
        }

    async def _try_again(self, task: Task) -> None:
        """Queue the attempt after ``task``, on the schedule a sleeping session's wake is retried
        on: the mail is as durable as a wake, and waits as long for a worker or a service."""

        attempt, until = task.input["attempt"], task.input["retry_until"]
        ran = task.started_at or task.created_at
        last = ran + SESSION_WAKE_RETRY_WINDOW if until is None else datetime.fromisoformat(until)
        backoff = min(_RETRY_BACKOFF * 2 ** min(attempt - 1, 16), _MAX_RETRY_BACKOFF)
        if ran + backoff > last:
            return
        first = task.id if attempt == 1 else task.id.rpartition(".")[0]
        assert self._app.task_store is not None
        following = f"{first}.{attempt + 1}"
        if await self._app.task_store.load_task(following) is not None:
            # A restart of this attempt after it had queued it.
            return
        request = TaskCreate(
            task_id=following,
            type=EVENT_TASK_TYPE,
            title=task.title,
            input={**task.input, "attempt": attempt + 1, "retry_until": last.isoformat()},
            available_at=ran + backoff,
            schedule_policy=TaskSchedulePolicy(),
            restartable=True,
            # An event of its own, as the first attempt is: a scheduled task has none unless it
            # names one, and the limit of the event the session last ran for would stay in force.
            retry_key=following,
        )
        # ``task`` ran only because a received event made it, and so did this one.
        try:
            await self._app.create_task(
                task_create_with_execution_source(request, source=TaskExecutionSource.WEBHOOK)
            )
        except TaskCreationResultDeleted:
            # Queued before that restart too; it ended and was deleted since.
            return


def _passes(error: Exception) -> bool:
    """Whether trying again may help: always, but for a refusal the service means."""

    if not isinstance(error, EmailError) or error.status is None:
        return True
    return error.code in _PASSING or error.status in (408, 425, 429) or error.status >= 500


async def _read(client: EmailClient, message_id: str) -> dict[str, Any]:
    message = await client.read_message(message_id)
    if message.get("new_text") is None and message.get("new_text_bytes"):
        # Too large for the service's answer: its start is more than a session is shown.
        start = await client.read_content(message_id, "new_text")
        message = {**message, "new_text": start.content.decode("utf-8", "replace")}
    return message


def _content(
    event: _MailEvent, key: str, data: Mapping[str, Any], source: str | None = None
) -> OutsideContent:
    return OutsideContent(
        session_id=event.session_id,
        key=key,
        title=_TITLES[event.event],
        data=dict(data),
        source_tool=source,
    )


def _reply(slot: str, event: _MailEvent, message: Mapping[str, Any]) -> OutsideContent:
    """The reply, no larger than a tool's answer: its text is cut first, then the rest. Its key
    names the slot, since a message's id is unique only within one."""

    given = {name: message[name] for name in _REPLY_FIELDS if name in message}
    halves = tuple(_halves(_common.ANSWER_BUDGET_BYTES))
    cuts = [(None, None), *((text, None) for text in halves), *((0, rest) for rest in halves)]
    for text, rest in cuts:
        data = _shown(given, text, rest)
        content = _content(event, f"mail:{slot}:{event.message_id}", data, READ_MAIL)
        if len(content.text().encode()) <= _common.ANSWER_BUDGET_BYTES:
            break
    return content
