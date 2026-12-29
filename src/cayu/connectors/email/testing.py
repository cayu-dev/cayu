"""A fake of an Agent's email for an application's tests: a ``ConnectionClient`` answering from
memory.

``FakeEmail`` takes the place of Cayu Cloud's broker, so a test, or a run on a laptop, uses the
real ``EmailClient`` (and the email tools) against answers and refusals shaped as the service's,
and nothing is ever sent. ``sent`` holds what was sent, and ``receive()`` puts in a mail or a
reply. Every call is recorded in ``requests``. What an operator, an admin or a mail service would
change is a plain attribute a test sets: the senders list, the daily cap, a pause, suppressed
recipients, the limits.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import fnmatch
import hashlib
import itertools
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

from cayu._clock import utc_clock
from cayu.connections import MAX_BODY_BYTES, ConnectionCallError, ConnectionResponse, Query
from cayu.connections.client import checked_headers, query_text
from cayu.connections.slots import event_matches
from cayu.connectors.email.client import DEFAULT_SLOT, EmailAttachment, EmailClient

if TYPE_CHECKING:
    from cayu.applications import CayuApp

CONTRACT = "cayu.agent-email/v1"
DEFAULT_ADDRESS = "helpdesk@example.com"
SCOPES = ("mail:send", "mail:read")
#: The service's own daily cap and ceiling for an Organization nobody has set others for.
DEFAULT_DAILY_CAP = 100
DEFAULT_DAILY_CAP_CEILING = 1000
_SEND_FIELDS = frozenset(
    {
        "key",
        "to",
        "cc",
        "subject",
        "text",
        "html",
        "attachments",
        "in_reply_to",
        "session",
    }
)
_TEXTS = ("new_text", "text")
#: One whole address: no name, no list, no space.
_ADDRESS = re.compile(r"[^\s@<>,;]+@[^\s@<>,;]+")


@dataclass(frozen=True)
class Call:
    """One request the fake was sent, whatever it answered."""

    method: str
    path: str
    query: Mapping[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body) if self.body else None


@dataclass(frozen=True)
class SentEmail:
    """A message the fake was given to send, as the application gave it; ``id`` finds it in
    ``FakeEmail.message()``."""

    id: str
    key: str
    to: tuple[str, ...]
    cc: tuple[str, ...]
    subject: str
    text: str
    html: str | None
    attachments: tuple[EmailAttachment, ...]
    in_reply_to: str | None
    session: Mapping[str, str | None] | None


@dataclass(frozen=True)
class FakeEvent:
    """An event the fake gave the application's receiver, and the last answer it got: ``status``
    202 for one that was taken, 404 for one refused, 503 for one the service would send again."""

    event_id: str
    event: str
    body: Mapping[str, Any]
    status: int


@dataclass
class _Fault:
    method: str
    path: str
    times: int
    error: Callable[[], ConnectionCallError]
    carried_out: bool


class FakeEmail:
    """An Agent's email in memory, behind a connection slot: give it where a
    ``ConnectionClient`` goes, or take ``client()``.

    ``senders`` are the addresses whose mail is let in, managed in Cloud unless
    ``senders_in_code``. ``clock`` gives aware times (default: the system's)."""

    def __init__(
        self,
        *,
        slot: str = DEFAULT_SLOT,
        address: str = DEFAULT_ADDRESS,
        display_name: str = "Helpdesk",
        senders: Iterable[str] = (),
        senders_in_code: bool = False,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.slot = slot
        self.address = address
        self.display_name = display_name
        #: The addresses whose mail is let in; a test may change it.
        self.senders: set[str] = {_folded(sender) for sender in senders}
        self.senders_in_code = senders_in_code
        #: Whether the install has mail, and whether the serving Release declares it.
        self.mail_on = True
        self.declared = True
        self.scopes: set[str] = set(SCOPES)
        self.wakes_on_new_mail = False
        #: Why sending is paused (``bounces``, ``complaints`` or ``operator``), or None.
        self.paused: str | None = None
        self.daily_cap = DEFAULT_DAILY_CAP
        self.daily_cap_ceiling = DEFAULT_DAILY_CAP_CEILING
        #: The mail service's limits; None, the default, where it has none.
        self.max_recipients: int | None = None
        self.max_message_bytes: int | None = None
        #: Addresses nothing is sent to, each with why (``bounced`` or ``complained``).
        self.suppressed: dict[str, str] = {}
        #: The state a sent message ends in: ``unknown`` is one whose hand-over was cut off.
        self.send_state = "sent"
        #: Every call, oldest first, including those refused.
        self.requests: list[Call] = []
        #: Every message sent, oldest first.
        self.sent: list[SentEmail] = []
        #: Mail that isn't let in and waits for a person, by its id; no call shows it.
        self.held: dict[str, dict[str, Any]] = {}
        #: Each proposed sender's ``address``, ``state``, ``at`` and ``reason``, by its address;
        #: ``decide()`` settles one.
        self.proposals: dict[str, dict[str, Any]] = {}
        #: Every event given to the application of ``deliver_to()``, oldest first.
        self.events: list[FakeEvent] = []
        self._app: CayuApp | None = None
        #: Replies whose event is still to be answered for good: no session is shown them.
        self._undelivered: set[str] = set()
        self._clock = utc_clock(clock)
        self._messages: dict[str, dict[str, Any]] = {}
        self._contents: dict[tuple[str, str], tuple[str, bytes]] = {}
        self._keys: dict[str, tuple[str, str]] = {}
        self._ids = itertools.count(1)
        self._event_ids = itertools.count(1)
        self._faults: list[_Fault] = []

    def client(self) -> EmailClient:
        return EmailClient(self, self.slot)

    def message(self, message_id: str) -> dict[str, Any]:
        """A message, sent, received or held, with all its texts, as it stands now."""

        found = self._messages.get(message_id) or self.held.get(message_id)
        if found is None:
            raise KeyError(message_id)
        return copy.deepcopy(found)

    # ---------------------------------------------------------------- arriving mail

    async def receive(
        self,
        sender: str,
        text: str,
        *,
        subject: str = "",
        name: str | None = None,
        new_text: str | None = None,
        html: str | None = None,
        cc: Iterable[str] = (),
        reply_to: Iterable[str] = (),
        attachments: Iterable[EmailAttachment] = (),
        in_reply_to: str | None = None,
        sender_proven: bool = True,
        automatic: bool = False,
    ) -> str:
        """Put in a mail from the address ``sender`` and answer its id. ``new_text`` is its
        text without quoted history (default: all of ``text``), and ``in_reply_to`` the id of
        the message it answers, sent or received.

        It is let in as the service lets mail in: from a proven sender on ``senders``, or a
        proven sender answering a message sent to that same address. Any other waits in ``held``
        until ``release()``."""

        _checked_address(sender)
        answered = None if in_reply_to is None else self._messages[in_reply_to]
        parent = self._sent_before(answered)
        allowed_by = None
        if sender_proven and _folded(sender) in self._allowed():
            allowed_by = "senders_list"
        elif sender_proven and parent is not None:
            wrote_to = {_folded(item["address"]) for item in parent["recipients"]}
            allowed_by = "reply" if _folded(sender) in wrote_to else None
        verdict = "pass" if sender_proven else "none"
        message = self._record(
            direction="received",
            thread_id=None if answered is None else answered["thread_id"],
            sender={"address": sender, "name": name},
            to=[self.address],
            cc=cc,
            subject=subject,
            new_text=text if new_text is None else new_text,
            text=text,
            html=html,
            attachments=attachments,
            in_reply_to=None if parent is None else parent["id"],
        )
        message.update(
            state="waiting",
            reply_to=list(reply_to),
            picked_up=None,
            allowed_by=allowed_by,
            sender_proven=sender_proven,
            authentication={"dmarc": verdict, "spf": verdict, "dkim": verdict},
            automatic=automatic,
        )
        if allowed_by is None:
            self.held[message["id"]] = message
        else:
            await self._let_in(message)
        return message["id"]

    async def release(self, message_id: str) -> None:
        """Let in a held mail, as a person releasing it does."""

        message = self.held.pop(message_id)
        message["allowed_by"] = "admin_release"
        await self._let_in(message)

    async def _let_in(self, message: dict[str, Any]) -> None:
        """Every arriving mail passes here once it is the Agent's: an event for it goes to the
        application of ``deliver_to()``, a reply's to the session it answers where the slot takes
        it. Refused, or without an application or a handler, the mail waits."""

        self._messages[message["id"]] = message
        body = {
            "message": {name: message[name] for name in ("id", "thread_id")},
            "in_reply_to": message["in_reply_to"],
        }
        session = (self._messages.get(message["in_reply_to"] or "") or {}).get("session")
        if session is not None:
            self._undelivered.add(message["id"])
            status = await self._send_event("mail.reply", {**body, "session": session})
            if status == 503:
                return
            self._undelivered.discard(message["id"])
            if status == 202:
                return
        await self._send_event("mail.new", body)

    def deliver_to(self, app: CayuApp) -> None:
        """Give ``app``'s handlers the events of mail that arrives or bounces from now on, as its
        receiver would: with the same checks, one task for each event, and the same answer, kept
        in ``events``. A worker of ``app`` runs the tasks. Say so with
        ``resume_on_reply(app, runs_tasks=True)`` when it runs only after the mail arrives."""

        self._app = app

    async def send_again(self, event_id: str) -> int:
        """Send an event once more, as the service does after a 503 or a lost answer, and answer
        its status."""

        [sent] = [item for item in self.events if item.event_id == event_id]
        status = await self._handed_on(sent.event, sent.body)
        assert status is not None
        self.events[self.events.index(sent)] = replace(sent, status=status)
        message_id = sent.body["message"]["id"]
        if status != 503 and message_id in self._undelivered:
            self._undelivered.discard(message_id)
            if status != 202:
                body = {name: sent.body[name] for name in ("message", "in_reply_to")}
                await self._send_event("mail.new", body)
        return status

    async def _send_event(self, event: str, fields: Mapping[str, Any]) -> int | None:
        """Give the application a new event; None when its slot doesn't take it."""

        # Unique for the application, which may have a fake on another slot too.
        event_id = f"evt_{self.slot}_{next(self._event_ids):02d}"
        head = {"contract": CONTRACT, "event": event, "event_id": event_id, "at": self._now()}
        body = {**head, **copy.deepcopy(dict(fields))}
        status = await self._handed_on(event, body)
        if status is not None:
            self.events.append(FakeEvent(event_id, event, body, status))
        return status

    async def _handed_on(self, event: str, body: Mapping[str, Any]) -> int | None:
        receiver = None if self._app is None else self._app._cloud_webhook_receiver
        scope = "mail:read" if event in ("mail.reply", "mail.new") else "mail:send"
        if receiver is None or scope not in self.scopes or not self.declared:
            return None
        handlers = receiver.slot_handlers(self.slot)
        if not any(event_matches(name, event) for item in handlers for name in item.events):
            return None
        from cayu.server.cloud_webhooks import CloudWebhookDelivery

        claims = {
            "jti": f"whd_{body['event_id']}",
            "org": "org-example",
            "kind": "connector",
            "connection": "email",
            "slot": self.slot,
            "sender": "email",
            "delivery_id": body["event_id"],
            "received_at": body["at"],
        }
        headers = {"content-type": "application/json"}
        delivery = CloudWebhookDelivery.from_claims(claims, headers, json.dumps(body).encode())
        return (await receiver.answer(handlers, delivery)).status_code

    def _sent_before(self, message: dict[str, Any] | None) -> dict[str, Any] | None:
        """The newest sent message of those ``message`` and its predecessors are."""

        while message is not None and message["direction"] != "sent":
            message = self._messages.get(message["in_reply_to"] or "")
        return message

    # ---------------------------------------------------------------- behaviour

    async def bounce(self, message_id: str, recipient: str, *, complained: bool = False) -> None:
        """Say that ``recipient`` of a sent message won't get it, or with ``complained`` that
        they reported it. Later sends to them are refused (``suppressed``), and the application
        of ``deliver_to()`` gets the event."""

        state = "complained" if complained else "bounced"
        message = self._messages[message_id]
        for place, item in enumerate(message["recipients"]):
            if _folded(item["address"]) == _folded(recipient):
                item.update(state=state, at=self._now())
                self.suppressed[_folded(recipient)] = state
                body = {
                    "message": {name: message[name] for name in ("id", "thread_id")},
                    "recipient": place,
                    "session": message["session"],
                }
                await self._send_event(f"mail.{state}", body)
                return
        raise KeyError(recipient)

    def decide(self, address: str, *, allow: bool) -> None:
        """Settle a proposed sender as an admin does: allowing puts it on the senders list, and
        denying takes it off if it was there."""

        proposal = self.proposals[_folded(address)]
        proposal.update(state="allowed" if allow else "denied", at=self._now())
        self.senders = self._allowed() - {_folded(address)}
        if allow:
            self.senders.add(_folded(address))

    def refuse(
        self,
        code: str,
        method: str = "*",
        path: str = "*",
        *,
        status: int = 409,
        detail: Mapping[str, Any] | None = None,
        retry_after: float | None = None,
        times: int = 1,
    ) -> None:
        """The next ``times`` calls of ``method`` and ``path`` (globs: ``"POST"``,
        ``"/v1/messages"``) are refused with ``code``, doing nothing: a refusal the fake's own
        attributes don't cause, such as ``mail_unavailable`` or ``too_many_calls``."""

        def error() -> ConnectionCallError:
            return _refusal(status, code, f"Refused ({code}).", detail, retry_after)

        self._fault(method, path, times, error, carried_out=False)

    def lose_answer(
        self, method: str = "POST", path: str = "/v1/messages", *, carried_out: bool, times: int = 1
    ) -> None:
        """The next ``times`` calls of ``method`` and ``path`` get no answer (a send, unless
        others are named): each is done all the same when ``carried_out``, and never arrives when
        not."""

        def error() -> ConnectionCallError:
            return ConnectionCallError("The connection broker is unreachable (ReadError).")

        self._fault(method, path, times, error, carried_out=carried_out)

    def _fault(
        self,
        method: str,
        path: str,
        times: int,
        error: Callable[[], ConnectionCallError],
        *,
        carried_out: bool,
    ) -> None:
        if times < 1:
            raise ValueError("times is at least 1.")
        self._faults.append(_Fault(method, path, times, error, carried_out))

    # ---------------------------------------------------------------- the slot side

    async def request(
        self,
        slot: str,
        method: str,
        path: str,
        *,
        query: Query | None = None,
        headers: Mapping[str, str] | None = None,
        body: bytes = b"",
    ) -> ConnectionResponse:
        if slot != self.slot:
            raise _refusal(404, "connection_unbound", f"No Release declares the slot {slot}.")
        checked_headers(path, headers, body)
        given = query_text(query)
        # A list of one value is that value, and an empty one isn't sent, as on the wire.
        one = {
            name: value if isinstance(value, str) else value[0]
            for name, value in given.items()
            if isinstance(value, str) or len(value) == 1
        }
        call = Call(method.upper(), path, one, body)
        self.requests.append(call)
        # The service refuses a name given more than once.
        for name, value in given.items():
            if isinstance(value, list) and len(value) > 1:
                raise _invalid(name, "is given once")
        for fault in self._faults:
            if fnmatch.fnmatchcase(call.method, fault.method) and fnmatch.fnmatchcase(
                path, fault.path
            ):
                fault.times -= 1
                if fault.times == 0:
                    self._faults.remove(fault)
                if fault.carried_out:
                    # Whatever it answers is lost, a refusal too.
                    with contextlib.suppress(ConnectionCallError):
                        self._answer(call)
                raise fault.error()
        return self._answer(call)

    def _answer(self, call: Call) -> ConnectionResponse:
        for method, pattern, scope, allowed, handler in _ROUTES:
            found = re.fullmatch(pattern, call.path)
            if found is None or method != call.method:
                continue
            self._check_declared(scope)
            unknown = sorted(set(call.query) - allowed)
            if unknown:
                raise _invalid(unknown[0], "isn't a field of this call")
            return handler(self, call, *(unquote(part) for part in found.groups()))
        if any(re.fullmatch(pattern, call.path) for _, pattern, *_ in _ROUTES):
            raise _refusal(422, "method_not_allowed", f"{call.path} doesn't take {call.method}.")
        raise _refusal(422, "path_not_allowed", f"There is no {call.path}.")

    def _check_declared(self, scope: str | None) -> None:
        if not self.mail_on:
            raise _refusal(
                409,
                "mail_off",
                "This install has no mail; its operator turns it on.",
                _by("mail", "operator"),
            )
        if not self.declared:
            raise _refusal(
                409, "mail_not_declared", "The serving Release doesn't declare email on this slot."
            )
        if not (self.scopes if scope is None else self.scopes & {scope}):
            raise _refusal(422, "scope_not_allowed", f"The slot doesn't declare {scope}.")

    # ---------------------------------------------------------------- helpers

    def _now(self) -> str:
        return _stamp(self._clock())

    def _allowed(self) -> set[str]:
        """``senders`` as they are compared, however a test wrote them."""

        return {_folded(sender) for sender in self.senders}

    def _sent_today(self) -> int:
        today = self._now()[:10]
        return sum(
            message["direction"] == "sent" and message["at"][:10] == today
            for message in self._messages.values()
        )

    def _resets_at(self) -> datetime:
        midnight = self._clock().replace(hour=0, minute=0, second=0, microsecond=0)
        return midnight + timedelta(days=1)

    def _record(
        self,
        *,
        direction: str,
        thread_id: str | None,
        sender: dict[str, Any],
        to: Iterable[str],
        cc: Iterable[str],
        subject: str,
        new_text: str,
        text: str,
        html: str | None,
        attachments: Iterable[EmailAttachment],
        in_reply_to: str | None,
    ) -> dict[str, Any]:
        """A message with the fields both directions have, its contents kept to be read."""

        number = next(self._ids)
        message_id = f"msg_{number:02d}"
        files = []
        for place, item in enumerate(attachments, start=1):
            part = f"att_{number:02d}_{place}"
            self._contents[message_id, part] = (item.content_type, item.content)
            files.append(
                {
                    "id": part,
                    "filename": item.filename,
                    "content_type": item.content_type,
                    "bytes": len(item.content),
                }
            )
        plain = "text/plain; charset=utf-8"
        self._contents[message_id, "new_text"] = (plain, new_text.encode())
        self._contents[message_id, "text"] = (plain, text.encode())
        if html is not None:
            self._contents[message_id, "html"] = ("text/html; charset=utf-8", html.encode())
        return {
            "id": message_id,
            "thread_id": thread_id or f"thr_{number:02d}",
            "direction": direction,
            "at": self._now(),
            "from": sender,
            "to": [{"address": address, "name": None} for address in to],
            "cc": [{"address": address, "name": None} for address in cc],
            "subject": subject,
            "new_text": new_text,
            "new_text_bytes": len(new_text.encode()),
            "text": text,
            "text_bytes": len(text.encode()),
            "html_bytes": None if html is None else len(html.encode()),
            "attachments": files,
            "in_reply_to": in_reply_to,
        }


# -------------------------------------------------------------------- the calls


def _settings(fake: FakeEmail, call: Call) -> ConnectionResponse:
    return _json(
        {
            "contract": CONTRACT,
            "address": fake.address,
            "display_name": fake.display_name,
            "senders": {
                "managed_in": "code" if fake.senders_in_code else "cloud",
                "addresses": sorted(fake._allowed()),
            },
            "wakes_on_new_mail": fake.wakes_on_new_mail,
            "sending": {
                "paused": fake.paused,
                "daily_cap": fake.daily_cap,
                "daily_cap_ceiling": fake.daily_cap_ceiling,
                "sent_today": fake._sent_today(),
                "resets_at": _stamp(fake._resets_at()),
            },
            "limits": {
                "recipients": fake.max_recipients,
                "message_bytes": fake.max_message_bytes,
                "call_bytes": MAX_BODY_BYTES,
            },
        }
    )


def _send(fake: FakeEmail, call: Call) -> ConnectionResponse:
    """Send a message, checked in the service's order: its shape, its key, what it answers, the
    limits, a pause, suppressed recipients, the daily cap."""

    body = _body(call, _SEND_FIELDS)
    for name in ("key", "text"):
        if not isinstance(body.get(name), str) or not body[name]:
            raise _invalid(name, "is a nonempty string")
    subject, html = body.get("subject"), body.get("html")
    if not isinstance(subject, str) or "\n" in subject or "\r" in subject:
        raise _invalid("subject", "is a string on one line")
    if html is not None and not isinstance(html, str):
        raise _invalid("html", "is a string")
    to, cc = _recipients(body)
    files = _files(body.get("attachments"))
    answered, session = body.get("in_reply_to"), body.get("session")
    if answered is not None and not isinstance(answered, str):
        raise _invalid("in_reply_to", "is a message's id")
    if session is not None:
        _check_session(session)

    said = {name: body.get(name) for name in _SEND_FIELDS - {"key", "session"}}
    said["cc"] = cc
    said["attachments"] = body.get("attachments") or []
    digest = hashlib.sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()
    before = fake._keys.get(body["key"])
    if before is not None:
        message_id, first = before
        if first != digest:
            raise _refusal(
                409,
                "send_key_reused",
                "An earlier call with this key sent another message.",
                {"message_id": message_id},
            )
        return _json({"replayed": True, "message": _as_sent(fake._messages[message_id])})

    thread = None
    if answered is not None:
        if answered not in fake._messages:
            raise _not_found()
        thread = fake._messages[answered]["thread_id"]
    _check_may_send(fake, [*to, *cc], body["text"], html, files)

    message = fake._record(
        direction="sent",
        thread_id=thread,
        sender={"address": fake.address, "name": fake.display_name},
        to=to,
        cc=cc,
        subject=subject,
        new_text=body["text"],
        text=body["text"],
        html=html,
        attachments=files,
        in_reply_to=answered,
    )
    state = fake.send_state
    message.update(
        state=state,
        session=session,
        recipients=[
            {"address": address, "state": state, "at": message["at"]} for address in [*to, *cc]
        ],
    )
    fake._messages[message["id"]] = message
    fake._keys[body["key"]] = (message["id"], digest)
    fake.sent.append(
        SentEmail(
            id=message["id"],
            key=body["key"],
            to=tuple(to),
            cc=tuple(cc),
            subject=subject,
            text=body["text"],
            html=html,
            attachments=tuple(files),
            in_reply_to=answered,
            session=session,
        )
    )
    return _json({"replayed": False, "message": _as_sent(message)})


def _check_may_send(
    fake: FakeEmail,
    recipients: list[str],
    text: str,
    html: str | None,
    files: list[EmailAttachment],
) -> None:
    # The parts as they travel, attachments in base64; the real message has headers too.
    size = len(text.encode()) + len((html or "").encode())
    size += sum(4 * math.ceil(len(item.content) / 3) for item in files)
    for limit, used, maximum in (
        ("recipients", len(recipients), fake.max_recipients),
        ("message_bytes", size, fake.max_message_bytes),
    ):
        if maximum is not None and used > maximum:
            raise _refusal(
                422,
                "mail_over_limit",
                f"The mail service takes at most {maximum} ({limit}).",
                {"maximum": maximum, **_by(limit, "mail_service")},
            )
    if fake.paused is not None:
        raise _refusal(
            409,
            "mail_sending_paused",
            "The Organization's sending is paused; the operator resumes it.",
            {"reason": fake.paused, **_by("sending", "operator")},
        )
    suppressed = {_folded(address): reason for address, reason in fake.suppressed.items()}
    stopped = [
        {"address": address, "reason": suppressed[_folded(address)]}
        for address in recipients
        if _folded(address) in suppressed
    ]
    if stopped:
        raise _refusal(
            409,
            "recipient_suppressed",
            "A recipient bounced or complained before; the operator can lift it.",
            {"recipients": stopped, **_by("suppressed_recipients", "operator")},
        )
    if fake._sent_today() >= fake.daily_cap:
        resets_at = fake._resets_at()
        below = fake.daily_cap < fake.daily_cap_ceiling
        raise _refusal(
            429,
            "mail_daily_cap_reached",
            "The Organization is at its daily cap; "
            + ("an admin can raise it." if below else "the operator can raise its ceiling."),
            {
                "daily_cap": fake.daily_cap,
                "daily_cap_ceiling": fake.daily_cap_ceiling,
                "resets_at": _stamp(resets_at),
                **(
                    _by("daily_cap", "organization_admin")
                    if below
                    else _by("daily_cap_ceiling", "operator")
                ),
            },
            math.ceil((resets_at - fake._clock()).total_seconds()),
        )


def _find_send(fake: FakeEmail, call: Call) -> ConnectionResponse:
    key = call.query.get("key")
    if not key:
        raise _invalid("key", "is a nonempty string")
    if key not in fake._keys:
        raise _not_found()
    return _json({"message": _as_sent(fake._messages[fake._keys[key][0]])})


def _waiting(fake: FakeEmail, call: Call) -> ConnectionResponse:
    waiting = [
        {name: value for name, value in message.items() if name != "text"}
        for message in fake._messages.values()
        if message["state"] == "waiting" and message["id"] not in fake._undelivered
    ]
    return _page(call, waiting, newest_first=False)


def _confirm(fake: FakeEmail, call: Call) -> ConnectionResponse:
    body = _body(call, frozenset({"messages", "session"}))
    ids, session = body.get("messages"), body.get("session")
    if not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids):
        raise _invalid("messages", "is a nonempty list of message ids")
    _check_session(session)
    items = []
    for message_id in ids:
        message = fake._messages.get(message_id)
        if message is None or message["direction"] != "received":
            items.append({"id": message_id, "outcome": "not_found", "picked_up": None})
            continue
        if message_id in fake._undelivered and message["state"] == "waiting":
            answered = fake._messages[message["in_reply_to"]]
            if answered["session"] != session:
                items.append({"id": message_id, "outcome": "reserved", "picked_up": None})
                continue
        if message["state"] == "waiting":
            message.update(state="picked_up", picked_up={"session": session, "at": fake._now()})
        mine = message["picked_up"]["session"] == session
        items.append(
            {
                "id": message_id,
                "outcome": "picked_up" if mine else "already_picked_up",
                "picked_up": message["picked_up"],
            }
        )
    return _json({"items": items})


def _list(fake: FakeEmail, call: Call) -> ConnectionResponse:
    query = call.query
    for name, values in (("direction", ("sent", "received")), ("state", ("waiting", "picked_up"))):
        if name in query and query[name] not in values:
            raise _invalid(name, f"is {' or '.join(values)}")
    search = query.get("search", "").casefold()
    listed = [
        {name: value for name, value in message.items() if name not in _TEXTS}
        for message in fake._messages.values()
        if all(message[name] == query[name] for name in _FILTERS if name in query)
        and search in _searched(message)
    ]
    return _page(call, listed, newest_first=True)


_FILTERS = ("direction", "state", "thread_id")


def _searched(message: Mapping[str, Any]) -> str:
    people = [message["from"], *message["to"], *message["cc"]]
    return "\n".join([message["subject"], *(item["address"] for item in people)]).casefold()


def _read(fake: FakeEmail, call: Call, message_id: str) -> ConnectionResponse:
    message = fake._messages.get(message_id)
    if message is None:
        raise _not_found()
    if call.query.get("include", "text") != "text":
        raise _invalid("include", "is text")
    without = set() if "include" in call.query else {"text"}
    shown = {name: value for name, value in message.items() if name not in without}
    for name in ("text", "new_text"):
        if name in shown and _size({"message": shown}) > MAX_BODY_BYTES:
            shown[name] = None
    return _json({"message": shown})


def _content(fake: FakeEmail, call: Call, message_id: str, part: str) -> ConnectionResponse:
    found = fake._contents.get((message_id, part))
    if found is None or message_id not in fake._messages:
        raise _not_found()
    offset = call.query.get("offset", "0")
    if not (offset.isascii() and offset.isdigit()):
        raise _invalid("offset", "is a number of bytes")
    content_type, content = found
    headers = (("content-type", content_type), ("x-content-bytes", str(len(content))))
    return ConnectionResponse(200, headers, content[int(offset) :][:MAX_BODY_BYTES])


def _propose(fake: FakeEmail, call: Call) -> ConnectionResponse:
    body = _body(call, frozenset({"address", "reason"}))
    address, reason = body.get("address"), body.get("reason")
    if not isinstance(address, str) or not _ADDRESS.fullmatch(address):
        raise _invalid("address", "is one bare address")
    if reason is not None and (not isinstance(reason, str) or "\n" in reason):
        raise _invalid("reason", "is one line")
    if fake.senders_in_code:
        raise _refusal(
            409,
            "senders_in_code",
            "The senders list is in the Agent's code; its developer edits it.",
        )
    address = _folded(address)
    proposal = fake.proposals.get(address)
    allowed = address in fake._allowed()
    if proposal is None or (proposal["state"] == "allowed") is not allowed:
        # New, added to the list since without being decided here, or removed from it since.
        state = "allowed" if allowed else "pending"
        proposal = {"address": address, "state": state, "at": fake._now(), "reason": reason}
        fake.proposals[address] = proposal
    return _json({"proposal": {name: proposal[name] for name in ("address", "state", "at")}})


_Handler = Callable[..., ConnectionResponse]
#: Each call: its method, its path, the scope it needs (None: either), the query it takes.
_ROUTES: tuple[tuple[str, str, str | None, frozenset[str], _Handler], ...] = (
    ("GET", r"/v1/settings", None, frozenset(), _settings),
    ("POST", r"/v1/messages", "mail:send", frozenset(), _send),
    ("GET", r"/v1/sends", "mail:send", frozenset({"key"}), _find_send),
    ("GET", r"/v1/waiting", "mail:read", frozenset({"limit", "cursor"}), _waiting),
    ("POST", r"/v1/waiting/confirm", "mail:read", frozenset(), _confirm),
    (
        "GET",
        r"/v1/messages",
        "mail:read",
        frozenset({"limit", "cursor", "search", *_FILTERS}),
        _list,
    ),
    ("GET", r"/v1/messages/([^/]+)", "mail:read", frozenset({"include"}), _read),
    ("GET", r"/v1/messages/([^/]+)/content/([^/]+)", "mail:read", frozenset({"offset"}), _content),
    ("POST", r"/v1/senders/proposals", "mail:read", frozenset(), _propose),
)


# -------------------------------------------------------------------- shapes


def _json(answer: Mapping[str, Any]) -> ConnectionResponse:
    return ConnectionResponse(200, (("content-type", "application/json"),), _encoded(answer))


def _encoded(answer: Mapping[str, Any]) -> bytes:
    return json.dumps(answer, ensure_ascii=False).encode()


def _size(answer: Mapping[str, Any]) -> int:
    """The bytes ``answer`` takes in what a call answers."""

    return len(_encoded(answer))


def _refusal(
    status: int,
    code: str,
    message: str,
    detail: Mapping[str, Any] | None = None,
    retry_after: float | None = None,
) -> ConnectionCallError:
    return ConnectionCallError(
        message, code=code, status=status, detail=detail, retry_after=retry_after
    )


def _invalid(name: str, why: str) -> ConnectionCallError:
    return _refusal(422, "mail_invalid", f"{name} {why}.", {"field": name})


def _not_found() -> ConnectionCallError:
    return _refusal(404, "mail_message_not_found", "The Agent has no such message.")


def _by(limit: str, changed_by: str) -> dict[str, Any]:
    return {"refused_by": {"limit": limit, "changed_by": changed_by}}


def _as_sent(message: Mapping[str, Any]) -> dict[str, Any]:
    names = ("id", "thread_id", "state", "at", "session", "in_reply_to", "recipients")
    return {name: message[name] for name in names}


_CURSOR = "after-"


def _page(call: Call, messages: list[dict[str, Any]], *, newest_first: bool) -> ConnectionResponse:
    """The page of ``messages`` after the ``cursor``, ending at ``limit`` or before the answer
    passes what one call carries."""

    limit, cursor = call.query.get("limit"), call.query.get("cursor")
    if limit is not None and not (limit.isascii() and limit.isdigit() and int(limit)):
        raise _invalid("limit", "is a number, 1 or more")
    rest = sorted(messages, key=_number, reverse=newest_first)
    if cursor is not None:
        # It names the last message answered, so what arrives or is taken between two pages
        # neither repeats nor skips another.
        if not (cursor.startswith(_CURSOR) and cursor.removeprefix(_CURSOR).isdecimal()):
            raise _invalid("cursor", "isn't a page's next_cursor")
        last = int(cursor.removeprefix(_CURSOR))
        rest = [
            item
            for item in rest
            if (_number(item) < last if newest_first else _number(item) > last)
        ]
    page: list[dict[str, Any]] = []
    size = _size({"items": [], "next_cursor": "0" * 64})
    for message in rest if limit is None else rest[: int(limit)]:
        if not page and "new_text" in message and size + _size(message) + 2 > MAX_BODY_BYTES:
            # Too large for any page: answered without its text, which is read as content.
            message = {**message, "new_text": None}
        size += _size(message) + 2
        if page and size > MAX_BODY_BYTES:
            break
        page.append(message)
    more = len(page) < len(rest)
    following = f"{_CURSOR}{_number(page[-1])}" if more else None
    return _json({"items": page, "next_cursor": following})


def _number(message: Mapping[str, Any]) -> int:
    """A message's place in the order the fake recorded them, which its id carries."""

    return int(message["id"].removeprefix("msg_"))


def _body(call: Call, allowed: frozenset[str]) -> dict[str, Any]:
    try:
        body = call.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise _invalid("body", "is a JSON object")
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise _invalid(unknown[0], "isn't a field of this call")
    return body


def _recipients(body: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    to, cc = body.get("to"), body.get("cc") or []
    seen: set[str] = set()
    for name, addresses in (("to", to), ("cc", cc)):
        if not isinstance(addresses, list):
            raise _invalid(name, "is a list of addresses")
        for place, address in enumerate(addresses):
            if not isinstance(address, str) or not _ADDRESS.fullmatch(address):
                raise _invalid(f"{name}[{place}]", "is one bare address")
            if _folded(address) in seen:
                raise _invalid(f"{name}[{place}]", "is there already")
            seen.add(_folded(address))
    if not to:
        raise _invalid("to", "names at least one address")
    return to, cc


def _files(attachments: Any) -> list[EmailAttachment]:
    if attachments is None:
        return []
    if not isinstance(attachments, list):
        raise _invalid("attachments", "is a list")
    return [_file(f"attachments[{place}]", item) for place, item in enumerate(attachments)]


def _file(name: str, item: Any) -> EmailAttachment:
    if not isinstance(item, dict) or set(item) != {"filename", "content_type", "content"}:
        raise _invalid(name, "has a filename, a content_type and its content")
    values: dict[str, Any] = item
    for part in ("filename", "content_type"):
        if not isinstance(values[part], str) or not values[part]:
            raise _invalid(f"{name}.{part}", "is a nonempty string")
    try:
        content = base64.b64decode(values["content"], validate=True)
    except (TypeError, ValueError):
        raise _invalid(f"{name}.content", "is base64") from None
    return EmailAttachment(values["filename"], values["content_type"], content)


def _check_session(session: Any) -> None:
    if (
        not isinstance(session, dict)
        or set(session) != {"id", "store_id"}
        or not isinstance(session["id"], str)
        or not session["id"]
    ):
        raise _invalid("session", "has an id and a store_id")
    store_id = session["store_id"]
    if store_id is not None and not (
        isinstance(store_id, str) and re.fullmatch(r"[0-9a-f]{32}", store_id)
    ):
        raise _invalid("session.store_id", "is 32 lowercase hex digits, or null")


def _checked_address(address: str) -> None:
    if not isinstance(address, str) or not _ADDRESS.fullmatch(address):
        raise ValueError(f"A sender is one bare address, not {address!r}.")


def _folded(address: str) -> str:
    return address.casefold()


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
