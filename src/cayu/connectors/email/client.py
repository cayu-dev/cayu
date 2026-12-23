"""An Agent's own email from its code, through a connection slot."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from cayu.connections import (
    CloudConnectionBroker,
    ConnectionCallError,
    ConnectionClient,
    ConnectionResponse,
    Query,
)

DEFAULT_SLOT = "email"
#: Failures that say the call left without its answer coming back. Every other code is the
#: service's refusal, one this release doesn't know included: the refused call sent nothing.
_ANSWER_LOST = frozenset(
    {
        "connector_failed",
        "upstream_failed",
        "upstream_invalid_response",
        "upstream_response_too_large",
        "upstream_status",
    }
)


class EmailError(Exception):
    """An email call that failed; its text is the service's own message, which says who can
    change what refused it.

    ``code`` is the refusal's (``mail_invalid``, ``mail_daily_cap_reached``,
    ``recipient_suppressed``, ``connection_unbound``, ...), or None when no readable answer came.
    ``detail`` is what else the refusal held, by name (``field``, ``maximum``, ``refused_by``,
    ``recipients``, ``resets_at``, ...); ``status`` its HTTP status and ``retry_after`` the
    seconds to wait, when known.

    ``ambiguous`` is true only for a send whose answer was lost: it may have been sent. Send it
    again with the same ``key`` and the same message, which is safe however often. A refusal means
    only that the refused call sent nothing: an earlier call with the same key may have, as
    ``send_key_reused`` says. So never send a message under another key after a call that sends it
    went unanswered, also when a repeat of that call is then refused."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        detail: Mapping[str, Any] | None = None,
        status: int | None = None,
        retry_after: float | None = None,
        ambiguous: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.detail: dict[str, Any] = dict(detail or {})
        self.status = status
        self.retry_after = retry_after
        self.ambiguous = ambiguous


@dataclass(frozen=True)
class EmailAttachment:
    """A file a message carries."""

    filename: str
    content_type: str
    content: bytes = field(repr=False)


@dataclass(frozen=True)
class EmailContent:
    """Bytes of one part of a message, from ``offset`` on; ``total_bytes`` is the whole part's
    size, or None when the answer didn't say."""

    content: bytes = field(repr=False)
    content_type: str | None
    offset: int
    total_bytes: int | None

    @property
    def next_offset(self) -> int | None:
        """Where the rest of the part starts; None at its end."""

        end = self.offset + len(self.content)
        if not self.content or self.total_bytes is None or end >= self.total_bytes:
            return None
        return end


class EmailClient:
    """The Agent's own email through ``slot`` of ``client`` (default: Cayu Cloud's broker), for
    code such as a workflow or a task handler. Each answer is the service's JSON as it gives it,
    so a field a later service adds is there too; each failure is an ``EmailError``.

    A ``session`` is ``{"id": ..., "store_id": ...}``: a session's id and the identity of the
    session store that holds it (``SessionStore.read_store_identity()``, or None for a store
    without one). A session id is unique only in its store, so both are required.

    An argument of the wrong type raises ``ValueError`` unsent; what an address, a size or a
    message may be is the service's to say."""

    def __init__(self, client: ConnectionClient | None = None, slot: str = DEFAULT_SLOT) -> None:
        resolved = client if client is not None else CloudConnectionBroker.from_environment()
        if resolved is None:
            raise ValueError(
                "This process has no connection client: outside Cayu Cloud, give one, such as "
                "cayu.connectors.email.testing.FakeEmail()."
            )
        self._client = resolved
        self._slot = slot

    def __repr__(self) -> str:
        return f"EmailClient(slot={self._slot!r})"

    @property
    def slot(self) -> str:
        return self._slot

    async def settings(self) -> dict[str, Any]:
        """The Agent's ``address`` and ``display_name``, the ``senders`` allowed to write to it,
        whether it ``wakes_on_new_mail``, and the ``sending`` state and ``limits`` in force."""

        return await self._json("GET", "/v1/settings")

    async def send(
        self,
        to: Iterable[str],
        subject: str,
        text: str,
        *,
        key: str,
        cc: Iterable[str] = (),
        html: str | None = None,
        attachments: Iterable[EmailAttachment] = (),
        in_reply_to: str | None = None,
        session: Mapping[str, str | None] | None = None,
    ) -> dict[str, Any]:
        """Send ``text`` (and ``html``, the same message as HTML) as the Agent's address to the
        bare addresses ``to`` and ``cc``: ``{"replayed", "message"}``, the message with its
        ``id``, ``thread_id``, ``state`` and each recipient's.

        ``key`` makes a repeat the same send: the same key with the same message sends nothing
        and answers the message as it stands (``replayed`` true), and with another message is
        refused (``send_key_reused``). The service keeps a digest of it. A send whose answer was
        lost raises an ``ambiguous`` ``EmailError``: call again with the same key and message.

        ``in_reply_to`` is the id of a message, sent or received, that this one answers; it adds
        no recipient. ``session`` is the session a reply goes back to."""

        if not isinstance(key, str) or not key:
            raise ValueError("key is a nonempty string naming what must be sent once.")
        body: dict[str, Any] = {
            "key": key,
            "to": _addresses(to, "to"),
            "subject": _text(subject, "subject"),
            "text": _text(text, "text"),
        }
        copied = _addresses(cc, "cc")
        if copied:
            body["cc"] = copied
        if html is not None:
            body["html"] = _text(html, "html")
        files = [_attachment(item) for item in attachments]
        if files:
            body["attachments"] = files
        if in_reply_to is not None:
            body["in_reply_to"] = _id(in_reply_to, "in_reply_to")
        if session is not None:
            body["session"] = _session(session)
        answer = await self._json("POST", "/v1/messages", body=body, send=True)
        _message(answer, ambiguous=True)
        return answer

    async def find_send(self, key: str) -> dict[str, Any] | None:
        """The message sent under ``key`` as it stands now, or None when the service has none
        yet. It never sends. None is never proof that the message wasn't or won't be sent: a
        send still on its way can record it afterwards. To have it sent, ``send`` it again with
        the same key."""

        if not isinstance(key, str) or not key:
            raise ValueError("key is the nonempty string the message was sent with.")
        try:
            answer = await self._json("GET", "/v1/sends", query={"key": key})
        except EmailError as error:
            if error.code == "mail_message_not_found":
                return None
            raise
        return _message(answer)

    async def waiting(
        self, *, limit: int | None = None, cursor: str | None = None
    ) -> dict[str, Any]:
        """The mail no session has taken yet, oldest first: ``{"items", "next_cursor"}``, each
        with its ``new_text``. Reading it takes nothing: ``confirm`` does."""

        return await self._json("GET", "/v1/waiting", query=_page(limit, cursor))

    async def confirm(
        self, messages: Iterable[str], session: Mapping[str, str | None]
    ) -> list[dict[str, Any]]:
        """Say that ``session`` has the ``messages`` (ids), once they are part of what it keeps:
        each one's ``outcome`` in the order given. ``picked_up`` is this session's, now or since
        an earlier confirm; ``already_picked_up`` is another session's, to be left to it;
        ``reserved`` is a reply still on its way to the session it answers, which nobody has yet:
        leave it, and confirm it only if it shows up in the waiting mail afterwards;
        ``not_found`` isn't a received message."""

        if isinstance(messages, (str, bytes)):
            raise ValueError("messages is a list of message ids, not one text.")
        ids = [_id(message, "messages") for message in messages]
        if not ids:
            raise ValueError("messages names at least one message.")
        answer = await self._json(
            "POST", "/v1/waiting/confirm", body={"messages": ids, "session": _session(session)}
        )
        items = answer.get("items")
        if not isinstance(items, list):
            raise EmailError("The email service's answer is malformed.")
        return items

    async def list_messages(
        self,
        *,
        direction: str | None = None,
        state: str | None = None,
        thread_id: str | None = None,
        search: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """The Agent's mail, sent and received, newest first and without its texts:
        ``{"items", "next_cursor"}``. ``direction`` is ``sent`` or ``received``, ``state``
        ``waiting`` or ``picked_up``, and ``search`` matches the subject and the addresses."""

        query = _page(limit, cursor)
        for name, value in (
            ("direction", direction),
            ("state", state),
            ("thread_id", thread_id),
            ("search", search),
        ):
            if value is not None:
                query[name] = _text(value, name)
        return await self._json("GET", "/v1/messages", query=query)

    async def read_message(self, message_id: str, *, include_text: bool = False) -> dict[str, Any]:
        """One message with its ``new_text`` (without quoted history), and with
        ``include_text`` its full ``text`` too. A text too large for one answer is None, with
        its size beside it: read it with ``read_content``."""

        path = f"/v1/messages/{_segment(message_id, 'message_id')}"
        query = {"include": "text"} if include_text else {}
        return _message(await self._json("GET", path, query=query))

    async def read_content(self, message_id: str, part: str, *, offset: int = 0) -> EmailContent:
        """The bytes of a message's ``part`` from ``offset``: ``new_text``, ``text``, ``html``,
        or an attachment's id. One answer may hold less than the rest: go on from its
        ``next_offset`` until that is None."""

        if type(offset) is not int or offset < 0:
            raise ValueError("offset is a number of bytes, 0 or more.")
        path = f"/v1/messages/{_segment(message_id, 'message_id')}/content/{_segment(part, 'part')}"
        response = await self._call("GET", path, query={"offset": str(offset)} if offset else {})
        size = response.header("x-content-bytes") or ""
        return EmailContent(
            content=response.body,
            content_type=response.header("content-type"),
            offset=offset,
            total_bytes=int(size) if size.isascii() and size.isdigit() else None,
        )

    async def propose_sender(self, address: str, reason: str | None = None) -> dict[str, Any]:
        """Ask a person to let ``address`` write to the Agent, with one line of ``reason``:
        ``{"address", "state", "at"}``, the state ``pending``, ``allowed`` or ``denied``. It lets
        nothing in by itself, and asking again changes nothing."""

        body = {"address": _text(address, "address")}
        if reason is not None:
            body["reason"] = _text(reason, "reason")
        answer = await self._json("POST", "/v1/senders/proposals", body=body)
        proposal = answer.get("proposal")
        if not isinstance(proposal, dict):
            raise EmailError("The email service's answer is malformed.")
        return proposal

    async def _json(
        self,
        method: str,
        path: str,
        *,
        query: Query | None = None,
        body: Mapping[str, Any] | None = None,
        send: bool = False,
    ) -> dict[str, Any]:
        response = await self._call(method, path, query=query, body=body, send=send)
        try:
            answer = json.loads(response.body)
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            raise EmailError("The email service's answer is malformed.", ambiguous=send)
        return answer

    async def _call(
        self,
        method: str,
        path: str,
        *,
        query: Query | None = None,
        body: Mapping[str, Any] | None = None,
        send: bool = False,
    ) -> ConnectionResponse:
        """The service's answer to one call; ``send`` says that losing it leaves a message that
        may have gone."""

        content = b"" if body is None else json.dumps(body, ensure_ascii=False).encode()
        try:
            response = await self._client.request(
                self._slot, method, path, query=query or None, body=content
            )
        except ConnectionCallError as error:
            lost = error.code is None or error.code in _ANSWER_LOST
            raise EmailError(
                str(error),
                code=error.code,
                detail=error.detail,
                status=error.status,
                retry_after=error.retry_after,
                ambiguous=send and lost,
            ) from error
        if response.status != 200:
            raise EmailError(
                f"The email service answered HTTP {response.status}.",
                status=response.status,
                ambiguous=send,
            )
        return response


def _message(answer: Mapping[str, Any], *, ambiguous: bool = False) -> dict[str, Any]:
    message = answer.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("id"), str):
        raise EmailError("The email service's answer is malformed.", ambiguous=ambiguous)
    return message


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} is a string.")
    return value


def _id(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is a message's id, a nonblank string.")
    return value


def _segment(value: object, name: str) -> str:
    """``value`` as one segment of a path."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is a nonblank string.")
    return quote(value, safe="")


def _addresses(value: Iterable[str], name: str) -> list[str]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} is a list of addresses, not one text.")
    addresses = list(value)
    if not all(isinstance(address, str) for address in addresses):
        raise ValueError(f"{name} is a list of addresses, each a string.")
    return addresses


def _attachment(item: EmailAttachment) -> dict[str, str]:
    if not isinstance(item, EmailAttachment) or not isinstance(item.content, bytes):
        raise ValueError("attachments is a list of EmailAttachment, each with its content's bytes.")
    return {
        "filename": item.filename,
        "content_type": item.content_type,
        "content": base64.b64encode(item.content).decode(),
    }


def _session(session: Mapping[str, str | None]) -> dict[str, str | None]:
    if not isinstance(session, Mapping) or set(session) != {"id", "store_id"}:
        raise ValueError(
            "session has an id and a store_id (its session store's identity, or None for a "
            "store without one)."
        )
    session_id, store_id = session["id"], session["store_id"]
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("session.id is a session's id, a nonempty string.")
    if store_id is not None:
        store_id = _text(store_id, "session.store_id")
    return {"id": session_id, "store_id": store_id}


def _page(limit: int | None, cursor: str | None) -> dict[str, str]:
    query: dict[str, str] = {}
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit, when given, is a whole number, 1 or more.")
        query["limit"] = str(limit)
    if cursor is not None:
        query["cursor"] = _text(cursor, "cursor")
    return query
