"""An Agent's own email address from code and as tools, through an application's ``email`` connection slot.

``EmailClient(client=None, slot="email")`` sends mail as the Agent's address and takes, lists and
reads the mail it received, each call raising ``EmailError`` with the refusal's code. A ``send``
names a ``key`` that makes it the same send however often it is repeated, and ``find_send`` looks
one up. The hosting service keeps the address, the mail and the list of allowed senders, and the
application holds no mail credential: it needs a Cayu Cloud that serves agent email.
``cayu.connectors.email.testing.FakeEmail`` answers a test's calls from memory and sends nothing.
``tools(client=None, slot="email")`` answers ``email_take_mail``, ``email_list_mail`` and
``email_read_mail``; with ``include_writes=True`` also ``email_send`` and
``email_propose_sender``. ``approval_policy(inner)`` asks for approval before each send;
``review_fields()`` shows the approver all of it. ``resume_on_reply(app, slot="email")`` gives a
session the replies to mail it sent, which an agent with ``email_send`` has already. See ``docs/agent-email.md``.
"""

from typing import Any as _Any

from cayu._api import resolve_export as _resolve_export
from cayu._api import wildcard_names as _wildcard_names
from cayu.connectors.email._exports import EXPORTS as _EXPORTS
from cayu.connectors.email._exports import PUBLIC_NAMES as _PUBLIC_NAMES

__all__ = _wildcard_names(_PUBLIC_NAMES, _EXPORTS)


def __getattr__(name: str) -> _Any:
    return _resolve_export(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
