"""Who a notice is for, what it is about, and the values it holds (``cayu.notices``)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, model_validator

from cayu._notice_questions import read_question, stored_question
from cayu._validation import (
    DURABLE_EVENT_LIMITS,
    MAX_SESSION_ID_BYTES,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)

if TYPE_CHECKING:
    from cayu.notices import Notice

_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")

NoticeFieldType = Literal["text", "number", "amount", "date"]
#: The order a sorted list shows the types in, so values of two types are never compared.
_TYPE_ORDER: tuple[NoticeFieldType, ...] = ("amount", "number", "date", "text")
#: Longest role, in UTF-8 bytes. PostgreSQL refuses a B-tree entry over 2704 bytes, and the
#: index that lists a role's notices holds, in one entry, an 8-byte header, the role, the
#: status (at most 12 bytes) and the key (at most ``MAX_SESSION_ID_BYTES``). Each text
#: carries a 4-byte length and up to 3 bytes of padding.
NOTICE_ROLE_MAX_BYTES = 2704 - 8 - 12 - MAX_SESSION_ID_BYTES - 3 * (4 + 3)
_DECIMAL = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
_CURRENCY = re.compile(r"[A-Z0-9._-]{1,16}")
# What RFC 3986 lets a path, query and fragment hold. It leaves out a backslash, which a
# browser reads as a slash, and spaces, control characters and other scripts.
_LINK_REST = r"(?:[A-Za-z0-9\-._~!$&'()*+,;=:@/?#]|%[0-9A-Fa-f]{2})*"
_LINK = re.compile(
    # A host and port, without the user part that can pass for one.
    r"https://(?:[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?|\[[0-9A-Fa-f:.]+\])(?::[0-9]{1,5})?"
    rf"(?:[/?#]{_LINK_REST})?"
    # A path; ``//host`` would name another site.
    rf"|/(?!/){_LINK_REST}"
)


@dataclass(frozen=True, slots=True)
class NoticeAmount:
    """An exact amount of money, for a notice's ``fields``."""

    amount: Decimal | int
    currency: str


NoticeFieldValue = str | int | Decimal | date | NoticeAmount


class NoticeField(BaseModel):
    """One named value of a notice. ``value`` is its exact text: a plain decimal for a
    ``number`` or an ``amount``, ``YYYY-MM-DD`` for a ``date``."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    name: str
    type: NoticeFieldType
    value: str
    currency: str | None = None

    @model_validator(mode="after")
    def _checked(self) -> NoticeField:
        require_durable_clean_nonblank(self.name, "A notice field's name")
        if (self.currency is not None) != (self.type == "amount"):
            raise ValueError("A notice field has a currency when it is an amount, and only then.")
        if self.currency is not None and _CURRENCY.fullmatch(self.currency) is None:
            raise ValueError("A currency is 1 to 16 of A-Z, 0-9, '.', '_' and '-', such as USD.")
        if self.type == "text":
            require_durable_nonblank(self.value, "A notice field's text")
        elif self.type == "date":
            if date.fromisoformat(self.value).isoformat() != self.value:
                raise ValueError("A notice field's date must be written YYYY-MM-DD.")
        elif _DECIMAL.fullmatch(self.value) is None:
            raise ValueError("A notice field's number must be a plain decimal.")
        return self


def _decimal(value: object, name: str) -> str:
    # ``type`` and not ``isinstance``: a bool is an int, and a float is never exact.
    if type(value) is not int and type(value) is not Decimal:
        raise TypeError(f"Notice field {name!r}: pass a number as int or Decimal, not a float.")
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"Notice field {name!r}: a number must be finite.")
    exponent = number.as_tuple().exponent
    assert isinstance(exponent, int)
    # ``Decimal("1E+999999999")`` is short, and a gigabyte once written out.
    if max(number.adjusted(), -exponent) >= DURABLE_EVENT_LIMITS.max_bytes:
        raise ValueError(f"Notice field {name!r}: the number is too long to store.")
    return format(number, "f")


def _field(name: str, value: object) -> NoticeField:
    if type(name) is not str:
        raise TypeError("A notice field's name must be a string.")
    if type(value) is str:
        return NoticeField(name=name, type="text", value=value)
    if type(value) is date:
        return NoticeField(name=name, type="date", value=value.isoformat())
    if type(value) is NoticeAmount:
        return NoticeField(
            name=name, type="amount", value=_decimal(value.amount, name), currency=value.currency
        )
    if type(value) is int or type(value) is Decimal:
        return NoticeField(name=name, type="number", value=_decimal(value, name))
    raise TypeError(
        f"Notice field {name!r} must be a str, int, Decimal, date or NoticeAmount, "
        f"not {type(value).__name__}."
    )


def notice_fields(fields: Mapping[str, NoticeFieldValue] | None) -> tuple[NoticeField, ...]:
    """``fields`` as a notice keeps them, in the order given."""

    if fields is None:
        return ()
    if not isinstance(fields, Mapping):
        raise TypeError("fields must map names to values.")
    return tuple(_field(name, value) for name, value in fields.items())


def _name(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a string.")
    return require_durable_clean_nonblank(value, what)


def notice_role(value: object) -> str:
    """Validate a notice's role the way every store does."""

    role = _name(value, "role")
    if len(role.encode("utf-8")) > NOTICE_ROLE_MAX_BYTES:
        raise ValueError(f"role must not exceed {NOTICE_ROLE_MAX_BYTES} UTF-8 bytes.")
    return role


def notice_link(value: object) -> str:
    """Validate a notice's link: an ``https`` address, or a path on the application's site.

    Only what is known to be safe to click passes, so ``javascript:``, ``http:``, a user
    part before the host, a backslash and ``//host`` are all refused.
    """

    link = _name(value, "link")
    if _LINK.fullmatch(link) is None:
        raise ValueError(
            "link must be an https:// address without a user part, or a path that starts "
            "with one '/', with any other character percent-encoded."
        )
    return link


def checked_details(
    *, role: object, agent: object, link: object, fields: Mapping[str, NoticeFieldValue] | None
) -> dict[str, Any]:
    """The four details as :class:`~cayu.notices.Notice` holds them, validated."""

    return {
        "role": None if role is None else notice_role(role),
        "agent": None if agent is None else _name(agent, "agent"),
        "link": None if link is None else notice_link(link),
        "fields": notice_fields(fields),
    }


def stored_notice_details(notice: Notice) -> str | None:
    """The role, agent, link, fields, question and answer as a store keeps them beside the
    record; ``None`` when the notice has none."""

    details = {
        "role": notice.role,
        "agent": notice.agent,
        "link": notice.link,
        "fields": [field.model_dump(exclude_none=True) for field in notice.fields] or None,
    }
    details = {name: value for name, value in details.items() if value is not None}
    details |= stored_question(notice)
    return json.dumps(details, ensure_ascii=False, separators=(",", ":")) if details else None


def with_notice_details(notice: Notice, stored: str | None) -> Notice:
    """``notice`` with the details ``stored_notice_details`` wrote for it.

    What this release can't read, such as a newer one's kind of field after a rollback, is
    left out with a warning: it must not hide the notice, or the page of notices it is on.
    """

    if stored is None:
        return notice
    try:
        details = json.loads(stored)
        known = {name: details.get(name) for name in ("role", "agent", "link")}
        listed = list(details.get("fields", ()))
    except (ValueError, TypeError, AttributeError):
        _LOG.warning("Notice %r has details this release can't read.", notice.key)
        return notice
    fields = []
    for field in listed:
        try:
            fields.append(NoticeField.model_validate(field))
        except ValueError:
            _LOG.warning("Notice %r has a field this release can't read.", notice.key)
    try:
        asked = read_question(notice, details)
    except (ValueError, TypeError, KeyError):
        _LOG.warning("Notice %r asks a question this release can't read.", notice.key)
        asked = {}
    return notice.model_copy(update={**known, "fields": tuple(fields), **asked})


def only_settled(current: Notice | None, changed: Notice) -> bool:
    """Whether ``changed`` acknowledges or resolves ``current``.

    A store then writes ``settled_details``. Raising the notice replaces the details, and
    either keeps the status or opens another occurrence.
    """

    return (
        current is not None
        and changed.occurrence == current.occurrence
        and changed.status != current.status
    )


def settled_details(stored: str | None, changed: Notice) -> str | None:
    """The details ``stored`` for a notice, with what ``changed`` settles: the answer or the
    reason, and the words the question now goes with. The rest stays as it is, with
    whatever this release can't read."""

    asked = stored_question(changed)
    if not asked:
        return stored
    try:
        details = {} if stored is None else dict(json.loads(stored))
    except (ValueError, TypeError):
        return stored
    return json.dumps({**details, **asked}, ensure_ascii=False, separators=(",", ":"))


def redacted_details(
    redact: Callable[[Any], Any],
    *,
    role: object,
    agent: object,
    link: object,
    fields: Mapping[str, NoticeFieldValue] | None,
) -> dict[str, Any]:
    """The details given, for ``NoticeStore.raise_notice``, with secrets redacted from text.

    A name, a link, a number or a date with part of it replaced would say something else,
    so one that holds a secret is refused.
    """

    def whole(value: object, what: str) -> None:
        if type(value) is str and redact(value) != value:
            raise ValueError(f"A notice's {what} holds a configured secret.")

    given = {
        name: value
        for name, value in (("role", role), ("agent", agent), ("link", link))
        if value is not None
    }
    for what, value in given.items():
        whole(value, what)
    if fields is None:
        return given
    if not isinstance(fields, Mapping):
        raise TypeError("fields must map names to values.")
    clean: dict[str, NoticeFieldValue] = {}
    for name, value in fields.items():
        # First, because an error about the value repeats the name.
        whole(name, "field name")
        field = _field(name, value)
        if field.type == "text":
            clean[name] = redact(field.value)
        else:
            whole(field.value, "field value")
            whole(field.currency, "field currency")
            clean[name] = value
    return {**given, "fields": clean}


def shown_details(notice: Notice, redact: Callable[[Any], Any]) -> dict[str, Any]:
    """The details as they leave the process, redacted for the secrets known now.

    A link that holds one is left out, and a number or date that holds one becomes text.
    """

    def shown(field: NoticeField) -> NoticeField:
        value = redact(field.value)
        if value == field.value and redact(field.currency) == field.currency:
            return field.model_copy(update={"name": redact(field.name)})
        return NoticeField(name=redact(field.name), type="text", value=value)

    return {
        "role": redact(notice.role),
        "agent": redact(notice.agent),
        "link": notice.link if redact(notice.link) == notice.link else None,
        "fields": [shown(field) for field in notice.fields],
    }


def sorted_by_field(
    rows: Iterable[_T],
    name: str,
    *,
    fields: Callable[[_T], Sequence[NoticeField]],
    descending: bool = False,
) -> list[_T]:
    """``rows`` by their field ``name`` (see :func:`cayu.notices.sort_notices`)."""

    groups: dict[tuple[int, str], list[tuple[Any, _T]]] = {}
    without: list[_T] = []
    for row in rows:
        field = next((field for field in fields(row) if field.name == name), None)
        if field is None:
            without.append(row)
            continue
        numeric = field.type in ("amount", "number")
        value: Any = Decimal(field.value) if numeric else field.value
        group = (_TYPE_ORDER.index(field.type), field.currency or "")
        groups.setdefault(group, []).append((value, row))
    # Python's sort keeps equal values in the order given, reversed or not.
    return [
        row
        for group in sorted(groups)
        for _, row in sorted(groups[group], key=lambda pair: pair[0], reverse=descending)
    ] + without
