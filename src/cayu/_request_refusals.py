"""Marks on the errors that refuse a request before its run starts, for the dispatcher.

Put back, a queued dispatch holds up every later one of its session. So the place that raises
such an error says here what the dispatcher can't tell from its type or text. The error itself
stays as it is: a direct caller catches, and a report shows, what they would without the mark.
An error without a mark can go away while the request stays the same, such as a busy session or
a store that did not answer.
"""

from __future__ import annotations

from typing import TypeVar

Refusal = TypeVar("Refusal", bound=Exception)

_MARK = "_cayu_request_refusal"
_NEVER_STARTS = "never starts"
_MISSING_HERE = "missing here"


def never_starts(error: Refusal) -> Refusal:
    """The request contradicts what is recorded for its session, or itself.

    No worker can ever start it, and waiting changes nothing.
    """

    setattr(error, _MARK, _NEVER_STARTS)
    return error


def missing_here(error: Refusal) -> Refusal:
    """This application lacks a provider, an agent, a tool or an environment.

    The request itself may be fine: an application that has it can run it.
    """

    setattr(error, _MARK, _MISSING_HERE)
    return error


def is_never_starts(error: BaseException) -> bool:
    return getattr(error, _MARK, None) == _NEVER_STARTS


def is_missing_here(error: BaseException) -> bool:
    return getattr(error, _MARK, None) == _MISSING_HERE
