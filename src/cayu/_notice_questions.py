"""Notices that ask a person something, and what came of it (``cayu.notices``)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from cayu._validation import require_durable_nonblank

if TYPE_CHECKING:
    from cayu.notices import Notice

NoticeQuestionState = Literal["open", "answered", "withdrawn", "expired", "acknowledged"]

#: Finds the stored details that hold a deadline (``stored_question``), as a LIKE pattern.
STORED_DEADLINE = '%"answer_by":%'


class NoticeQuestion(BaseModel):
    """What a notice asks: one of ``choices``, or free text without them.

    ``answer_by`` is when the question expires, with a time zone. The notice's title and
    text say what the question is.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    choices: tuple[str, ...] = ()
    answer_by: datetime | None = None

    @field_validator("choices")
    @classmethod
    def _choices(cls, choices: tuple[str, ...]) -> tuple[str, ...]:
        for choice in choices:
            require_durable_nonblank(choice, "A question's choice")
        if len(frozenset(choices)) != len(choices):
            raise ValueError("A question's choices must differ from each other.")
        return choices

    @field_validator("answer_by")
    @classmethod
    def _answer_by(cls, answer_by: datetime | None) -> datetime | None:
        if answer_by is None:
            return None
        if answer_by.utcoffset() is None:
            raise ValueError("answer_by must have a time zone.")
        return answer_by.astimezone(UTC)


class NoticeAnswer(BaseModel):
    """What a person answered, who they are and when."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    by: str | None
    at: datetime


def _digest(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


def question_identity(
    question: NoticeQuestion | None, *, title: str, text: str | None, details: Mapping[str, Any]
) -> str | None:
    """What makes two raises the same question, taken before anything is cut to fit.

    The deadline isn't part of it, or ``answer_by=now + 1 hour`` would ask again on every
    pass; nor are the role, agent and severity, which may change on an open question.
    """

    if question is None:
        return None
    return _digest(
        {
            "title": title,
            "text": text,
            "choices": question.choices,
            "link": details["link"],
            "fields": [field.model_dump() for field in details["fields"]],
        }
    )


def question_state(notice: Notice, now: datetime) -> NoticeQuestionState | None:
    """What has come of ``notice``'s question by ``now``; ``None`` when it asks nothing."""

    if notice.question is None:
        return None
    if notice.answer is not None:
        return "answered"
    if notice.status == "acknowledged":
        # Only a release without questions acknowledges one.
        return "acknowledged"
    ended = notice.resolved_at if notice.status == "resolved" else notice.replaced_at or now
    answer_by = notice.question.answer_by
    if answer_by is not None and ended is not None and ended >= answer_by:
        return "expired"
    return "open" if notice.status == "open" and notice.replaced_at is None else "withdrawn"


def waits_on_person(notice: Notice, now: datetime) -> bool:
    """Whether anyone can still do something about ``notice``.

    The one place that decides it. ``status`` alone can't: nothing is written when a
    question's deadline passes, so an expired question is still stored as open, and so is
    an occurrence that a later one replaced while it was open.
    """

    if notice.status != "open" or notice.replaced_at is not None:
        return False
    return question_state(notice, now) != "expired"


def _written_for(notice: Notice) -> str:
    # A release without questions rewrites a notice and leaves what is kept beside it, so
    # that says which occurrence and words it belongs to.
    return _digest([notice.occurrence, notice.title, notice.text])


def stored_question(notice: Notice) -> dict[str, Any]:
    """The question, its answer and the reason it was resolved, as they are kept beside the
    record. Who answered and when are the record's own acknowledgement."""

    stored: dict[str, Any] = {}
    if notice.question is not None:
        stored["question"] = {
            **notice.question.model_dump(mode="json", exclude_defaults=True),
            "identity": notice.question_identity,
            "of": _written_for(notice),
        }
        if notice.answer is not None:
            stored["question"]["answer"] = notice.answer.text
    if notice.resolved_reason is not None:
        stored["resolution"] = {"reason": notice.resolved_reason, "of": _written_for(notice)}
    return stored


def read_question(notice: Notice, details: Mapping[str, Any]) -> dict[str, Any]:
    """The ``Notice`` values ``stored_question`` wrote for it.

    Nothing when they were written for another occurrence or other words: that notice asks
    nothing any more. Raises ``ValueError``, ``KeyError`` or ``TypeError`` for a question
    this release can't read.
    """

    found: dict[str, Any] = {}
    resolution = details.get("resolution")
    if (
        resolution is not None
        and notice.status == "resolved"
        and resolution["of"] == _written_for(notice)
    ):
        found["resolved_reason"] = str(resolution["reason"])
    question = details.get("question")
    if question is None or question["of"] != _written_for(notice):
        return found
    question = dict(question)
    del question["of"]
    identity, answer = question.pop("identity"), question.pop("answer", None)
    found |= {
        "question": NoticeQuestion.model_validate(question),
        "question_identity": str(identity),
    }
    if answer is not None:
        if notice.acknowledged_at is None:
            raise ValueError("An answer has no time.")
        found["answer"] = NoticeAnswer(
            text=answer, by=notice.acknowledged_by, at=notice.acknowledged_at
        )
    return found
