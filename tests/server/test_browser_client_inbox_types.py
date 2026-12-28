"""The browser client's hand-written inbox types name what the server's models have.

`client.d.ts` is served as it is, and nothing generates it. A field or a word that only the
server knows would reach an application's own page without a type.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import pytest

pytest.importorskip("fastapi")

from pydantic import BaseModel

from cayu.server import inbox

_TYPES = Path(inbox.__file__).parent / "browser_client" / "client.d.ts"
_SOURCE = re.sub(r"/\*.*?\*/", "", _TYPES.read_text(encoding="utf-8"), flags=re.S)
_ALIASES = dict(re.findall(r"^export type (Inbox\w+) =((?:\n  \|.*|.*)+)", _SOURCE, re.M))


def _block(source: str, start: int) -> str:
    """The text between the brace at ``start`` and the one that closes it."""

    depth = 0
    for index in range(start, len(source)):
        depth += {"{": 1, "}": -1}.get(source[index], 0)
        if depth == 0:
            return source[start + 1 : index]
    raise AssertionError("A brace in client.d.ts isn't closed.")


def _interfaces() -> dict[str, str]:
    return {
        found[1]: _block(_SOURCE, found.end() - 1)
        for found in re.finditer(r"^export interface (Inbox\w+) \{", _SOURCE, re.M)
    }


def _fields(body: str) -> dict[str, str]:
    """Each field of a type's body with the text of its type."""

    fields: dict[str, str] = {}
    at = 0
    while found := re.compile(r"\s*;?\s*(\w+)\??:\s*").match(body, at):
        at = found.end()
        depth = 0
        while at < len(body) and (depth or body[at] not in "\n;"):
            depth += {"{": 1, "}": -1}.get(body[at], 0)
            at += 1
        fields[found[1]] = body[found.end() : at]
    assert not body[at:].strip(" \n;"), body[at:]
    return fields


def _parts(annotation: Any) -> tuple[list[type[BaseModel]], set[str]]:
    """The models and the literal words an annotation can hold."""

    if get_origin(annotation) is Literal:
        return [], {word for word in get_args(annotation) if isinstance(word, str)}
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation], set()
    models: list[type[BaseModel]] = []
    words: set[str] = set()
    for argument in get_args(annotation):
        inner_models, inner_words = _parts(argument)
        models += inner_models
        words |= inner_words
    return models, words


def _compare(where: str, body: str, model: type[BaseModel]) -> None:
    fields = _fields(body)
    assert set(fields) == set(model.model_fields), where
    for name, declared in fields.items():
        models, words = _parts(model.model_fields[name].annotation)
        nested = f"{where}.{name}"
        if "{" in declared:
            [inner] = models
            _compare(nested, _block(declared, declared.index("{")), inner)
        elif named := re.search(r"\bInbox\w+", declared):
            if named[0] in _ALIASES:
                assert set(re.findall(r'"(\w+)"', _ALIASES[named[0]])) == words, nested
            else:
                assert [inner.__name__ for inner in models] == [named[0]], nested
        elif words and declared != "string":
            assert set(re.findall(r'"(\w+)"', declared)) == words, nested


_SHARED = sorted(name for name in _interfaces() if hasattr(inbox, name))


def test_the_main_inbox_types_are_compared() -> None:
    assert {"InboxItem", "InboxItemState", "InboxPage", "InboxSettleRequest"} <= set(_SHARED)


@pytest.mark.parametrize("name", _SHARED)
def test_an_inbox_type_has_the_models_fields_and_words(name: str) -> None:
    _compare(name, _interfaces()[name], getattr(inbox, name))


def test_every_refusal_of_a_settle_has_its_code() -> None:
    refused = _SOURCE[_SOURCE.index("export type InboxSettleResult") :]
    codes = refused[refused.index("code:") : refused.index("message:")]
    assert set(re.findall(r'"(\w+)"', codes)) == set(get_args(inbox.InboxConflictCode))


_REVIEW = {
    "context": {"purpose": "approvals", "recipient": "carol"},
    "policy_version": "1",
    "content_tag": "0" * 64,
}
_ADOPTION = {"idempotency_key": "adopt-1", "reason": "Upgraded."}
_EDIT = {"proposed_digest": "0" * 64, "approved_digest": "1" * 64}


@pytest.mark.parametrize(
    ("body", "refused"),
    [
        # What the comments on `InboxItem.recovery` and `InboxSettleRequest` say to send.
        ({"decision": "recover", "reason": "Look."}, None),
        ({"decision": "recover", "reason": "Found.", "structured": {"id": "m-1"}}, None),
        (
            {"decision": "recover", "reason": "Sent.", "outcome": "completed", "message": "Ok."},
            None,
        ),
        ({"decision": "recover", "reason": "Look.", "answer": "Oslo"}, None),
        ({"decision": "dismiss", "reason": "Too old."}, None),
        ({"decision": "approve"}, None),
        ({"decision": "answer", "answer": "Oslo"}, None),
        ({"decision": "approve", "review_reference": _REVIEW, "knowledge_seen": "0" * 64}, None),
        ({"decision": "approve", "approval_revision": _EDIT}, None),
        ({"decision": "deny", "profile_adoption": _ADOPTION}, None),
        # And what they say is refused.
        ({"decision": "recover"}, "reason is required"),
        ({"decision": "dismiss"}, "reason is required"),
        ({"decision": "approve", "reason": " "}, "reason"),
        ({"decision": "recover", "reason": "Sent.", "outcome": "completed"}, "go together"),
        (
            {"decision": "approve", "review_reference": _REVIEW, "arguments": {}},
            "cannot change the arguments",
        ),
        ({"decision": "answer", "answer": "Oslo", "task_handoff_id": "h-1"}, "task_worker_id"),
    ],
)
def test_the_server_takes_the_settle_bodies_that_the_comments_describe(
    body: dict[str, Any], refused: str | None
) -> None:
    if refused is None:
        inbox.InboxSettleRequest.model_validate(body)
    else:
        with pytest.raises(ValueError, match=refused):
            inbox.InboxSettleRequest.model_validate(body)
