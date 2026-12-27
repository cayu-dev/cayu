"""What the tools that change kept knowledge check first, and how they read their arguments."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import require_clean_nonblank, require_unicode_scalar_text
from cayu.knowledge.access import knowledge_not_admitted
from cayu.knowledge.flags import StoreFlags
from cayu.knowledge.maintenance import MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES
from cayu.knowledge.outcomes import KNOWLEDGE_RELIED_ON
from cayu.knowledge.records import (
    MAX_KNOWLEDGE_REVISION,
    KnowledgeActorType,
    KnowledgeEntry,
    KnowledgeRevisionRef,
)
from cayu.knowledge.usage import KnowledgeShownAs
from cayu.tools.base import ToolResult
from cayu.tools.knowledge import _knowledge_not_admitted_result, _require_arg_string

#: Longest reason the model may give, in characters; it is also held to the evidence bound.
MAX_CHANGE_REASON_CHARS = 500
#: What the session must have been shown a revision as: its text or a preview of it.
CHANGE_SHOWN: frozenset[KnowledgeShownAs] = KNOWLEDGE_RELIED_ON


async def writes_refused(
    ref: KnowledgeRevisionRef, action: str, labels: Mapping[str, str], *, nothing: str
) -> ToolResult | None:
    """Why the running work may not ``create`` (flag and propose) or ``modify`` (correct or
    archive) the entry with ``labels``, or ``None`` when nothing here refuses it: work
    admitted before its policy granted knowledge, or, under a resource binding, a grant
    whose rules for reading and for ``action`` don't both match the entry's labels, in what
    the work was admitted with and in what its policy grants now, as the store checks a
    write. Outside a binding nothing is refused here; the store still checks each write."""

    if await knowledge_not_admitted(action):
        return _knowledge_not_admitted_result()
    from cayu.resource_access import _active, effective_bounds

    execution = _active.get()
    if execution is None:
        return None
    try:
        bounds = await effective_bounds(execution.binding, execution.policy, "knowledge")
    except ResourceAccessDenied:
        return refusal(
            "access_denied",
            ref,
            f"{nothing}: this work's access to knowledge couldn't be confirmed.",
        )
    if all(
        scope.matches(needed, labels)
        for scope in (bounds.admitted, bounds.current)
        for needed in ("read", action)
    ):
        return None
    return refusal(
        "not_allowed",
        ref,
        f"{nothing}: this work isn't allowed to change knowledge."
        if action == "create"
        else "This work isn't allowed to change the entry itself.",
    )


async def confirmed_by_person(
    notices: list[StoreFlags], store: Any, ref: KnowledgeRevisionRef
) -> bool:
    """Whether a person confirmed the revision: any of its flags acknowledged in any of
    ``notices`` (the mark ``cayu knowledge confirm`` leaves among them), or its latest
    confirmation a person's."""

    for listed in notices:
        flags = await listed.current([ref], statuses=("acknowledged",))
        if flags.get(ref):
            return True
    try:
        confirmation = await store.read_confirmation(ref.entry_id, revision=ref.revision)
    except (KeyError, PermissionError, NotImplementedError):
        return False
    confirmer = getattr(confirmation, "confirmed_by", None)
    return confirmer is not None and confirmer.type is KnowledgeActorType.USER


def revision_arg(args: dict) -> KnowledgeRevisionRef:
    entry_id = require_unicode_scalar_text(
        require_clean_nonblank(_require_arg_string(args, "entry_id"), "entry_id"), "entry_id"
    )
    revision = args.get("revision")
    if type(revision) is not int or not 1 <= revision <= MAX_KNOWLEDGE_REVISION:
        raise ValueError("Tool argument `revision` must be the revision you were shown.")
    return KnowledgeRevisionRef(entry_id=entry_id, revision=revision)


def reason_arg(args: dict) -> str:
    # One line, so it reads as one in the inbox and on the records.
    reason = " ".join(_require_arg_string(args, "reason").split())
    if len(reason) > MAX_CHANGE_REASON_CHARS:
        raise ValueError(
            f"Tool argument `reason` must be at most {MAX_CHANGE_REASON_CHARS} characters."
        )
    if len(reason.encode("utf-8")) > MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES:
        raise ValueError(
            "Tool argument `reason` must be at most "
            f"{MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES} UTF-8 bytes."
        )
    return reason


def optional_text(args: dict, key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if type(value) is not str or not value.strip():
        raise ValueError(f"Tool argument `{key}` must be a nonblank string.")
    return value


def bounded(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[: max_bytes - 3].decode("utf-8", errors="ignore").rstrip() + "..."


async def current_entry(store: Any, entry_id: str) -> KnowledgeEntry | None:
    """The entry's current revision in the session's scope, or ``None`` when it can't
    read one."""

    try:
        found = await store.get_entry(entry_id)
    except (KeyError, PermissionError):
        return None
    return found if isinstance(found, KnowledgeEntry) else None


def refusal(code: str, ref: KnowledgeRevisionRef, message: str) -> ToolResult:
    return ToolResult(
        content=message,
        structured={"error": code, "entry_id": ref.entry_id, "revision": ref.revision},
        is_error=True,
    )
