"""What a waiting approval rests on, as one caller may see it.

``cayu.knowledge.reliance.knowledge_relied_on`` reads with the application's own access,
in every store it knows. Being allowed to see an approval doesn't allow seeing that
knowledge, so everything that leaves the server goes through ``inbox_knowledge_reliance``,
which takes the caller and holds back what the knowledge and notice routes would hide.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from contextvars import copy_context
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu.knowledge._approved_call_check import KnowledgeChangedSinceSeen
from cayu.knowledge.reliance import (
    KnowledgeRelianceNow,
    KnowledgeReliedOnNow,
    knowledge_relied_on,
)
from cayu.knowledge.usage import knowledge_reader_store_id
from cayu.server._inbox_access import InboxAccessGate, has_full_access
from cayu.server.inbox import InboxKnowledgeReliance, InboxKnowledgeRevision

if TYPE_CHECKING:
    from cayu.approvals.tools import ToolApprovalRequest
    from cayu.server.auth import AuthContext
    from cayu.server.proxy_identity import ControlPlaneRoles
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

_LOG = logging.getLogger(__name__)


async def inbox_knowledge_reliance(
    cayu_app: Any,
    session_id: str,
    approval_id: str,
    *,
    person: AuthContext | None,
    gate: InboxAccessGate,
    workflow: KnowledgeReviewWorkflow | None,
    roles: ControlPlaneRoles | None,
) -> InboxKnowledgeReliance | None:
    """``knowledge_relied_on`` for one waiting approval, as ``person`` may see it.

    A caller with full access whom no inbox access rule limits sees all of it. Anyone else
    sees a revision only when the knowledge routes would show them its entry (the same
    store, read through ``workflow`` by ``InboxAccessGate.entry_loader``), and a flag only
    when the rule also lets them see its notice. A revision those routes can't read (gone,
    or in another store) is held back too: nothing can say the caller may see it. What is
    held back shows only as ``withheld``: neither ``in_doubt`` nor ``incomplete_because``
    says anything about it.
    """

    now = await knowledge_relied_on(cayu_app, session_id, approval_id)
    if now is None:
        return None
    return await _view(now, person, gate, workflow, roles)


def with_approver_access(
    request: ToolApprovalRequest,
    *,
    app: Any,
    person: AuthContext | None,
    gate: InboxAccessGate,
    workflow: KnowledgeReviewWorkflow | None,
    roles: ControlPlaneRoles | None,
    seen: str | None = None,
) -> ToolApprovalRequest:
    """``request``, saying what ``person`` can't see of what the call rests on, and, with
    the ``digest`` of what their card showed as ``seen``, that they approve only that.

    The approval keeps that with the doubts it covers. It is judged on the very read
    those doubts come from, by the rule ``inbox_knowledge_reliance`` shows a card with.
    """

    if _limited(person, gate, roles):

        async def withheld(now: KnowledgeRelianceNow) -> bool:
            return (await _limited_view(now, person, gate, workflow, roles)).withheld

        request._knowledge_withheld = withheld
    if seen is not None:
        named = request.session_id, request.approval_id
        # The approval runs with the session's own access to resources, which can be
        # narrower than what the card was read with. The card is read again as it was.
        here = copy_context()

        async def card() -> bool:
            # A caller may name both by their public aliases.
            session_id = await app._resolve_public_session_id(named[0])
            approval_id = await app._resolve_public_action_linkage(
                session_id=session_id, value=named[1], field_name="approval_id"
            )
            shown = await inbox_knowledge_reliance(
                app,
                session_id,
                approval_id,
                person=person,
                gate=gate,
                workflow=workflow,
                roles=roles,
            )
            return shown is not None and hmac.compare_digest(shown.digest, seen)

        async def as_seen() -> bool:
            return await asyncio.create_task(card(), context=here.copy())

        request._knowledge_as_seen = as_seen
    return request


def conflict_detail(error: BaseException, message: str) -> str | dict[str, str]:
    """A 409's ``detail``: ``message``, under a code when a client must tell it apart."""

    if isinstance(error, KnowledgeChangedSinceSeen):
        return {"code": "knowledge_changed", "message": message}
    return message


async def _view(
    now: KnowledgeRelianceNow,
    person: AuthContext | None,
    gate: InboxAccessGate,
    workflow: KnowledgeReviewWorkflow | None,
    roles: ControlPlaneRoles | None,
) -> InboxKnowledgeReliance:
    """``now`` as ``person`` may see it."""

    if _limited(person, gate, roles):
        return await _limited_view(now, person, gate, workflow, roles)
    return _shown(
        revisions=[_revision(revision) for revision in now.revisions],
        in_doubt=now.in_doubt,
        complete=now.complete,
        incomplete_because=list(now.incomplete_because),
    )


def _shown(**fields: Any) -> InboxKnowledgeReliance:
    """The answer with the digest of everything in it, which an approval can send back."""

    shown = InboxKnowledgeReliance(digest="", **fields)
    said = shown.model_dump(mode="json", exclude={"digest"})
    # Stores are read side by side, so what was found can come in any order.
    said["incomplete_because"].sort()
    for revision in said["revisions"]:
        revision["shown_as"].sort()
        revision["flags"].sort()
    said["revisions"].sort(key=lambda revision: json.dumps(revision, sort_keys=True))
    digest = sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()
    return shown.model_copy(update={"digest": digest})


def _limited(
    person: AuthContext | None, gate: InboxAccessGate, roles: ControlPlaneRoles | None
) -> bool:
    return gate.applies(person) or not has_full_access(person, roles)


async def _limited_view(
    now: KnowledgeRelianceNow,
    person: AuthContext | None,
    gate: InboxAccessGate,
    workflow: KnowledgeReviewWorkflow | None,
    roles: ControlPlaneRoles | None,
) -> InboxKnowledgeReliance:
    """What a caller of limited access sees of ``now``."""

    readable = await _readable_entries(now.revisions, person, gate, workflow, roles)
    shown: list[KnowledgeReliedOnNow] = []
    withheld = False
    for revision in now.revisions:
        if (revision.store_id, revision.entry_id) not in readable:
            withheld = True
            continue
        flags = tuple(
            [
                flag
                for flag in revision.open_flags
                if await gate.permits(person, gate.notice_scope(flag.notice))
            ]
        )
        withheld = withheld or len(flags) != len(revision.open_flags)
        shown.append(
            revision.model_copy(
                update={
                    "open_flags": flags,
                    "flags": tuple(dict.fromkeys(flag.reason for flag in flags)),
                }
            )
        )
    reasons = list(now.incomplete_because)
    if withheld:
        # The record's reasons can be about what is held back; keep those the revisions
        # shown bear out.
        reasons = ["withheld"]
        if shown and "flags_unavailable" in now.incomplete_because:
            reasons.append("flags_unavailable")
        if any(flag.store_id is None for revision in shown for flag in revision.open_flags):
            reasons.append("flag_store_unnamed")
    return _shown(
        revisions=[_revision(revision) for revision in shown],
        in_doubt=any(revision.in_doubt for revision in shown),
        complete=not reasons,
        incomplete_because=reasons,
        withheld=withheld,
    )


async def _readable_entries(
    revisions: tuple[KnowledgeReliedOnNow, ...],
    person: AuthContext | None,
    gate: InboxAccessGate,
    workflow: KnowledgeReviewWorkflow | None,
    roles: ControlPlaneRoles | None,
) -> set[tuple[str | None, str]]:
    """The entries, each by its store and id, the knowledge routes would show ``person``."""

    if workflow is None or not revisions:
        return set()
    readable: set[tuple[str | None, str]] = set()
    load = gate.entry_loader(person, workflow, roles)
    try:
        store_id = await knowledge_reader_store_id(workflow.store)
        if store_id is None:
            return set()
        for entry_id in dict.fromkeys(r.entry_id for r in revisions if r.store_id == store_id):
            try:
                await load(entry_id, None)
            except PermissionError:
                continue
            readable.add((store_id, entry_id))
    except Exception as error:
        # A store that can't say what the caller may see: the rest stays held back.
        _LOG.warning("Access to a waiting call's knowledge unread: %s", type(error).__name__)
    return readable


def _revision(revision: KnowledgeReliedOnNow) -> InboxKnowledgeRevision:
    return InboxKnowledgeRevision(
        entry_id=revision.entry_id,
        revision=revision.revision,
        store_id=revision.store_id,
        shown_as=list(revision.shown_as),
        state=revision.state,
        current_revision=revision.current_revision,
        flags=list(revision.flags),
        in_doubt=revision.in_doubt,
    )
