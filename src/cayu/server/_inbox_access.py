"""One decision point for who may see and settle an inbox item.

The deployment's ``InboxAccess`` rule is applied wherever an approval, question,
recovery item or knowledge proposal can be listed or settled: the inbox routes,
pending actions, the resolve and recover routes, human review and human
attention reads, supervision events, knowledge review and tool authorization
grants. Every route describes its item through this gate, which builds each
session item's ``InboxItemScope`` in one place from the item's exact
human-attention identity, the same identity the inbox lists it under. Without a
rule, or for an unauthenticated trusted-local caller, the gate does no work and
every route behaves as it did.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from cayu.events import EventType
from cayu.knowledge._revision_rules import merges_entries
from cayu.knowledge.records import KnowledgeStatus
from cayu.server.inbox import InboxItemKind, InboxItemScope, InboxKnowledgeEntry, InboxNotice
from cayu.sessions._inbox_item_ids import PENDING_INBOX_KINDS
from cayu.sessions.checkpoints import CheckpointCompatibilityError
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.pending_action_contracts import (
    PendingActionQuery,
    PendingActionResultTooLarge,
    human_attention_id,
)
from cayu.sessions.pending_actions import manual_recovery_action_id, manual_recovery_identity
from cayu.sessions.queries import SessionOrder, encode_session_cursor
from cayu.sessions.records import PendingActionKind, PendingActionSession, Session

if TYPE_CHECKING:
    from cayu.knowledge._flag_views import EntryLoader
    from cayu.knowledge.records import KnowledgeEntry
    from cayu.notices import Notice
    from cayu.server.auth import AuthContext
    from cayu.server.inbox import InboxAccess
    from cayu.server.proxy_identity import ControlPlaneRoles
    from cayu.sessions.pending_action_contracts import PendingActionRecord
    from cayu.sessions.store import SessionStore
    from cayu.storage._knowledge_merge import KnowledgeMergeNote
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

PENDING_KINDS: dict[PendingActionKind, InboxItemKind] = dict(PENDING_INBOX_KINDS)
_ATTENTION_KINDS: dict[InboxItemKind, PendingActionKind] = {
    kind: pending for pending, kind in PENDING_KINDS.items()
}
_IDENTITY_FIELDS = ("approval_id", "input_id", "round_id", "tool_call_id")
_NOT_FOUND = "Pending action not found."
# Store pages one request scans for the items a limited caller may see.
_SCAN_PAGES = 10
_SESSION_PENDING_LIMIT = 200
# A manual-recovery handoff is a rare event; a bounded newest-first scan finds it.
_HANDOFF_SCAN_PAGE = 50
_HANDOFF_SCAN_PAGES = 20
#: The statuses a caller without full access may read, once the access rule allows the entry.
#: Every other one takes full access.
_READ_WITHOUT_FULL_ACCESS = frozenset({KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING})


@dataclass(frozen=True, slots=True)
class PermittedPendingPage:
    """The pending actions a limited caller may see, paged from its own actions.

    ``next_cursor`` continues right after the last permitted action's session, so it
    never names a hidden session. ``hidden_after`` is set instead when the scan budget
    ran out among hidden actions before finding one the caller may see: the store
    position the scan reached, which names a hidden session, so a route seals it
    before handing it to the caller. Both are ``None`` once the store is exhausted.
    """

    actions: list[PendingActionRecord]
    next_cursor: str | None
    hidden_after: str | None = None


def has_full_access(person: AuthContext | None, roles: ControlPlaneRoles | None) -> bool:
    """Whether the caller has full access: no role policy limits it."""

    if person is None or roles is None:
        return True
    role = person.claims.get(roles.role_claim)
    return type(role) is str and role in roles.full_access


class InboxAccessGate:
    """Applies one deployment rule to every route that lists or settles items."""

    def __init__(self, cayu_app: Any, session_store: SessionStore, rule: InboxAccess | None):
        self._cayu_app = cayu_app
        self._session_store = session_store
        self._rule = rule

    def applies(self, person: AuthContext | None) -> bool:
        """Whether this caller's view is limited by the rule."""

        return self._rule is not None and person is not None

    async def permits(self, person: AuthContext | None, scope: InboxItemScope) -> bool:
        if self._rule is None or person is None:
            return True
        return await self._rule(person, scope) is True

    # ── Building scopes ──────────────────────────────────────────────────────

    def item_scope(
        self, session: Session, kind: InboxItemKind, attention_id: str
    ) -> InboxItemScope:
        """The one constructor of a session item's scope, from its exact attention identity."""

        return InboxItemScope(
            kind=kind,
            agent_name=session.agent_name,
            session_id=self._cayu_app.project_session_id_for_exposure(session.id),
            attention_id=attention_id,
            origin_tenant=session.invocation.origin.tenant,
        )

    @staticmethod
    def knowledge_scope(entry: KnowledgeEntry) -> InboxItemScope:
        return InboxItemScope(
            kind="knowledge",
            knowledge=InboxKnowledgeEntry(
                entry_id=entry.id, revision=entry.revision, kind=entry.kind
            ),
        )

    # Whoever is shown or decides a proposal is asked about here: the pending and archived
    # lists, the details, the decisions and their repeats. A merge shows what its notes say,
    # so the rule has to allow each of them too, whether it waits or was settled. Once kept,
    # the replacement is listed and read as the ordinary entry it is.

    async def _permits_notes(
        self,
        person: AuthContext | None,
        entry: KnowledgeEntry,
        notes: Sequence[KnowledgeMergeNote],
    ) -> bool:
        for note in notes if self.applies(person) else ():
            asked = self.knowledge_scope(
                note.entry
                if note.entry is not None
                # Gone, or moved out of this review: the rule is asked about what it was.
                else entry.model_copy(
                    update={"id": note.ref.entry_id, "revision": note.ref.revision}
                )
            )
            if not await self.permits(person, asked):
                return False
        return True

    async def permits_merged(
        self, person: AuthContext | None, workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
    ) -> bool:
        """Whether this caller may see every note ``entry`` was merged from. True for an
        entry that no maintenance proposal made."""

        return (await self._merged(person, workflow, entry))[0]

    async def permits_merge_of(
        self,
        person: AuthContext | None,
        entry: KnowledgeEntry,
        notes: Sequence[KnowledgeMergeNote] | None,
    ) -> bool:
        """``permits_proposal`` for whoever has read the ``notes`` already, to show them."""

        return await self.permits(person, self.knowledge_scope(entry)) and (
            notes is None or await self._permits_notes(person, entry, notes)
        )

    async def shown_notes(
        self,
        person: AuthContext | None,
        workflow: KnowledgeReviewWorkflow,
        notes: Sequence[KnowledgeMergeNote],
        roles: ControlPlaneRoles | None,
    ) -> tuple[KnowledgeMergeNote, ...]:
        """``notes`` that the rule allows, without the text of those this caller may not read
        for another reason, as ``entry_loader`` decides. Reading them again to show them
        would show what nobody checked, so these are the ones to serialize."""

        full = has_full_access(person, roles)
        return tuple(
            [
                note
                if note.entry is None or await self._reads(person, workflow, note.entry, full)
                else note.without_text()
                for note in notes
            ]
        )

    async def _reads(
        self,
        person: AuthContext | None,
        workflow: KnowledgeReviewWorkflow,
        entry: KnowledgeEntry,
        full: bool,
    ) -> bool:
        """Whether this caller may read ``entry``, once the rule allows it itself: what
        everyone may read, or anything with full access, and then every note it merges."""

        if not full and entry.status not in _READ_WITHOUT_FULL_ACCESS:
            return False
        return entry.status is KnowledgeStatus.ACTIVE or await self.permits_merged(
            person, workflow, entry
        )

    async def _merged(
        self, person: AuthContext | None, workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
    ) -> tuple[bool, tuple[KnowledgeMergeNote, ...] | None]:
        """``permits_merged`` with the notes it asked about."""

        if not merges_entries(entry):
            return True, None
        merges = await workflow.review_merges([entry])
        merge = merges.get(entry.id)
        if merge is None:
            return entry.id not in merges, None
        return await self._permits_notes(person, entry, merge.notes), merge.notes

    async def permits_proposal(
        self, person: AuthContext | None, workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
    ) -> bool:
        """Whether this caller may see ``entry`` as the proposal it is or was."""

        return await self.permits(person, self.knowledge_scope(entry)) and (
            await self.permits_merged(person, workflow, entry)
        )

    async def reviewable(
        self,
        person: AuthContext | None,
        workflow: KnowledgeReviewWorkflow,
        entries: Sequence[KnowledgeEntry],
    ) -> dict[str, tuple[KnowledgeMergeNote, ...] | None]:
        """Those of a page's pending or archived ``entries`` that a list shows this caller,
        by ID, with the notes of each merge. A pending merge also has to wait for a decision."""

        shown = [
            entry for entry in entries if await self.permits(person, self.knowledge_scope(entry))
        ]
        merges = await workflow.review_merges(shown)
        found: dict[str, tuple[KnowledgeMergeNote, ...] | None] = {}
        for entry in shown:
            if entry.id not in merges:
                found[entry.id] = None
                continue
            merge = merges[entry.id]
            if merge is None or (entry.status is KnowledgeStatus.PENDING and not merge.waits):
                continue
            if await self._permits_notes(person, entry, merge.notes):
                found[entry.id] = merge.notes
        return found

    @staticmethod
    def notice_scope(notice: Notice) -> InboxItemScope:
        return InboxItemScope(
            kind="notice",
            notice=InboxNotice(
                key=notice.key,
                occurrence=notice.occurrence,
                severity=notice.severity,
                role=notice.role,
                agent=notice.agent,
                link=notice.link,
                fields=list(notice.fields),
            ),
        )

    def entry_loader(
        self,
        person: AuthContext | None,
        workflow: KnowledgeReviewWorkflow,
        roles: ControlPlaneRoles | None,
    ) -> EntryLoader:
        """Reads entries as a reviewer would, and hides what the caller may not read
        (``PermissionError``).

        An entry the store doesn't return is hidden too: a scoped store returns nothing
        for an entry outside its scope, so the server can't tell it from one that is gone,
        and a flag on it is neither listed nor counted. Archived entries are read with
        full access only, as the archived-knowledge routes are, so for anyone else the
        flags on them are hidden as well. So are deleted ones, where the scope has them.
        """

        archived_visible = has_full_access(person, roles)

        async def load(entry_id: str, revision: int | None) -> KnowledgeEntry | None:
            entry = await workflow.get_review_entry(entry_id, revision=revision)
            if entry is None:
                raise PermissionError("Knowledge entry not visible.")
            if not (
                await self.permits(person, self.knowledge_scope(entry))
                and await self._reads(person, workflow, entry, archived_visible)
            ):
                raise PermissionError("Knowledge entry not visible.")
            return entry

        return load

    async def _session(
        self, session_id: str, sessions: dict[str, Session | None]
    ) -> Session | None:
        if session_id not in sessions:
            sessions[session_id] = await self._session_store.load(session_id)
        return sessions[session_id]

    async def _load_sessions(
        self, session_ids: list[str], sessions: dict[str, Session | None]
    ) -> None:
        """Read every session of one page not read yet in one store read, gone ones as None."""

        missing = list(dict.fromkeys(sid for sid in session_ids if sid not in sessions))
        if missing:
            loaded = await self._session_store.load_sessions(missing)
            sessions.update({sid: loaded.get(sid) for sid in missing})

    async def pending_scope(
        self, action: PendingActionRecord, sessions: dict[str, Session | None]
    ) -> InboxItemScope | None:
        """Describe a pending action as the inbox lists it.

        ``None`` for a delegated parent (navigation to its child, which has its own
        row), an action without an exact identity, or a session that is gone.
        """

        kind = PENDING_KINDS.get(action.kind)
        if kind is None or action.attention_id is None:
            return None
        session = await self._session(action.session.id, sessions)
        return None if session is None else self.item_scope(session, kind, action.attention_id)

    async def locate_scope(
        self,
        session_id: str,
        kinds: tuple[InboxItemKind, ...],
        *,
        approval_id: str | None = None,
        input_id: str | None = None,
        round_id: str | None = None,
        tool_call_id: str | None = None,
    ) -> InboxItemScope | None:
        """Describe the item a resolve or recover request names, from durable state.

        ``session_id`` and the identities are private values. While the item is
        pending, it is the matching pending action, described exactly as the inbox
        lists it. Afterwards, for a retry, it is the item those identities opened:
        a manual-recovery handoff of that call, else the approval or question. An
        item that can't be identified is ``None``, never a partial scope.
        """

        session = await self._session_store.load(session_id)
        if session is None or session.instance_id is None:
            return None
        identity = {
            field: value
            for field, value in zip(
                _IDENTITY_FIELDS, (approval_id, input_id, round_id, tool_call_id), strict=True
            )
            if value is not None
        }
        if not identity:
            return None
        try:
            page = await self._session_store.query_pending_actions(
                PendingActionQuery(session_id=session.id, limit=_SESSION_PENDING_LIMIT)
            )
        except (CheckpointCompatibilityError, PendingActionResultTooLarge):
            page = None
        for action in () if page is None else page.actions:
            kind = PENDING_KINDS.get(action.kind)
            if (
                kind in kinds
                and action.attention_id is not None
                and all(getattr(action, field) == value for field, value in identity.items())
            ):
                return self.item_scope(session, kind, action.attention_id)
        if "recovery" in kinds and tool_call_id is not None:
            handoff = await self._recovery_handoff_attention(session, identity)
            if handoff is not None:
                return self.item_scope(session, "recovery", handoff)
        for kind, field in (("approval", "approval_id"), ("question", "input_id")):
            if kind in kinds and field in identity:
                return self.item_scope(
                    session,
                    kind,
                    human_attention_id(
                        session_id=session.id,
                        session_instance_id=session.instance_id,
                        kind=_ATTENTION_KINDS[kind],
                        discriminator=identity[field],
                        tool_call_id=None,
                    ),
                )
        return None

    async def _recovery_handoff_attention(
        self, session: Session, identity: dict[str, str]
    ) -> str | None:
        """The attention identity of the manual-recovery handoff of the named call."""

        assert session.instance_id is not None
        before: int | None = None
        for _page in range(_HANDOFF_SCAN_PAGES):
            records = await self._session_store.query_events(
                EventQuery(
                    session_id=session.id,
                    event_types=(EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED),
                    before_sequence=before,
                    limit=_HANDOFF_SCAN_PAGE,
                    order_by=EventOrder.SEQUENCE_DESC,
                )
            )
            for record in records:
                if record.event.payload.get("manual_recovery_required") is not True:
                    continue
                handoff = manual_recovery_identity(record.event.payload)
                if handoff is not None and all(
                    getattr(handoff, field) == value for field, value in identity.items()
                ):
                    return human_attention_id(
                        session_id=session.id,
                        session_instance_id=session.instance_id,
                        kind=PendingActionKind.MANUAL_RECOVERY,
                        discriminator=manual_recovery_action_id(session.id, record, handoff),
                        tool_call_id=handoff.tool_call_id,
                    )
            if len(records) < _HANDOFF_SCAN_PAGE:
                return None
            before = records[-1].sequence
        return None

    # ── Decisions ────────────────────────────────────────────────────────────

    async def permits_pending(
        self,
        person: AuthContext | None,
        action: PendingActionRecord,
        sessions: dict[str, Session | None],
    ) -> bool:
        if not self.applies(person):
            return True
        scope = await self.pending_scope(action, sessions)
        return scope is not None and await self.permits(person, scope)

    async def permits_attention(
        self,
        person: AuthContext | None,
        session_id: str,
        kind: InboxItemKind,
        attention_id: str | None,
        sessions: dict[str, Session | None],
    ) -> bool:
        """Whether the rule lets this caller see the item with this attention identity."""

        if not self.applies(person):
            return True
        if attention_id is None:
            return False
        session = await self._session(session_id, sessions)
        return session is not None and await self.permits(
            person, self.item_scope(session, kind, attention_id)
        )

    async def permits_item(
        self,
        person: AuthContext | None,
        session_id: str,
        kinds: tuple[InboxItemKind, ...],
        **identity: str | None,
    ) -> bool:
        """Whether the rule lets this caller see and settle the item a request names."""

        if not self.applies(person):
            return True
        scope = await self.locate_scope(session_id, kinds, **identity)
        return scope is not None and await self.permits(person, scope)

    async def require_item(
        self,
        person: AuthContext | None,
        session_id: str,
        kinds: tuple[InboxItemKind, ...],
        **identity: str | None,
    ) -> None:
        """Refuse a route acting on an item the rule hides, as if it were absent."""

        if not await self.permits_item(person, session_id, kinds, **identity):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)

    async def require_knowledge(self, person: AuthContext | None, entry: KnowledgeEntry) -> None:
        if self.applies(person) and not await self.permits(person, self.knowledge_scope(entry)):
            raise HTTPException(status_code=404, detail="Knowledge entry not found.")

    async def require_proposal(
        self,
        person: AuthContext | None,
        workflow: KnowledgeReviewWorkflow,
        entry: KnowledgeEntry,
        absent: str | None = None,
    ) -> tuple[KnowledgeMergeNote, ...] | None:
        """Refuse showing or deciding ``entry`` as the proposal it is or was, when it or a
        note it merges is hidden. ``absent`` is what the route says of a missing entry: that
        a note exists which this caller may not see isn't theirs to learn. Returns the notes
        of a merge that it asked about, for ``shown_notes``."""

        await self.require_knowledge(person, entry)
        permitted, notes = await self._merged(person, workflow, entry)
        if not permitted:
            raise HTTPException(
                status_code=404,
                detail=absent or str(KeyError(f"Knowledge entry {entry.id!r} does not exist.")),
            )
        return notes

    async def require_review(
        self,
        person: AuthContext | None,
        workflow: KnowledgeReviewWorkflow,
        entry_id: str,
        *,
        keeping: bool = False,
    ) -> None:
        """Refuse reviewing a proposal the rule hides, as if it were absent. Keeping a
        correction a knowledge check proposed edits the entry it corrects, so ``keeping``
        also requires that entry, as editing it would; a replayed keep is checked alike."""

        if not self.applies(person):
            return
        try:
            # As the decision reads it, which finds what an earlier one archived.
            entry = await workflow.get_review_entry(entry_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if entry is not None:
            await self.require_proposal(person, workflow, entry)
        if keeping:
            await self.require_corrected(person, workflow, entry_id)

    async def require_corrected(
        self, person: AuthContext | None, workflow: KnowledgeReviewWorkflow, entry_id: str
    ) -> None:
        """Refuse keeping a proposed correction of an entry the rule hides from ``person``,
        as it is now or in the revision the keep became, which a repeated keep answers with."""

        from cayu.knowledge.corrections import knowledge_correction_target

        if not self.applies(person):
            return
        try:
            proposal = await workflow.get_review_entry(entry_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        target = None if proposal is None else knowledge_correction_target(proposal)
        if target is None:
            return
        ref, asked = target[0], None
        for revision in (None, ref.revision + 1):
            try:
                corrected = await workflow.get_review_entry(ref.entry_id, revision=revision)
            except PermissionError:
                # The review can't read it either: it changes nothing there, and says so.
                continue
            if corrected is not None and corrected.revision != asked:
                await self.require_knowledge(person, corrected)
                asked = corrected.revision

    # ── Listing ──────────────────────────────────────────────────────────────

    async def scan_pending(
        self, person: AuthContext | None, query: PendingActionQuery
    ) -> PermittedPendingPage:
        """Page the pending actions this caller may see, up to ``query.limit`` of them.

        The store pages across every session, so its cursor and issues name sessions
        a limited caller can't see; this page carries neither, and a position among
        hidden actions comes back only as ``hidden_after`` for the route to seal. A
        session's actions are kept together, so a page can end slightly past
        ``query.limit``. Each call reads at most ten store pages.
        """

        permitted: list[PendingActionRecord] = []
        last: PendingActionSession | None = None
        sessions: dict[str, Session | None] = {}
        cursor = query.cursor
        for _page in range(_SCAN_PAGES):
            page = await self._session_store.query_pending_actions(
                query.model_copy(update={"cursor": cursor})
            )
            # One read for the page's sessions, not one per action.
            await self._load_sessions([action.session.id for action in page.actions], sessions)
            for action in page.actions:
                if (
                    len(permitted) >= query.limit
                    and last is not None
                    and (action.session.id != last.id)
                ):
                    return PermittedPendingPage(permitted, _cursor_after(last))
                if await self.permits_pending(person, action, sessions):
                    permitted.append(action)
                    last = action.session
            if not page.has_more:
                return PermittedPendingPage(permitted, None)
            cursor = page.next_cursor
        if last is not None:
            return PermittedPendingPage(permitted, _cursor_after(last))
        # Only hidden actions so far: continue from where the scan stopped, so a
        # caller whose items sit behind many of other people's still reaches them.
        return PermittedPendingPage(permitted, None, cursor)


def _cursor_after(session: PendingActionSession) -> str:
    """The store position right after one session, in pending-action order."""

    return encode_session_cursor(session, SessionOrder.UPDATED_AT_DESC)
