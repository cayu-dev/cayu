"""Remember what a person denied, so an agent doesn't propose it again unchanged.

``DenialMemory`` keeps each denied tool-call proposal as one ordinary knowledge entry, so
people see and retire them with ``cayu knowledge``. The application names what a proposal
is about (its *subject*), what it rested on (a *fingerprint*), and which prefixes of a
person's reason mean something to it (``duplicate: #12``). Before proposing, ask
``standing``: it returns a denial that still holds, with the reason to report, or ``None``.

A denial holds while the fingerprint is exactly the one denied. Any other rule (a cost
that moved, evidence of a new kind, a similar title) is the application's own callable.

The entry holds who denied it, when, the reason the outcome had, the subject and the
fingerprint. It has no expiry: it holds until someone archives or deletes it, also after
the proposal's session is deleted, and across a restart when the knowledge store is
durable. So an application needs no table of rejected proposals. The proposed arguments
aren't kept in it. Where the outcome has no reason (``ToolApprovalRequest`` says in which
environments), every denial there gets the ``default_kind``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, ConfigDict, ValidationError

from cayu._validation import copy_label_map, require_clean_nonblank
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.proposals import ToolCallProposalOutcome, ToolCallProposalStatus
from cayu.knowledge._access_rules import (
    _require_knowledge_entry_access,
    _require_session_label_keys,
)
from cayu.knowledge.access import runtime_knowledge_operation
from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.publication_contracts import KnowledgePublicationConflict
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeVisibility,
)
from cayu.knowledge.scopes import KnowledgeAccessDenied, KnowledgeAccessScope
from cayu.knowledge.search import KnowledgeListQuery, encode_knowledge_list_cursor

#: The knowledge ``kind`` of a remembered denial.
DENIED_PROPOSAL_KIND = "denied_proposal"
#: The basis item that names a denial's subject, with the fingerprint it was denied at.
DENIED_SUBJECT_BASIS_KIND = "denied_subject"
_METADATA_KEY = "denied_proposal"


class ProposalDenial(BaseModel):
    """One remembered denial. ``kind`` is the reason's prefix, ``detail`` the rest of it."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    subject: str
    fingerprint: str | None = None
    kind: str
    detail: str = ""
    reason: str | None = None
    tool_name: str | None = None
    session_id: str
    denied_by: ResolutionActor | None = None
    denied_at: datetime
    #: The knowledge entry that keeps it; archive that entry to allow the subject again.
    entry_id: str

    def describe(self) -> str:
        who = "a person" if self.denied_by is None else self.denied_by.subject
        why = f": {self.reason}" if self.reason else "."
        return f"Denied by {who} on {self.denied_at.date().isoformat()}{why}"


@dataclass(frozen=True)
class StandingDenial:
    """A denial that still holds, and ``why`` in words a pass can report."""

    denial: ProposalDenial
    why: str


#: Says why a denial still holds against what would be proposed now, or ``None`` if it doesn't.
DenialRule = Callable[[ProposalDenial], "str | None | Awaitable[str | None]"]


class DenialMemory:
    """Records denied proposals in ``store`` and finds the ones that still hold.

    ``kinds`` are the reason prefixes the application acts on and ``default_kind`` is what
    a reason without one means. ``namespace``, ``labels``, ``visibility`` and
    ``access_scope`` say where the entries live and who shares them, as for any knowledge.

    Read what is kept with ``denials_for`` (every active denial of a subject) or
    ``standing``. Nothing is written here until ``record`` is called, which can happen any
    time while the proposal's session exists, since that session has the denial.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        *,
        namespace: str,
        kinds: Collection[str],
        default_kind: str,
        labels: dict[str, str] | None = None,
        visibility: KnowledgeVisibility = KnowledgeVisibility.GLOBAL,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> None:
        if not isinstance(store, KnowledgeStore):
            raise TypeError("store must be a KnowledgeStore.")
        if isinstance(kinds, str):
            raise TypeError("kinds must be a collection of strings.")
        self._store = store
        self._namespace = require_clean_nonblank(namespace, "namespace")
        self._kinds = {_folded(require_clean_nonblank(kind, "kinds")): kind for kind in kinds}
        self._default_kind = require_clean_nonblank(default_kind, "default_kind")
        self._labels = copy_label_map(labels or {}, "labels")
        self._visibility = KnowledgeVisibility(visibility)
        self._access_scope = access_scope

    def read_reason(self, reason: str | None) -> tuple[str, str]:
        """The kind and detail of a person's reason: ``"Duplicate: #12"`` is
        ``("duplicate", "#12")``. Case and the apostrophe's form don't matter."""

        text = (reason or "").strip()
        prefix, colon, rest = text.partition(":")
        kind = self._kinds.get(_folded(prefix)) if colon else None
        return (self._default_kind, text) if kind is None else (kind, rest.strip())

    async def record(
        self,
        outcome: ToolCallProposalOutcome,
        *,
        subject: str,
        fingerprint: str | None = None,
        basis: Sequence[KnowledgeBasisItem] = (),
    ) -> ProposalDenial | None:
        """Remember a person's denial of the proposal ``outcome`` describes, once.

        ``None`` when nobody denied it: it is in another status, it expired, or a
        ``SYSTEM`` actor denied it. An application that withdraws its own request should
        use ``close_session``, which reads ``closed``. Recording the same denial again
        changes nothing, also after a person edited, archived or deleted its entry (only a
        hard deletion leaves no trace of it).
        ``basis`` adds sources the proposal rested on, for the knowledge checks.
        """

        actor = outcome.decided_by
        if (
            outcome.status is not ToolCallProposalStatus.DENIED
            or outcome.decided_at is None
            or (actor is not None and actor.source is ResolutionActorSource.SYSTEM)
        ):
            return None
        kind, detail = self.read_reason(outcome.reason)
        denial = ProposalDenial(
            subject=require_clean_nonblank(subject, "subject"),
            fingerprint=fingerprint,
            kind=kind,
            detail=detail,
            reason=outcome.reason,
            tool_name=outcome.tool_name,
            session_id=outcome.session_id,
            denied_by=actor,
            denied_at=outcome.decided_at,
            entry_id=self._entry_id(outcome.session_id, outcome.decided_at),
        )
        entry = KnowledgeEntry(
            id=denial.entry_id,
            namespace=self._namespace,
            labels=self._labels,
            kind=DENIED_PROPOSAL_KIND,
            visibility=self._visibility,
            title=f"Denied ({kind}): {denial.subject}",
            text=f"Do not propose this again unchanged: {denial.subject}\n{denial.describe()}",
            created_by_type=KnowledgeActorType.APP,
            created_by=DENIED_PROPOSAL_KIND,
            basis=[
                KnowledgeBasisItem(
                    kind=DENIED_SUBJECT_BASIS_KIND,
                    reference=denial.subject,
                    fingerprint=fingerprint,
                    observed_at=denial.denied_at,
                ),
                *basis,
            ],
            metadata={_METADATA_KEY: denial.model_dump(mode="json", exclude={"entry_id"})},
        )
        try:
            await self._store.create_entry(entry, access_scope=self._access_scope)
        except KnowledgeRevisionConflict:
            pass  # Recorded before; what people did to the entry since then stands.
        except KnowledgePublicationConflict as conflict:
            if conflict.reason != "entry_retired":
                raise
            # Recorded before, and deleted since.
        except KnowledgeAccessDenied:
            # A scope that can't see archived or deleted entries is refused the one kept
            # under this id. A scope that doesn't allow the denial itself still raises.
            await _require_may_create(self._store, entry, self._access_scope)
        return denial

    async def denials_for(self, subject: str) -> tuple[ProposalDenial, ...]:
        """Every active denial of ``subject``, newest first, however many there are."""

        query = KnowledgeListQuery(
            namespace=self._namespace,
            labels=self._labels,
            kinds=[DENIED_PROPOSAL_KIND],
            visibilities=[self._visibility],
            basis_kind=DENIED_SUBJECT_BASIS_KIND,
            basis_reference=require_clean_nonblank(subject, "subject"),
            count_total=False,
        )
        found: dict[str, ProposalDenial] = {}
        while True:
            page = await self._store.list_entries(query, access_scope=self._access_scope)
            for item in page.entries:
                found.setdefault(item.entry.id, _denial(item.entry))
            if not page.truncated:
                break
            if not page.entries:
                raise RuntimeError("The knowledge store truncated a page it listed nothing on.")
            query = query.model_copy(
                update={"cursor": encode_knowledge_list_cursor(page.entries[-1].entry)}
            )
        return tuple(sorted(found.values(), key=lambda denial: denial.denied_at, reverse=True))

    async def standing(
        self,
        subject: str,
        *,
        fingerprint: str | None = None,
        still_holds: DenialRule | None = None,
    ) -> StandingDenial | None:
        """The newest denial of ``subject`` that still holds, or ``None`` to propose it.

        By default one holds when its fingerprint equals ``fingerprint``, so a subject
        denied without one is denied until its entry is archived, as long as none is
        passed. ``still_holds`` replaces that rule.
        """

        for denial in await self.denials_for(subject):
            why: str | None
            if still_holds is None:
                why = denial.describe() if denial.fingerprint == fingerprint else None
            else:
                answer = still_holds(denial)
                why = answer if answer is None or isinstance(answer, str) else await answer
            if why is not None:
                return StandingDenial(denial=denial, why=why)
        return None

    def _entry_id(self, session_id: str, denied_at: datetime) -> str:
        # A session id is unique within one session store only, and stores can share one
        # knowledge store, so the place it is kept and the time of the denial count too.
        identity = [self._namespace, self._labels, session_id, denied_at.isoformat()]
        encoded = json.dumps(identity, sort_keys=True).encode("utf-8")
        return f"denied-proposal-{hashlib.sha256(encoded).hexdigest()}"


@runtime_knowledge_operation("create")
async def _require_may_create(
    store: KnowledgeStore, entry: KnowledgeEntry, access_scope: KnowledgeAccessScope | None
) -> None:
    """Refuse what ``create_entry`` refuses about ``entry`` itself, whatever its id holds.

    It runs as a create, so an agent's scope that can only read the namespace, and a
    member's access policy, narrow it as they narrow the write.
    """

    scope = store._operation_access_scope(access_scope)
    _require_knowledge_entry_access(scope, entry, operation="create_entry")
    _require_session_label_keys(scope, entry, operation="create_entry")


def _folded(prefix: str) -> str:
    return " ".join(prefix.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'").casefold().split())


def _denial(entry: KnowledgeEntry) -> ProposalDenial:
    try:
        return ProposalDenial.model_validate(
            {**entry.metadata[_METADATA_KEY], "entry_id": entry.id}
        )
    except (KeyError, TypeError, ValidationError) as error:
        # Skipping it would quietly allow what a person refused.
        raise ValueError(f"Remembered denial {entry.id} can't be read; archive it.") from error


__all__ = [
    "DENIED_PROPOSAL_KIND",
    "DENIED_SUBJECT_BASIS_KIND",
    "DenialMemory",
    "DenialRule",
    "ProposalDenial",
    "StandingDenial",
]
