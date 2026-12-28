"""A ready-made start for keeping kept knowledge true.

Two lines turn it on in an app: the call, and the text in the agent's prompt::

    from cayu.knowledge.upkeep import KNOWLEDGE_UPKEEP_PROMPT, knowledge_upkeep

    knowledge_upkeep(app)
    AgentSpec(..., system_prompt=f"{MY_PROMPT}\\n{KNOWLEDGE_UPKEEP_PROMPT}")

That text expects the agent to have the ``current_time`` tool, which :func:`knowledge_upkeep`
doesn't register. ``KNOWLEDGE_REMEMBER_PROMPT``, put directly before it, asks the agent to save
things without being asked. An app that adds none of these works as before.
:func:`count_knowledge_upkeep` tells how many entries record what they rest on and until when
they hold.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from cayu.knowledge.checks import valid_until_check
from cayu.knowledge.records import KnowledgeStatus
from cayu.knowledge.search import KnowledgeListQuery, encode_knowledge_list_cursor

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.records import KnowledgeEntry
    from cayu.knowledge.scopes import KnowledgeAccessScope

#: The prompt part for an agent that has ``remember_knowledge``. An agent's prompt is fixed
#: when it is registered, so :func:`knowledge_upkeep` can't add it: put it in the
#: ``system_prompt`` yourself. It is a request, which a model may not follow. It tells the
#: agent to call ``current_time``, so give the agent that tool too
#: (``cayu.tools.current_time_tool``). The wording was chosen by measuring what a model
#: records with it: measure again before changing it.
KNOWLEDGE_UPKEEP_PROMPT = (
    "When you remember something, also record where it comes from and how long it holds. "
    "`basis`: the file, record or document you checked it against; leave it out if you "
    "checked none. If the user names a source you haven't read, name it in the text, not in "
    "`basis`. `valid_until`: set it whenever the fact has an end, stated or implied (such as "
    "`for the rest of the month`). Call current_time first to work out the full date, and "
    "use the end of that day if no time is given. If you can't work out an end, leave it "
    "out. Never invent a source or an end."
)

#: The prompt part that asks an agent with ``remember_knowledge`` to save, without being
#: asked, what a later session will need. Put it directly before
#: :data:`KNOWLEDGE_UPKEEP_PROMPT`. It is a request too, which a model may not follow: "never
#: save a secret" keeps nothing out of the store by itself. The wording was chosen by measuring
#: what a model saves and leaves out with it, and a shorter, more general one can save too
#: much: measure again before changing it.
KNOWLEDGE_REMEMBER_PROMPT = (
    "Remember without being asked what a later session will need, using remember_knowledge. "
    "Save: how things are done here, above all when the user corrects you; decisions the "
    "user makes; facts you looked up in a file or tool result that will be needed again; "
    "facts that hold for a while, with their end; the user's preferences. Don't save: "
    "details of the task at hand, small talk, how things are right now, your own guesses or "
    "suggestions, what the knowledge tools or recalled memory already say, or what the user "
    "wants kept private. Never save a password, key, token or other secret, even when asked "
    "to."
)

_PAGE_ENTRIES = 200
_PAGE_BYTES = 1_048_576


def knowledge_upkeep(app: CayuApp) -> None:
    """Register Cayu's ready-made upkeep on ``app``: the check that an entry's date holds.

    Call it once, where the app is built. From then on an entry whose ``valid_until`` has
    passed is shown to the model marked "May be out of date", with its text, and a person
    finds it in ``cayu knowledge flags list`` when the app has a notice store. An entry
    without a date is never flagged. Checks the app already has are kept and run as before.

    It runs no model. It does read each active entry shown again from the store, dated or
    not: three small reads, and one more past the date (one read in all for a pending or
    archived entry). The first flag on an entry also costs a read of the store's identity,
    a lookup in the notice store and the flag's write. Entries whose reads don't finish
    within the registry's deadline (two seconds unless you set another) are marked "Not
    checked", whether or not they have a date; on a slow store that can be every entry
    shown. So are the entries past the first 100 in one result.

    Only entries that record a date can be flagged, so also add
    :data:`KNOWLEDGE_UPKEEP_PROMPT` to the prompt of each agent that remembers things, and
    give that agent the ``current_time`` tool the text names. This call registers no tool.

    Raises ``ValueError``, changing nothing, when the app already has this check, from an
    earlier call, registered by hand, or through another app that was given the same
    ``KnowledgeChecks`` object.
    """

    try:
        app.knowledge_checks.register(valid_until_check())
    except ValueError as error:
        error.add_note(
            "knowledge_upkeep(app) registers valid_until_check() in app.knowledge_checks: call "
            "it once for each KnowledgeChecks object, which apps may share, and don't also "
            "register that check yourself."
        )
        raise


@dataclass(frozen=True)
class KnowledgeUpkeepCounts:
    """How many entries record what they rest on and until when they hold."""

    total: int = 0
    with_basis: int = 0
    with_valid_until: int = 0
    with_both: int = 0
    #: Neither a basis nor a date: nothing can tell when such an entry stops being true.
    with_neither: int = 0
    #: Of ``with_valid_until``, those whose date has passed.
    past_valid_until: int = 0


@dataclass(frozen=True)
class KnowledgeUpkeepReport:
    """:func:`count_knowledge_upkeep`'s counts: kept entries, and proposals waiting for
    review, which is where a model's new notes start under reviewed governance."""

    active: KnowledgeUpkeepCounts
    pending: KnowledgeUpkeepCounts


async def count_knowledge_upkeep(
    store: KnowledgeStore,
    *,
    namespace: str | None = None,
    access_scope: KnowledgeAccessScope | None = None,
    now: datetime | None = None,
) -> KnowledgeUpkeepReport:
    """Count the active and pending entries that record a basis, a ``valid_until``, both
    or neither, and those whose date is at or before ``now`` (the current time by default).

    It only reads, page by page, and runs no model. It counts the current revision of the
    entries ``access_scope`` admits (by default the scope the store is bound to), in
    ``namespace`` when given, whoever wrote them; a scope that doesn't admit pending
    entries counts none of them. An entry past its ``expires_at`` that hasn't been pruned
    is counted only when the scope admits expired entries (``include_expired``).
    Entries changed while it runs may be missed or counted as they were.
    """

    if now is not None and now.tzinfo is None:
        raise ValueError("now must have a timezone.")
    at = datetime.now(UTC) if now is None else now
    counts = {
        KnowledgeStatus.ACTIVE: KnowledgeUpkeepCounts(),
        KnowledgeStatus.PENDING: KnowledgeUpkeepCounts(),
    }
    cursor: str | None = None
    while True:
        page = await store.list_entries(
            KnowledgeListQuery(
                namespace=namespace,
                statuses=list(counts),
                include_expired=True,  # The scope still decides whether it admits them.
                cursor=cursor,
                limit=_PAGE_ENTRIES,
                max_bytes=_PAGE_BYTES,
                count_total=False,
            ),
            access_scope=access_scope,
        )
        for item in page.entries:
            counts[item.entry.status] = _counted(counts[item.entry.status], item.entry, at)
        if not page.truncated:
            break
        if not page.entries:
            raise RuntimeError("The knowledge store returned an empty page before the last one.")
        cursor = encode_knowledge_list_cursor(page.entries[-1].entry)
    return KnowledgeUpkeepReport(
        active=counts[KnowledgeStatus.ACTIVE], pending=counts[KnowledgeStatus.PENDING]
    )


def _counted(
    counts: KnowledgeUpkeepCounts, entry: KnowledgeEntry, at: datetime
) -> KnowledgeUpkeepCounts:
    basis, until = bool(entry.basis), entry.valid_until
    return KnowledgeUpkeepCounts(
        total=counts.total + 1,
        with_basis=counts.with_basis + basis,
        with_valid_until=counts.with_valid_until + (until is not None),
        with_both=counts.with_both + (basis and until is not None),
        with_neither=counts.with_neither + (not basis and until is None),
        past_valid_until=counts.past_valid_until + (until is not None and until <= at),
    )


__all__ = [
    "KNOWLEDGE_REMEMBER_PROMPT",
    "KNOWLEDGE_UPKEEP_PROMPT",
    "KnowledgeUpkeepCounts",
    "KnowledgeUpkeepReport",
    "count_knowledge_upkeep",
    "knowledge_upkeep",
]
