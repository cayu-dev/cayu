"""The hard cap of each knowledge recheck run in this process, by its session.

An agent check (``cayu.knowledge.agent_checks``) may cap each recheck run. The cap is a
``reserved_session_cap``, the same kind as a fork controller's per-fork cap: every model
step of the run reserves the cap's ``reservation`` in the budget ledger before it is
sent, and is refused when that would pass the cap, so the step in flight can't overrun
it. ``CayuApp`` hands :meth:`KnowledgeRecheckCaps.limits` to its ``RunLimitController``,
which adds them to a session's host limits before every step, compaction and auxiliary
call, as it does a fork's caps.

A cap may follow prices that change, such as a Cayu Gateway's catalog: the check's
``cap_pricing`` gives the book the cap is priced with, and :meth:`KnowledgeRecheckCaps.price`
asks it before each step, on the asynchronous path. The cap's ledger identity doesn't
depend on its book, so a new price keeps the cap and what it has reserved.

A recheck, capped or not, is known only to the process that started it, while its run
lasts. A session marked as a recheck (its ``knowledge_recheck`` metadata) that isn't known
here, one resumed after a restart or in another process, is refused before any model step:
nothing waits for its verdict, and a cap it had is gone.

The runs that plan and evaluate knowledge maintenance (``cayu.knowledge.agent_maintenance``)
are held, capped and refused the same way, under their own metadata key.
"""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Literal

from cayu._fork_controller_errors import ForkControllerDenied
from cayu.budgets.base import (
    BudgetLimit,
    _copy_budget_limit_fields,
    _EffectiveBudgetLimit,
    reserved_session_cap,
)
from cayu.session_metadata import KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY

if TYPE_CHECKING:
    from cayu.budgets.pricing import PriceBook
    from cayu.sessions.records import Session

#: The session metadata key a recheck run carries.
KNOWLEDGE_RECHECK_METADATA_KEY = "knowledge_recheck"

#: Whose cap the budget ledger counts a run against, as ``reserved_session_cap`` knows it.
#: It is stored with each reservation and has nothing to do with the metadata keys.
KnowledgeCapOwner = Literal["knowledge_recheck", "knowledge_maintenance_run"]

#: Gives the book a recheck's cap is priced with, such as
#: ``cayu.fork_controllers.gateway_fork_cap_pricing(...)``.
KnowledgeRecheckCapPricing = Callable[[], Awaitable["PriceBook"]]


class _Held:
    """One run in flight: what it is for, its cap, and the cap as last priced."""

    __slots__ = ("cap", "owner", "priced", "pricing")

    def __init__(
        self, owner: str, cap: BudgetLimit | None, pricing: KnowledgeRecheckCapPricing | None
    ) -> None:
        self.owner = owner
        self.cap = cap
        self.pricing = pricing
        # The book ``pricing`` last gave, and the cap priced with it.
        self.priced: tuple[PriceBook, BudgetLimit] | None = None


class KnowledgeRecheckCaps:
    """Each recheck run this process has in flight, by session id, with its cap if any."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._caps: dict[str, _Held] = {}

    def hold(
        self,
        session_id: str,
        check_id: str,
        cap: BudgetLimit | None,
        pricing: KnowledgeRecheckCapPricing | None = None,
        *,
        owner: KnowledgeCapOwner = "knowledge_recheck",
    ) -> Callable[[], None]:
        """Let ``session_id`` run as a recheck until the returned function is called, capped
        at ``cap`` unless that is ``None``, and priced with what ``pricing`` gives when it
        is set."""

        with self._lock:
            if session_id in self._caps:
                raise ValueError(f"Recheck session {session_id!r} is already running.")
            self._caps[session_id] = _Held(f"{owner}:{check_id}", cap, pricing)

        def release() -> None:
            with self._lock:
                self._caps.pop(session_id, None)

        return release

    async def price(self, session: Session) -> None:
        """Price ``session``'s cap with the book its check's ``cap_pricing`` gives now.

        Nothing happens for a session that isn't a recheck held here, or whose cap has no
        ``cap_pricing``. A book given before is not priced again. When ``cap_pricing``
        fails the step that asked is refused, so the cap is never checked or reserved at
        prices it would not give; :meth:`limits` keeps the cap as last priced for
        synchronous readers, which never refuse.
        """

        with self._lock:
            held = self._caps.get(session.id)
        if held is None or held.cap is None or held.pricing is None:
            return
        try:
            book = await held.pricing()
            if held.priced is not None and held.priced[0] is book:
                return
            fields = _copy_budget_limit_fields(held.cap)
            fields["pricing"] = book
            priced = BudgetLimit(**fields)
        except Exception as exc:
            raise ForkControllerDenied(
                "The prices for this knowledge recheck's cap cannot be read, so its steps "
                "cannot run until they can."
            ) from exc
        held.priced = (book, priced)

    def limits(self, session: Session) -> tuple[_EffectiveBudgetLimit, ...]:
        """The cap for ``session``'s steps: none for a session that isn't a recheck, or for
        one whose check gives no cap."""

        with self._lock:
            found = self._caps.get(session.id)
        if found is None:
            if any(
                isinstance(session.metadata.get(key), dict)
                for key in (KNOWLEDGE_RECHECK_METADATA_KEY, KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY)
            ):
                # ForkControllerDenied is the error every caller of the host limits
                # handles as "this session may not run a model step".
                raise ForkControllerDenied(
                    "This knowledge recheck or maintenance run wasn't started by this process, "
                    "so it can't run: it runs only while what started it waits."
                )
            return ()
        if found.cap is None:
            return ()
        cap = found.cap if found.priced is None else found.priced[1]
        return (
            reserved_session_cap(
                cap,
                owner=found.owner,
                session_id=session.id,
                instance_id=session.instance_id,
            ),
        )


__all__ = [
    "KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY",
    "KNOWLEDGE_RECHECK_METADATA_KEY",
    "KnowledgeRecheckCapPricing",
    "KnowledgeRecheckCaps",
]
