"""The hard cap of each knowledge recheck run in this process, by its session.

An agent check (``cayu.knowledge.agent_checks``) caps each recheck run. The cap is a
``reserved_session_cap``, the same kind as a fork controller's per-fork cap: every model
step of the run reserves the cap's ``reservation`` in the budget ledger before it is
sent, and is refused when that would pass the cap, so the step in flight can't overrun
it. ``CayuApp`` hands :meth:`KnowledgeRecheckCaps.limits` to its ``RunLimitController``,
which adds them to a session's host limits before every step, compaction and auxiliary
call, as it does a fork's caps.

A cap is known only to the process that started the recheck, while its run lasts. A
session marked as a recheck (its ``knowledge_recheck`` metadata) without a cap here, one
resumed after a restart or in another process, is refused before any model step rather
than run uncapped.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

from cayu._fork_controller_errors import ForkControllerDenied
from cayu.budgets.base import BudgetLimit, _EffectiveBudgetLimit, reserved_session_cap

if TYPE_CHECKING:
    from cayu.sessions.records import Session

#: The session metadata key a recheck run carries.
KNOWLEDGE_RECHECK_METADATA_KEY = "knowledge_recheck"


class KnowledgeRecheckCaps:
    """The cap of each recheck run this process has in flight, by session id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._caps: dict[str, tuple[str, BudgetLimit]] = {}

    def hold(self, session_id: str, check_id: str, cap: BudgetLimit) -> Callable[[], None]:
        """Cap ``session_id``'s run at ``cap`` until the returned function is called."""

        with self._lock:
            if session_id in self._caps:
                raise ValueError(f"Recheck session {session_id!r} already has a cap.")
            self._caps[session_id] = (check_id, cap)

        def release() -> None:
            with self._lock:
                self._caps.pop(session_id, None)

        return release

    def limits(self, session: Session) -> tuple[_EffectiveBudgetLimit, ...]:
        """The cap for ``session``'s steps: none for a session that isn't a recheck."""

        with self._lock:
            found = self._caps.get(session.id)
        if found is None:
            if isinstance(session.metadata.get(KNOWLEDGE_RECHECK_METADATA_KEY), dict):
                # ForkControllerDenied is the error every caller of the host limits
                # handles as "this session may not run a model step".
                raise ForkControllerDenied(
                    "This knowledge recheck's cap isn't known to this process, so it can't "
                    "run: a recheck runs only while the check that started it waits."
                )
            return ()
        check_id, cap = found
        return (
            reserved_session_cap(
                cap,
                owner=f"knowledge_recheck:{check_id}",
                session_id=session.id,
                instance_id=session.instance_id,
            ),
        )


__all__ = ["KNOWLEDGE_RECHECK_METADATA_KEY", "KnowledgeRecheckCaps"]
