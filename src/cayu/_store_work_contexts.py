"""The work-context store an application store set built beside its session store.

``open_application_stores`` builds one in the same database as the session store and records
it here, as it does a notice store (``cayu._store_notices``). ``CayuApp`` uses it when the
caller passes the session store but no ``work_context_store``, so that erasing a knowledge
entry reaches the recall staged for agents.
"""

from __future__ import annotations

from cayu._session_store_companions import SessionStoreCompanions
from cayu.work_context import AgentWorkContextStore

_WORK_CONTEXT_STORES: SessionStoreCompanions[AgentWorkContextStore] = SessionStoreCompanions()


def attach_session_store_work_context_store(
    session_store: object, work_context_store: AgentWorkContextStore
) -> None:
    """Record ``work_context_store`` as the work-context store beside ``session_store``.

    A store that cannot be weakly referenced is not recorded; an app built on it
    without its own ``work_context_store`` keeps none.
    """

    if not isinstance(work_context_store, AgentWorkContextStore):
        raise TypeError("work_context_store must be an AgentWorkContextStore.")
    _WORK_CONTEXT_STORES.attach(session_store, work_context_store)


def resolve_work_context_store(
    supplied: AgentWorkContextStore | None, session_store: object | None
) -> AgentWorkContextStore | None:
    """Return ``CayuApp``'s work-context store: the supplied one, else the recorded one."""

    if supplied is not None and not isinstance(supplied, AgentWorkContextStore):
        raise TypeError("work_context_store must be an AgentWorkContextStore.")
    if supplied is not None or session_store is None:
        return supplied
    return _WORK_CONTEXT_STORES.get(session_store)


__all__ = ["attach_session_store_work_context_store", "resolve_work_context_store"]
