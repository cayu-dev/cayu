"""The notice store an application store set built beside its session store.

``open_application_stores`` builds a notice store in the same database as the
session store and records it here. ``CayuApp`` uses that store when the caller
passes the session store but no ``notice_store``, so an app assembled from those
stores keeps its notices, knowledge flags among them, without extra wiring. An
explicit ``notice_store`` always wins, and any other session store keeps no
notice store, as before.
"""

from __future__ import annotations

from cayu._session_store_companions import SessionStoreCompanions
from cayu.notices import NoticeStore

_NOTICE_STORES: SessionStoreCompanions[NoticeStore] = SessionStoreCompanions()


def attach_session_store_notice_store(session_store: object, notice_store: NoticeStore) -> None:
    """Record ``notice_store`` as the notice store beside ``session_store``.

    A store that cannot be weakly referenced is not recorded; an app built on it
    without its own ``notice_store`` keeps none.
    """

    if not isinstance(notice_store, NoticeStore):
        raise TypeError("notice_store must be a NoticeStore.")
    _NOTICE_STORES.attach(session_store, notice_store)


def resolve_notice_store(
    supplied: NoticeStore | None, session_store: object | None
) -> NoticeStore | None:
    """Return ``CayuApp``'s notice store: the supplied one, else the recorded one."""

    if supplied is not None or session_store is None:
        return supplied
    return _NOTICE_STORES.get(session_store)


__all__ = ["attach_session_store_notice_store", "resolve_notice_store"]
