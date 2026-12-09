"""A token for each live knowledge store object, for keys that must not outlive it.

What the checks remember about a run (``cayu.knowledge.checks``) is keyed by the store it
read through, and some of it stays after the run ends. An ``id()`` can be reused by a new
object once the old one is freed, so it can't be such a key. :data:`STORE_TOKENS` gives
each store object a number taken from a counter that never repeats, recorded beside a weak
reference to the store as ``SessionStoreCompanions`` records companions: looked up by
``id`` and then checked to be the same object, so a new store at a freed store's address
gets a new token. When a store is freed its token stops being live and
:attr:`StoreTokens.generation` moves on, so holders of keys purge theirs. A store that can't
be weakly referenced gets no token: nothing is shared or remembered for it.
"""

from __future__ import annotations

import functools
import itertools
import threading
import weakref


class StoreTokens:
    def __init__(self) -> None:
        # Reentrant: a store freed while the lock is held runs its callback in this thread.
        self._lock = threading.RLock()
        self._counter = itertools.count(1)
        self._records: dict[int, tuple[weakref.ref[object], int]] = {}
        self._live: set[int] = set()
        self._generation = 0

    @property
    def generation(self) -> int:
        """How many tracked stores have been freed: a holder purges when it moves."""

        with self._lock:
            return self._generation

    def token(self, store: object) -> int | None:
        """``store``'s token, the same for as long as it lives and never another's; ``None``
        for a store that can't be weakly referenced."""

        with self._lock:
            record = self._records.get(id(store))
            if record is not None and record[0]() is store:
                return record[1]
            token = next(self._counter)
            try:
                reference = weakref.ref(store, functools.partial(self._freed, id(store), token))
            except TypeError:
                return None
            self._records[id(store)] = (reference, token)
            self._live.add(token)
            return token

    def live(self, token: int) -> bool:
        with self._lock:
            return token in self._live

    def _freed(self, key: int, token: int, reference: weakref.ref[object]) -> None:
        with self._lock:
            record = self._records.get(key)
            if record is not None and record[0] is reference:
                del self._records[key]
            self._live.discard(token)
            self._generation += 1


#: The process's tokens, shared by every registry.
STORE_TOKENS = StoreTokens()
