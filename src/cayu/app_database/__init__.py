"""An application's own tables beside Cayu's, on PostgreSQL or in a local SQLite file.

``AppDatabase`` runs plain SQL in transactions and applies the application's numbered
revisions to its schema; ``lock`` and ``try_lock`` keep two transactions from working on one
key. No ORM is involved, and each part works alone. See ``docs/app-database.md``.

Public import surface; implementations load on first access."""

from typing import Any as _Any

from cayu._api import resolve_export as _resolve_export
from cayu._api import wildcard_names as _wildcard_names
from cayu.app_database._exports import EXPORTS as _EXPORTS
from cayu.app_database._exports import PUBLIC_NAMES as _PUBLIC_NAMES

__all__ = _wildcard_names(_PUBLIC_NAMES, _EXPORTS)


def __getattr__(name: str) -> _Any:
    return _resolve_export(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
