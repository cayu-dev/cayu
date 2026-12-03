"""Agent sign-ins kept beside the CLI's login, so `cayu cloud agent call` reuses one across calls.

Each sign-in Cloud opens on an Agent lives two minutes whatever is done with it. Opening and
ending one costs two round trips, more than most calls to the Agent take, so a command keeps the
one it opened in ``<login>-agent-sign-ins.json`` beside the login (``auth.json``), and later
commands use it until it ends. The file is private to the user (``0600``, written atomically
under a lock every process shares), holds sign-ins for one person on one Cayu Cloud, keyed by
Organization and Agent, and is never read when anyone else could read it.

A sign-in is ended at the Agent's router, and forgotten, when ``cayu cloud logout``,
``cayu cloud login`` or ``cayu cloud organizations use`` changes the login, and when a command
finds it kept for another person or Cloud. The router refusing one (it ended, or the person was
taken off the Agent) forgets it too; the command then opens a new one.
"""

from __future__ import annotations

import json
import os
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

from cayu._filesystem_lock import cooperative_path_lock
from cayu.cli._cloud_api import CloudLogin
from cayu.cli._cloud_auth import CloudAuthError, CloudAuthStore
from cayu.cli._cloud_private_state import write_private_json

_T = TypeVar("_T")
_LOCK_DIRECTORY = "cayu-cloud-agent-sign-in-locks-v1"
_SCHEMA_VERSION = 1
#: The wall clock kept sign-ins' ends are on: the one clock every process on the machine shares.
_clock = time.time


def sign_ins_path(login_path: Path) -> Path:
    """Where the sign-ins of the login at ``login_path`` are kept."""

    return login_path.with_name(f"{login_path.stem}-agent-sign-ins.json")


class KeptSignIns:
    """The Agent sign-ins kept for one login. Each entry is ``url``, ``session`` (the value),
    ``role`` and ``ends_at`` (wall-clock seconds), and the caller checks one before using it."""

    def __init__(self, login: CloudLogin, api_url: str) -> None:
        self._login = login
        self._api_url = api_url
        self.path = sign_ins_path(login.path)

    def live(self, application_id: str) -> dict[str, Any] | None:
        """The kept sign-in on ``application_id`` while it lives, else None."""

        key = self._key(application_id)
        return self._update(lambda entries: entries.get(key), None)

    def keep(self, application_id: str, entry: dict[str, Any]) -> bool:
        """Keep ``entry`` unless another process kept a live one first, or the login it was
        opened with is gone or another person's now; whether it was kept."""

        key = self._key(application_id)

        def change(entries: dict[str, dict[str, Any]]) -> bool:
            # Under the lock `end_kept_sign_ins` takes after a logout or a new login replaced
            # the login: either it sees this entry and ends it, or this sees the login changed.
            if key in entries or not login_is_current(self._login):
                return False
            entries[key] = entry
            return True

        return self._update(change, False)

    def forget(self, application_id: str, session: str) -> dict[str, Any] | None:
        """Forget the refused ``session``; the live sign-in another process kept instead of it,
        if any."""

        key = self._key(application_id)

        def change(entries: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
            current = entries.get(key)
            if current is not None and current["session"] == session:
                del entries[key]
                return None
            return current

        return self._update(change, None)

    def _key(self, application_id: str) -> str:
        return f"{self._login.organization_id}/{application_id}"

    def _update(self, change: Callable[[dict[str, dict[str, Any]]], _T], unavailable: _T) -> _T:
        """``change`` applied to the live entries under the lock, written back atomically when
        it changed them; ``unavailable`` when nothing can be kept here, which only costs the
        command a sign-in of its own. Sign-ins kept for another person or Cloud are ended."""

        stale: list[dict[str, Any]] = []
        try:
            with _lock(self.path):
                document = _read(self.path)
                entries: dict[str, dict[str, Any]] = {}
                if document is not None:
                    if (
                        document.get("api_url") == self._api_url
                        and document.get("user_id") == self._login.user_id
                    ):
                        entries = _entries(document)
                    else:
                        stale = list(_entries(document).values())
                now = _clock()
                live = {key: entry for key, entry in entries.items() if entry["ends_at"] > now}
                before = set(entries)
                outcome = change(live)
                if document is None and not live:
                    return outcome
                if (
                    document is not None
                    and not stale
                    and set(live) == before
                    and all(live[key] is entries[key] for key in live)
                ):
                    return outcome
                write_private_json(
                    self.path,
                    {
                        "api_url": self._api_url,
                        "schema_version": _SCHEMA_VERSION,
                        "sign_ins": live,
                        "user_id": self._login.user_id,
                    },
                )
                return outcome
        except OSError:
            return unavailable
        finally:
            _end_all(stale)


def login_is_current(login: CloudLogin) -> bool:
    """Whether the saved login ``login`` came from is still there, for the same person."""

    try:
        saved = CloudAuthStore(login.path).load()
    except CloudAuthError:
        return False
    return saved is not None and saved.user_id == login.user_id


def end_kept_sign_ins(login_path: Path) -> int:
    """End and forget every Agent sign-in kept beside the login at ``login_path`` (a logout, a
    new login, another Organization); how many live ones were ended. Never fails the change:
    a sign-in that can't be ended now ends by itself within two minutes."""

    path = sign_ins_path(login_path)
    try:
        with _lock(path):
            document = _read(path)
            path.unlink(missing_ok=True)
    except OSError:
        return 0
    if document is None:
        return 0
    live = [entry for entry in _entries(document).values() if entry["ends_at"] > _clock()]
    _end_all(live)
    return len(live)


@contextmanager
def _lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with cooperative_path_lock(path.parent, path.name, lock_directory_name=_LOCK_DIRECTORY):
        yield


def _read(path: Path) -> dict[str, Any] | None:
    """The kept document, or None when there is none or it can't be trusted: not a regular file
    of this user's that only they can read, or not one this module wrote."""

    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or (
            os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077)
        ):
            return None
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            document = json.loads(handle.read(1024 * 1024))
    except (OSError, ValueError):
        return None
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if not isinstance(document, dict) or document.get("schema_version") != _SCHEMA_VERSION:
        return None
    return document


def _entries(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The well-formed entries of a kept document; the caller still checks each one's address
    and value before sending it anywhere."""

    sign_ins = document.get("sign_ins")
    if not isinstance(sign_ins, dict):
        return {}
    return {
        key: entry
        for key, entry in sign_ins.items()
        if isinstance(key, str)
        and isinstance(entry, dict)
        and all(isinstance(entry.get(name), str) for name in ("url", "session", "role"))
        and isinstance(entry.get("ends_at"), int | float)
        and not isinstance(entry.get("ends_at"), bool)
    }


def _end_all(entries: list[dict[str, Any]]) -> None:
    from cayu.cli._cloud_agent_call import end_kept_entry

    for entry in entries:
        if entry["ends_at"] > _clock():
            end_kept_entry(entry)
