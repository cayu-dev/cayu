"""One GitHub repository's Git objects and branches, through a connection slot.

GitHub's Git Data API in place of ``git fetch`` and ``git push``, for a broker that holds no
credential. Git names an object by its content, so what is read and written here is checked by its
id: a tree or commit GitHub stored differently is refused before any branch names it. Each call
is sent once.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha1
from typing import Any
from urllib.parse import quote

from cayu.connections import MAX_BODY_BYTES, ConnectionCallError, ConnectionClient
from cayu.connectors.github._errors import GitHubAppNotInstalled
from cayu.connectors.github.client import (
    API_VERSION,
    JSON_MEDIA_TYPE,
    RAW_MEDIA_TYPE,
    REPOSITORY_HEADER,
)

#: The largest file a call can carry: base64 adds a third, and the JSON around it a little.
MAX_BLOB_BYTES = (MAX_BODY_BYTES - 1024) // 4 * 3
#: How much text a new tree's own call carries; every other file is stored by a call of its own.
_MAX_INLINE_BYTES = MAX_BODY_BYTES // 2
_GITLINK = "160000"
#: Refusals before sending that another attempt may not meet.
_TRANSIENT_REFUSALS = frozenset({"credential_unavailable", "too_many_calls"})


class GitHubGitFailed(Exception):
    """A call that failed. ``refused``: it had no effect and won't have one if repeated.
    Otherwise a write may have taken effect, or may yet when it is tried again."""

    def __init__(self, reason: str, *, refused: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.refused = refused


@dataclass(frozen=True)
class TreeFile:
    """A file, link or submodule of a tree."""

    path: str
    mode: str
    sha: str
    size: int = 0

    @property
    def is_blob(self) -> bool:
        return self.mode != _GITLINK


@dataclass(frozen=True)
class FileChange:
    """What a new tree has at ``path``: ``content``, or nothing when it is None."""

    path: str
    mode: str
    content: bytes | None


@dataclass(frozen=True)
class NewCommit:
    """The commit to store, whose id the broker computed from the approved tree and message."""

    sha: str
    tree: str
    parent: str
    message: str
    author: Mapping[str, str]
    committer: Mapping[str, str]


def blob_sha(content: bytes) -> str:
    return sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


class GitHubGit:
    def __init__(self, connections: ConnectionClient, slot: str, repository: str) -> None:
        self._connections = connections
        self._slot = slot
        self._repository = repository

    async def _call(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        payload: Mapping[str, Any] | None = None,
        accept: str = JSON_MEDIA_TYPE,
    ) -> tuple[int, bytes]:
        headers = {
            "accept": accept,
            "x-github-api-version": API_VERSION,
            REPOSITORY_HEADER: self._repository,
        }
        body = b""
        if payload is not None:
            headers["content-type"] = "application/json"
            body = json.dumps(payload, ensure_ascii=False).encode()
        try:
            answer = await self._connections.request(
                self._slot,
                method,
                f"/repos/{self._repository}/git/{path}",
                query=query,
                headers=headers,
                body=body,
            )
        except ConnectionCallError as error:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                # Closing the connection failed after the cancellation, and took its place.
                raise asyncio.CancelledError from error
            refused = not error.ambiguous and error.code not in _TRANSIENT_REFUSALS
            raise GitHubGitFailed(error.code or "no_answer", refused=refused) from None
        except GitHubAppNotInstalled:
            raise GitHubGitFailed("app_not_installed", refused=True) from None
        limited = answer.status == 429 or (
            answer.status in {401, 403}
            and (
                answer.header("x-ratelimit-remaining") == "0"
                or answer.header("retry-after") is not None
                or b"secondary rate limit" in answer.body.lower()
            )
        )
        if limited:
            raise GitHubGitFailed("rate_limited")
        if 200 <= answer.status < 300 or (answer.status == 404 and method == "GET"):
            return answer.status, answer.body
        refused = 300 <= answer.status < 500 and answer.status != 408
        raise GitHubGitFailed(f"status_{answer.status}", refused=refused)

    async def _json(self, method: str, path: str, **settings: Any) -> dict[str, Any] | None:
        """GitHub's object; None for a read of something that isn't there."""

        status, body = await self._call(method, path, **settings)
        if status == 404:
            return None
        try:
            answer = json.loads(body)
        except (ValueError, RecursionError):
            answer = None
        if not isinstance(answer, dict):
            raise GitHubGitFailed("malformed_answer")
        return answer

    async def branch(self, ref: str) -> str | None:
        """The commit ``refs/heads/NAME`` is at, or None when there is no such branch."""

        name = quote(ref.removeprefix("refs/"), safe="/")
        found = await self._json("GET", f"ref/{name}")
        if found is None:
            return None
        target = found.get("object")
        if (
            found.get("ref") != ref
            or not isinstance(target, dict)
            or target.get("type") != "commit"
            or type(target.get("sha")) is not str
        ):
            raise GitHubGitFailed("malformed_ref")
        return target["sha"]

    async def commit_tree(self, commit: str) -> str:
        found = await self._json("GET", f"commits/{commit}")
        if found is None:
            raise GitHubGitFailed("commit_not_found", refused=True)
        tree = found.get("tree")
        if (
            found.get("sha") != commit
            or not isinstance(tree, dict)
            or type(tree.get("sha")) is not str
        ):
            raise GitHubGitFailed("malformed_commit")
        return tree["sha"]

    async def files(self, tree: str, *, max_files: int) -> list[TreeFile]:
        """Every file under ``tree``. GitHub cuts a long recursive listing off, and a slot
        refuses one that is too large: such a tree is then listed directory by directory."""

        found: list[TreeFile] = []
        directories = [("", tree)]
        while directories:
            above, sha = directories.pop()
            listed = await self._listing(sha, recursive=True)
            whole = listed is not None
            if listed is None:
                listed = await self._listing(sha, recursive=False)
            if listed is None:
                raise GitHubGitFailed("directory_too_large", refused=True)
            for entry in listed:
                path, mode, name = entry.get("path"), entry.get("mode"), entry.get("sha")
                size = entry.get("size", 0)
                if (
                    type(path) is not str
                    or type(mode) is not str
                    or type(name) is not str
                    or type(size) is not int
                ):
                    raise GitHubGitFailed("malformed_tree")
                if entry.get("type") != "tree":
                    found.append(TreeFile(above + path, mode, name, size))
                elif not whole:
                    directories.append((f"{above}{path}/", name))
            if len(found) > max_files:
                raise GitHubGitFailed("too_many_files", refused=True)
        return found

    async def _listing(self, tree: str, *, recursive: bool) -> list[dict[str, Any]] | None:
        """A tree's entries, or None when GitHub or the slot can't give them all in one answer."""

        try:
            found = await self._json(
                "GET", f"trees/{tree}", query={"recursive": "1"} if recursive else None
            )
        except GitHubGitFailed as failed:
            if failed.reason == "upstream_response_too_large":
                return None
            raise
        if found is None:
            raise GitHubGitFailed("tree_not_found", refused=True)
        entries = found.get("tree")
        if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
            raise GitHubGitFailed("malformed_tree")
        return None if found.get("truncated") is not False else entries

    async def blob(self, sha: str) -> bytes:
        status, content = await self._call("GET", f"blobs/{sha}", accept=RAW_MEDIA_TYPE)
        if status == 404:
            raise GitHubGitFailed("blob_not_found", refused=True)
        if blob_sha(content) != sha:
            raise GitHubGitFailed("blob_differs")
        return content

    async def store(
        self, commit: NewCommit, *, parent_tree: str, changes: Sequence[FileChange]
    ) -> None:
        """Store ``commit`` and its tree, which no branch names yet."""

        if changes:
            entries: list[dict[str, Any]] = []
            inline = 0
            # Deletions first: a file may take a directory's place, or the other way round.
            for change in sorted(changes, key=lambda change: change.content is not None):
                entry: dict[str, Any] = {"path": change.path, "mode": change.mode, "type": "blob"}
                text = None if change.content is None else _text(change.content)
                size = 0 if text is None else len(json.dumps(text, ensure_ascii=False).encode())
                if change.content is None:
                    entry["sha"] = None
                elif text is not None and inline + size <= _MAX_INLINE_BYTES:
                    inline += size
                    entry["content"] = text
                else:
                    entry["sha"] = await self._store_blob(change.content)
                entries.append(entry)
            stored = await self._json(
                "POST", "trees", payload={"base_tree": parent_tree, "tree": entries}
            )
            _require_id(stored, commit.tree, "tree_differs")
        stored = await self._json(
            "POST",
            "commits",
            payload={
                "message": commit.message,
                "tree": commit.tree,
                "parents": [commit.parent],
                "author": dict(commit.author),
                "committer": dict(commit.committer),
            },
        )
        _require_id(stored, commit.sha, "commit_differs")

    async def _store_blob(self, content: bytes) -> str:
        if len(content) > MAX_BLOB_BYTES:
            raise GitHubGitFailed("file_too_large", refused=True)
        sha = blob_sha(content)
        encoded = base64.b64encode(content).decode()
        stored = await self._json(
            "POST", "blobs", payload={"content": encoded, "encoding": "base64"}
        )
        _require_id(stored, sha, "blob_differs")
        return sha

    async def move(self, ref: str, commit: str, *, expected: str | None) -> None:
        """Point ``ref`` at ``commit``: a new branch when ``expected`` is None, else a
        fast-forward from there. GitHub takes no expected commit with the move, so the branch is
        read right before it; a branch somebody else moved forward meanwhile is refused."""

        if expected is None:
            await self._json("POST", "refs", payload={"ref": ref, "sha": commit})
            return
        if await self.branch(ref) != expected:
            raise GitHubGitFailed("branch_moved", refused=True)
        name = quote(ref.removeprefix("refs/"), safe="/")
        await self._json("PATCH", f"refs/{name}", payload={"sha": commit, "force": False})


def _text(content: bytes) -> str | None:
    """``content`` as JSON can carry it unchanged; None when it can't."""

    if b"\0" in content:
        return None
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _require_id(stored: Mapping[str, Any] | None, expected: str, reason: str) -> None:
    if stored is None or stored.get("sha") != expected:
        raise GitHubGitFailed(reason, refused=True)
