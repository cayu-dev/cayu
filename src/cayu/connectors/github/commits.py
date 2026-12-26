"""One commit added to an open pull request's branch, once, by a fast-forward."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from typing import NoReturn

from cayu.connectors.github import markers as _markers
from cayu.connectors.github._errors import (
    GitHubConflict,
    GitHubError,
    GitHubHeadMoved,
    GitHubLookupIncomplete,
    GitHubNotFound,
    GitHubWriteRefused,
)
from cayu.connectors.github.client import GitHubClient
from cayu.connectors.github.markers import (
    _FILE_MODE,
    _RELOOKUP_WAITS_SECONDS,
    WriteOutcome,
    WrittenOnce,
    _checked_modes,
    _commits_beyond,
    _entries_in,
    _modes_in,
    _one_writer,
    _other_logins,
    _pull_written,
    _same_text,
    _tree_entries,
)
from cayu.connectors.github.pulls import _FULL_SHA

#: What the writes ask their token for.
_PERMISSIONS = {"contents": "write"}


async def commit_to_pull_request_once(
    gh: GitHubClient,
    repository: str,
    number: int,
    *,
    head: str,
    files: Mapping[str, str | None],
    message: str,
    modes: Mapping[str, str] | None = None,
    keep_modes: bool = False,
    only_own_commits: bool = False,
) -> WrittenOnce:
    """Add one commit setting ``files`` to the branch of open pull request ``number``, once
    (``CREATED``). ``head`` is the full sha of the head the change was made for, and the
    commit's one parent. ``files``, ``modes`` and ``keep_modes`` are ``open_pull_request_once``'s;
    a path to delete that isn't there counts as deleted, and a deleted directory holds only the
    paths ``files`` puts under it. The answer's ``commit`` is the commit's sha.

    The branch only moves by a fast-forward from ``head``. When it is elsewhere, the commits
    from ``head`` to it are searched for this change: one whose only parent is ``head``, with
    this ``message``, holding ``files`` as asked. That one is the answer (``FOUND``), whoever
    pushed on top of it since and whether or not the pull request is still open, so keep
    ``head``, ``files`` and ``message`` for running it again. With none, the branch was moved
    by someone else: ``GitHubHeadMoved``, and nothing is on the branch.

    Files that ``head`` has as asked write nothing (``UNCHANGED``, with ``head`` as
    ``commit``). A pull request that is closed or merged, comes from another repository, or
    whose branch is gone raises ``GitHubConflict`` before any write. So does
    ``only_own_commits`` when the head has a commit the base branch lacks that isn't by this
    client's login (GitHub's ``web-flow`` may have committed it). A merge of the base branch
    counts as its author's, and the base's own commits don't count.

    When GitHub refuses to move the branch, or its answer is lost, the branch is read again: on
    the commit it is ``CREATED``, moved by someone else ``GitHubHeadMoved``, and still at
    ``head`` the refusal itself is raised, a branch rule's for example. A lost answer is looked
    for for about 20 seconds, never resent, then raised (``ambiguous``). A lost tree or commit
    is raised at once: nothing names them, and running it again makes them again.

    GitHub's check is that the branch's commit is below the new one, not that it is ``head``.
    So someone who resets the branch to a commit below ``head`` after it was read, and before
    it is moved, has that undone: the commits they dropped are back, under this one, and the
    answer is ``CREATED``.

    The writes ask for ``contents: write`` only; a client already narrowed
    (``with_permissions``), such as one adding ``workflows: write``, is used as it is. A
    read-only client answers ``REFUSED`` with what it ``would`` do.
    """

    if not _FULL_SHA.fullmatch(head):
        raise ValueError(f"head is the full sha of a commit, not {head!r}.")
    if not message.strip():
        raise ValueError("A commit has a message.")
    given = _checked_modes(files, modes)
    writer = gh if gh.permissions is not None else gh.with_permissions(_PERMISSIONS)
    git = f"/repos/{repository}/git"
    path = f"/repos/{repository}/pulls/{number}"

    def refuse(why: str) -> NoReturn:
        raise GitHubConflict(
            f"Pull request {number} of {repository} {why}; nothing was pushed.",
            method="PATCH",
            path=path,
        )

    async def tip_of(branch: str) -> str | None:
        """The branch's commit, from the branch itself: a pull request can show it late."""

        try:
            return (await gh.get(f"{git}/ref/heads/{branch}"))["object"]["sha"]
        except GitHubNotFound:
            return None

    async def left_in(tree: str) -> dict[str, str | None]:
        """What ``tree`` still lacks to be as ``files`` ask, a file at a time: nothing when it
        is. A deleted directory is left with the paths of ``files`` under it alone."""

        there = await _entries_in(gh, git, tree, files)
        put = {name: text for name, text in files.items() if text is not None}
        gone: list[str] = []
        for name, entry in there.items():
            if name in put:
                continue
            if entry.get("type") == "tree":
                gone += [f"{name}/{path}" for path in await _under(gh, git, entry["sha"])]
            else:
                gone.append(name)
        left: dict[str, str | None] = {
            # What is under a path that becomes a file goes with the directory it was in.
            name: None
            for name in gone
            if name not in put and not any(name.startswith(f"{path}/") for path in put)
        }
        for name, text in put.items():
            entry = there.get(name) or {}
            if (entry.get("mode"), entry.get("sha")) != (wanted[name], _blob(text)):
                left[name] = text
        return left

    async def change_in(tip: str) -> str | None:
        """The commit that made this change, among those from ``head`` to ``tip``."""

        try:
            commits, _ = await _commits_beyond(gh, repository, head, tip)
        except GitHubNotFound:
            return None  # ``head`` is no commit there any more.
        for item in commits:
            parents = [parent["sha"] for parent in item.get("parents") or []]
            if (
                parents == [head]
                and _same_text(item["commit"]["message"], message)
                and not await left_in(item["commit"]["tree"]["sha"])
            ):
                return item["sha"]
        return None

    async with _one_writer(gh, (repository.lower(), number, "pull:commit")):
        pull = await gh.get(path)
        branch, home = pull["head"]["ref"], pull["head"].get("repo") or {}
        # Both names are from this one answer, so a renamed repository is still the same one.
        if home.get("full_name") != pull["base"]["repo"]["full_name"]:
            refuse(f"comes from {home.get('full_name') or 'a deleted repository'}")

        def answer(outcome: WriteOutcome, commit: str | None) -> WrittenOnce:
            return replace(_pull_written(outcome, pull, ()), commit=commit)

        is_open = pull["state"] == "open"
        tip = await tip_of(branch) if is_open else pull["head"]["sha"]
        try:
            tree = (await gh.get(f"{git}/commits/{head}"))["tree"]["sha"]
        except GitHubNotFound:
            if tip == head:
                raise
            tree = None  # Moved away from, and gone since: no commit there is on it.
        kept = await _modes_in(gh, git, tree, files) if tree and keep_modes else {}
        #: The mode each path is to have.
        wanted = {name: given.get(name) or kept.get(name, _FILE_MODE) for name in files}
        if tree and tip not in (None, head) and (found := await change_in(tip)):
            return answer(WriteOutcome.FOUND, found)
        if not is_open:
            refuse("is merged" if pull.get("merged_at") else "is closed")
        if tip is None:
            refuse(f"has lost its branch {branch}")
        if tree is None or tip != head:
            raise _moved(path, branch, head, tip)
        changed = await left_in(tree)
        if not changed:
            return answer(WriteOutcome.UNCHANGED, head)
        if only_own_commits:
            base = (await gh.get(f"{git}/ref/heads/{pull['base']['ref']}"))["object"]["sha"]
            commits, _ = await _commits_beyond(gh, repository, base, head)
            if others := await _other_logins(gh, commits):
                refuse(f"has commits by {', '.join(others)}")
        entries = _tree_entries(changed, wanted)
        try:
            made = await writer.post(f"{git}/trees", json={"base_tree": tree, "tree": entries})
        except GitHubWriteRefused:
            return replace(answer(WriteOutcome.REFUSED, None), would=WriteOutcome.CREATED)
        commit = await writer.post(
            f"{git}/commits", json={"message": message, "tree": made["sha"], "parents": [head]}
        )
        try:
            await writer.patch(f"{git}/refs/heads/{branch}", json={"sha": commit["sha"]})
        except GitHubError as error:
            if not isinstance(error, GitHubConflict) and not error.ambiguous:
                raise
            # A refusal is settled by one read; a lost answer may still land.
            for wait in _RELOOKUP_WAITS_SECONDS if error.ambiguous else (0.0,):
                await _markers._sleep(wait)
                try:
                    tip = await tip_of(branch)
                    found = None if tip in (None, head) else await change_in(tip)
                except GitHubError:
                    raise error from None
                if found:
                    mine = found == commit["sha"]
                    return answer(WriteOutcome.CREATED if mine else WriteOutcome.FOUND, found)
                if tip != head:
                    raise _moved(path, branch, head, tip) from error
            raise
        return answer(WriteOutcome.CREATED, commit["sha"])


async def _under(gh: GitHubClient, git: str, tree: str) -> list[str]:
    """The path of everything in ``tree`` that isn't a directory, submodules included."""

    path = f"{git}/trees/{tree}"
    listed = await gh.get(path, query={"recursive": "1"})
    if listed.get("truncated"):
        raise GitHubLookupIncomplete(
            "A directory to delete is too large for GitHub to list whole; nothing was pushed.",
            method="GET",
            path=path,
        )
    return [item["path"] for item in listed["tree"] if item["type"] != "tree"]


def _blob(text: str) -> str:
    """Git's sha of a file holding ``text``."""

    content = text.encode()
    header = b"blob %d\0" % len(content)
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def _moved(path: str, branch: str, head: str, tip: str | None) -> GitHubHeadMoved:
    where = f"is at {tip}" if tip else "is gone"
    return GitHubHeadMoved(
        f"Branch {branch} {where}, not at {head}, and holds no such commit; nothing was pushed.",
        head=tip,
        method="PATCH",
        path=path,
    )
