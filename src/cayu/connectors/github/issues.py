"""What filing an issue needs around it: a label that exists, and its place under a parent."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from urllib.parse import quote

from cayu.connectors.github._errors import (
    GitHubConflict,
    GitHubError,
    GitHubLookupIncomplete,
    GitHubNotFound,
    GitHubWriteRefused,
)
from cayu.connectors.github.client import GitHubClient
from cayu.connectors.github.markers import WriteOutcome

_LABEL_TAKEN = "already_exists"


async def ensure_label(
    gh: GitHubClient,
    repository: str,
    name: str,
    *,
    color: str | None = None,
    description: str | None = None,
) -> WriteOutcome:
    """Make sure ``repository`` has the label ``name``, which GitHub matches ignoring case.

    One that exists is left as it is (``FOUND``), whatever its ``color`` (six hex digits, no
    ``#``) and ``description``; else it is created (``CREATED``), with GitHub's own colour when
    none is given. One another writer created first is ``FOUND``. A creation whose answer was
    lost is looked for, never resent, and its error raised when the label isn't there. A
    read-only client looks, and answers ``REFUSED`` when it would have to create it.
    """

    if not name.strip() or name in (".", ".."):
        raise ValueError(f"Not a label's name: {name!r}.")
    labels = f"/repos/{repository}/labels"

    async def exists() -> bool:
        try:
            await gh.get(f"{labels}/{quote(name, safe='')}")
        except GitHubNotFound:
            return False
        return True

    if await exists():
        return WriteOutcome.FOUND
    label = {"name": name, "color": color, "description": description}
    try:
        await gh.post(labels, json={key: value for key, value in label.items() if value})
    except GitHubWriteRefused:
        return WriteOutcome.REFUSED
    except GitHubConflict as error:
        if _LABEL_TAKEN not in error.codes:
            raise
        return WriteOutcome.FOUND
    except GitHubError as error:
        if not error.ambiguous or not await _there(exists):
            raise
    return WriteOutcome.CREATED


async def link_sub_issue(
    gh: GitHubClient,
    repository: str,
    parent: int,
    *,
    child_id: int,
    replace_parent: bool = False,
) -> WriteOutcome:
    """Link an issue under issue ``parent`` (its number) of ``repository``, as its sub-issue.

    ``child_id`` is the issue's ``id``, as ``file_issue_once`` answers it, not its number; GitHub
    takes one from any repository of the same owner. One linked there already is left
    (``FOUND``); else it is linked (``CREATED``). An issue has one parent: GitHub refuses one
    that has another (``GitHubConflict``), unless ``replace_parent`` moves it here. A link whose
    answer was lost is looked for, never resent, and its error raised when it isn't there. A
    read-only client looks, and answers ``REFUSED`` when it would have to link it.
    """

    path = f"/repos/{repository}/issues/{parent}/sub_issues"

    async def linked() -> bool:
        page = await gh.list(path)
        if any(isinstance(item, dict) and item.get("id") == child_id for item in page.items):
            return True
        if not page.complete:
            raise GitHubLookupIncomplete(
                f"The sub-issues of {repository}#{parent} were read up to the page limit without "
                f"finding the issue {child_id}; nothing was linked.",
                method="GET",
                path=path,
            )
        return False

    if await linked():
        return WriteOutcome.FOUND
    link: dict[str, object] = {"sub_issue_id": child_id}
    if replace_parent:
        link["replace_parent"] = True
    try:
        await gh.post(path, json=link)
    except GitHubWriteRefused:
        return WriteOutcome.REFUSED
    except GitHubError as error:
        # Refused, another writer may have linked it first; lost, it may have landed.
        if not (error.ambiguous or isinstance(error, GitHubConflict)) or not await _there(linked):
            raise
        return WriteOutcome.CREATED if error.ambiguous else WriteOutcome.FOUND
    return WriteOutcome.CREATED


async def _there(look: Callable[[], Awaitable[bool]]) -> bool:
    """Whether ``look`` finds what a failed write was to make. A look that fails too says no, so
    the write's own error, which says whether it may have landed, is the one raised."""

    try:
        return await look()
    except GitHubError:
        return False
