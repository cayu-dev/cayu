"""Settling a ``github_comment`` call a restart left unknown, by asking GitHub.

Each comment ends with a hidden marker naming its call (``toolkit.call_marker``). A lookup reads
the comments of every repository the toolkit was given, newest first, and settles the call as
completed when it finds one with that marker by the login the tool writes as. A receipt naming a
comment is checked by reading that comment. GitHub can't prove a comment was never posted, so a
lookup that read everything and found nothing leaves the call unknown; a GitHub failure on the
way (a refusal, a rate limit past the client's wait) is raised, and the call stays unknown.
A lookup stops itself when the runtime's wait for it ends (``CommentLookupIncomplete``), as the
runtime stops waiting without cancelling it.

Without ``repositories`` the toolkit can reach any repository its connection reaches, which the
lookup can't list, so it only checks receipts.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, aclosing
from datetime import UTC, datetime
from typing import Any, Literal

from cayu.connectors import _common
from cayu.connectors.github._errors import GitHubNotFound
from cayu.connectors.github.client import GitHubClient, _checked_repository
from cayu.connectors.github.markers import trusted_markers
from cayu.connectors.github.pulls import _rest_comment
from cayu.connectors.github.toolkit import _COMMENTS_PAGE, COMMENT, call_marker
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.tool_effects import (
    MAX_RECONCILER_TIMEOUT_SECONDS,
    ToolEffectReceipt,
    ToolEffectReconcilerSpec,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationResult,
)

RECEIPT_SCHEMA = "cayu.github.comment"

#: The tool's own answer, which a receipt's ``structured`` repeats.
_RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "repository": {"type": "string"},
        "number": {"type": "integer"},
        "id": {"type": "integer"},
        "url": {"type": ["string", "null"]},
        "created_at": {"type": ["string", "null"]},
    },
    "required": ["repository", "number", "id", "url", "created_at"],
    "additionalProperties": False,
}

#: How long a lookup or receipt check reads: as long as the runtime waits for any reconciler,
#: which stops waiting then but leaves the reconciler running, so it stops itself.
LOOKUP_TIMEOUT_SECONDS = MAX_RECONCILER_TIMEOUT_SECONDS

#: Where a comment says which issue or pull request it is on.
_ISSUE_PATH = "/issues/"


class CommentLookupIncomplete(RuntimeError):
    """A lookup whose wait ran out before it read every comment, so it can't say the comment
    isn't there. The call stays unknown; ask again, or submit a receipt naming the comment."""


def comment_reconciler(
    gh: GitHubClient | None, repositories: Sequence[str] | None
) -> ToolEffectReconciliationRegistration:
    """The reconciler of ``github_comment`` calling through ``gh``. It looks a call up in
    ``repositories`` (``owner/name``); without them it only checks receipts."""

    return ToolEffectReconciliationRegistration(
        reconciler=CommentReconciler(gh, repositories),
        spec=ToolEffectReconcilerSpec(
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name=f"cayu.connectors.github.{COMMENT}",
                behavior_version="1",
                implementation_version="1",
            ),
            receipt_schema=RECEIPT_SCHEMA,
            receipt_schema_version=1,
            supports_lookup=repositories is not None,
            # A lookup reads every comment of every repository when it must, so it may take as
            # long as the runtime lets any reconciler wait.
            timeout_seconds=MAX_RECONCILER_TIMEOUT_SECONDS,
            result_schema=_RESULT_SCHEMA,
        ),
    )


class CommentReconciler:
    """Whether GitHub holds the comment a ``github_comment`` call posted. Never writes."""

    def __init__(self, gh: GitHubClient | None, repositories: Sequence[str] | None) -> None:
        self._gh = None if gh is None else gh.read_only_view()
        self._repositories = None if repositories is None else tuple(repositories)

    async def reconcile(
        self,
        *,
        context: ToolEffectReconciliationContext,
        receipt: ToolEffectReceipt | None,
    ) -> ToolEffectReconciliationResult:
        if self._gh is None:
            # No connection client: nothing can be read.
            return _unknown("unsupported")
        try:
            # The wait bounds a GitHub call in flight; the lookup also checks it before each page,
            # since an answer that arrives at once never lets the timeout fire.
            async with asyncio.timeout(LOOKUP_TIMEOUT_SECONDS) as wait:
                return await self._reconcile(context, receipt, wait)
        except TimeoutError:
            raise CommentLookupIncomplete(
                f"The lookup's wait of {LOOKUP_TIMEOUT_SECONDS:g} seconds ran out before it read "
                "every comment. The comment may be there; look it up again, or submit a receipt "
                "naming it."
            ) from None

    async def _reconcile(
        self,
        context: ToolEffectReconciliationContext,
        receipt: ToolEffectReceipt | None,
        wait: asyncio.Timeout,
    ) -> ToolEffectReconciliationResult:
        assert self._gh is not None
        key = call_marker(context.idempotency_key).key
        login = await self._gh.login()
        if receipt is None:
            if self._repositories is None:
                return _unknown("unsupported")
            found = await self._search(key, login, self._repositories, wait)
            return _unknown("not_found") if found is None else _completed(context, found)
        named = _named_comment(receipt, self._repositories)
        if named is None:
            return _unknown("conflict")
        repository, number, comment_id = named
        try:
            item = await self._gh.get(f"/repos/{repository}/issues/comments/{comment_id}")
        except GitHubNotFound:
            return _unknown("conflict")
        found = _posted(item, key, login, repository)
        if found is None or found["number"] != number:
            return _unknown("conflict")
        return _completed(context, found)

    async def _search(
        self, key: str, login: str, repositories: Sequence[str], wait: asyncio.Timeout
    ) -> dict[str, Any] | None:
        """The call's comment in ``repositories``: one page of each in turn, newest first, so a
        recent comment is found early however many older ones there are."""

        assert self._gh is not None
        # The toolkit's comment page, which keeps a page of the longest comments within the
        # slot's answer limit.
        query = {"sort": "created", "direction": "desc", "per_page": str(_COMMENTS_PAGE)}
        async with AsyncExitStack() as stack:
            listings = {
                repository: await stack.enter_async_context(
                    aclosing(
                        # GitHub's own next-page links, which a large listing needs.
                        self._gh._pages(f"/repos/{repository}/issues/comments", query, None)
                    )
                )
                for repository in repositories
            }
            while listings:
                for repository, listing in list(listings.items()):
                    deadline = wait.when()
                    if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                        raise TimeoutError
                    items, more = await anext(listing)
                    for item in items:
                        found = _posted(item, key, login, repository)
                        if found is not None:
                            return found
                    if not more:
                        del listings[repository]
        return None


def _posted(item: Any, key: str, login: str, repository: str) -> dict[str, Any] | None:
    """The tool's answer for GitHub's comment ``item`` when ``login`` wrote it ending with the
    marker ``key``, else None."""

    if not isinstance(item, dict) or not isinstance(item.get("id"), int):
        return None
    marked = trusted_markers([_rest_comment(item)], login=login)
    if not marked or marked[0].marker.key != key:
        return None
    issue = str(item.get("issue_url") or "")
    number = issue.rpartition(_ISSUE_PATH)[2] if _ISSUE_PATH in issue else ""
    if not number.isdigit():
        return None
    return {
        "repository": repository,
        "number": int(number),
        "id": item["id"],
        "url": item.get("html_url"),
        "created_at": item.get("created_at"),
    }


def _named_comment(
    receipt: ToolEffectReceipt, repositories: Sequence[str] | None
) -> tuple[str, int, int] | None:
    """The repository, number and comment id a receipt names, from its ``structured`` result,
    if the tool could have commented there."""

    named = receipt.structured or {}
    repository, number, comment_id = named.get("repository"), named.get("number"), named.get("id")
    if not (isinstance(number, int) and number > 0 and isinstance(comment_id, int)):
        return None
    try:
        repository = _checked_repository(repository) if isinstance(repository, str) else None
    except ValueError:
        return None
    if repository is None:
        return None
    if repositories is not None:
        allowed = {name.lower(): name for name in repositories}
        repository = allowed.get(repository.lower())
        if repository is None:
            return None
    return repository, number, comment_id


def _completed(
    context: ToolEffectReconciliationContext, answer: Mapping[str, Any]
) -> ToolEffectReconciliationResult:
    return _settled(
        context,
        schema=RECEIPT_SCHEMA,
        receipt_id=f"{answer['repository']}/comments/{answer['id']}",
        structured=answer,
    )


def _settled(
    context: ToolEffectReconciliationContext,
    *,
    schema: str,
    receipt_id: str,
    structured: Mapping[str, Any],
) -> ToolEffectReconciliationResult:
    """The call completed, with the tool's own ``structured`` answer."""

    structured = dict(structured)
    return ToolEffectReconciliationResult(
        outcome="completed",
        observation="sent",
        receipt=ToolEffectReceipt(
            receipt_id=receipt_id,
            receipt_schema=schema,
            receipt_schema_version=1,
            tool_call_id=context.tool_call_id,
            idempotency_key=context.idempotency_key,
            tool_name=context.tool_name,
            external_system="github",
            outcome="completed",
            # What the call itself answers: the same object, and its JSON for the model.
            message=_common.answer_result(structured).content,
            structured=structured,
            observed_at=datetime.now(UTC),
            source="reconciler",
        ),
    )


def _unknown(
    outcome: Literal["not_found", "conflict", "unsupported"],
) -> ToolEffectReconciliationResult:
    return ToolEffectReconciliationResult(outcome=outcome, observation="outcome_unknown")
