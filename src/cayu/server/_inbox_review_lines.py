"""What each approval of an inbox page is about, for one person.

An approval lists none of its arguments. Its human-review policy may choose one line of them
for a person (``HumanReviewDisclosure.summary``), which a list then shows without the rest of
the review. It is read as that person's review is, so a list never says more than the review.
"""

from __future__ import annotations

import html
from typing import Any

from cayu.approvals.review import HumanReviewContext, HumanReviewDenied
from cayu.runtime._human_review_inspection import skip_paused_call_revalidation
from cayu.server.auth import AuthContext
from cayu.server.inbox import InboxItem, InboxItemReview
from cayu.sessions.pending_actions import PendingActionRecord


def review_context(
    auth_context: AuthContext | None, purpose: str | None
) -> HumanReviewContext | None:
    """Whose reviews a page carries: none without a purpose, or without a verified person."""

    if purpose is None or auth_context is None:
        return None
    return HumanReviewContext(
        recipient=auth_context.subject, tenant=auth_context.tenant, purpose=purpose
    )


async def with_review(
    cayu_app: Any,
    item: InboxItem,
    action: PendingActionRecord,
    context: HumanReviewContext | None,
) -> InboxItem:
    """The item with the person's review line; as it was when the policy refuses them."""

    if context is None or item.kind != "approval" or not cayu_app.human_review_configured:
        return item
    try:
        with skip_paused_call_revalidation():
            view = await cayu_app.inspect_human_review(action.session.id, context=context)
    except (HumanReviewDenied, KeyError, ValueError):
        return item
    status = view.status
    if view.interaction_id is not None and view.interaction_id != action.approval_id:
        # The session went on to another pause after the page was read.
        status = "unavailable"
    line = view.summary if status == "permitted" else None
    return item.model_copy(
        update={
            "review": InboxItemReview(
                status=status,
                label=None if line is None else html.unescape(line.label),
                text=None if line is None else html.unescape(line.text),
                calls=len(view.calls) if status == view.status else 0,
            )
        }
    )
