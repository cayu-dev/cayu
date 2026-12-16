from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from cayu.knowledge._review_wait import (
    KNOWLEDGE_REVIEW_WAIT_TOOL_NAME,
    MAX_KNOWLEDGE_REVIEW_CHARS,
    asks_for_review,
    later,
    read_review_token,
    reviews_answered,
)
from cayu.knowledge.checks import KnowledgeChecks
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.display import ToolDisplay
from cayu.tools.knowledge import MAX_KNOWLEDGE_TOOL_LIMIT
from cayu.tools.sleep_until import SleepUntilPlan

#: Most reviews one call may name: as many entries as one knowledge tool result lists.
MAX_KNOWLEDGE_REVIEWS_PER_WAIT = MAX_KNOWLEDGE_TOOL_LIMIT


class KnowledgeReviewWaitTool(Tool):
    """Built-in tool that parks the session while a person is asked about knowledge.

    Opt-in, beside ``KnowledgeChecks(ask_wait=...)``: built with the application's own
    registry (registration refuses another) and registered on the agents that may wait.
    A revision a person is being asked about is
    withheld from the model with a review to pass here; the call parks the session as
    ``sleep_until`` does (same pause, wake task and requirements) until the latest end
    among the reviews' windows, at most ``ask_wait`` from now, and the model then reads
    the entries again. The window's end comes from the review, which the registry sealed:
    a review it didn't seal (made up, changed, or under another key) is refused, so
    the session never waits past a window, however often it calls. It wakes earlier
    once no question it waits on is open (``may_wake_early``).
    """

    pauses_session = True
    pause_kind = "wake"

    spec = ToolSpec(
        display=ToolDisplay(verb="Waited for", noun="knowledge review"),
        name=KNOWLEDGE_REVIEW_WAIT_TOOL_NAME,
        description=(
            "Wait while a person is asked whether withheld knowledge still holds. Pass the "
            "reviews given with the withheld entries. The session stops using resources "
            "while it waits; when this call returns, read those entries again to see what "
            "they say now."
        ),
        parallel_safe=False,
        # As for sleep_until: the runtime parks the call before it runs, and ``run`` only
        # reports why it did not, so replaying it is safe.
        effect=ToolEffect.NONE,
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["reviews"],
            "properties": {
                "reviews": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_KNOWLEDGE_REVIEWS_PER_WAIT,
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_KNOWLEDGE_REVIEW_CHARS,
                    },
                    "description": "The reviews given with the withheld entries, as given.",
                }
            },
        },
    )

    def __init__(self, checks: KnowledgeChecks, spec: ToolSpec | None = None) -> None:
        if not isinstance(checks, KnowledgeChecks):
            raise TypeError("checks must be the application's KnowledgeChecks.")
        if checks.ask_wait is None:
            raise ValueError("Waiting for a review needs KnowledgeChecks(ask_wait=...).")
        super().__init__(type(self).spec if spec is None else spec)
        self.checks = checks

    @property
    def knowledge_review_checks(self) -> KnowledgeChecks:
        """The registry whose reviews it reads; registration requires the app's."""

        return self.checks

    def _execution_profile_material(self) -> dict[str, object]:
        assert self.checks.ask_wait is not None
        return {"ask_wait_seconds": self.checks.ask_wait.total_seconds()}

    def plan_wake(self, arguments: dict[str, Any], *, now: datetime) -> SleepUntilPlan:
        """The wake for one call; raise ``ValueError`` if refused."""

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware.")
        now = now.astimezone(UTC)
        ask_wait = self.checks.ask_wait
        assert ask_wait is not None
        reviews = arguments.get("reviews")
        if set(arguments) != {"reviews"} or type(reviews) is not list:
            raise ValueError("pass reviews, a list of the reviews given with withheld entries.")
        if not 1 <= len(reviews) <= MAX_KNOWLEDGE_REVIEWS_PER_WAIT:
            raise ValueError(f"pass 1 to {MAX_KNOWLEDGE_REVIEWS_PER_WAIT} reviews.")
        ends = []
        for review in reviews:
            read = read_review_token(self.checks._review_key, review)
            if read is None:
                raise ValueError(
                    "a review is not one this application gave; read the entry again for "
                    "its current review."
                )
            ends.append(read[1])
        # No later than the reviews' windows, and never more than one window from now.
        deadline = min(max(ends), later(now, ask_wait))
        until = deadline.isoformat().replace("+00:00", "Z")
        return SleepUntilPlan(requested={"until": until}, deadline=deadline, resolved_at=now)

    def wakes_early_on(self, notice_key: str) -> bool:
        """Whether acknowledging or resolving this notice may let a call wake early."""

        return asks_for_review(notice_key)

    async def may_wake_early(self, arguments: dict[str, Any], *, app: Any) -> bool:
        """Whether a call asleep with these stored arguments (the model's, so each review
        is verified before any read) may wake now: no question they name is still open.
        Wake reconciliation and the early attempt ask, reading the app's notice store; the
        woken model reads the entries again in its own scope."""

        reviews = arguments.get("reviews")
        if type(reviews) is not list or len(reviews) > MAX_KNOWLEDGE_REVIEWS_PER_WAIT:
            return False
        return await reviews_answered(self.checks, app.notice_store, reviews)

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        try:
            plan = self.plan_wake(args, now=ctx._runtime_now() or datetime.now(UTC))
        except ValueError as exc:
            return ToolResult(
                content=f"Invalid {KNOWLEDGE_REVIEW_WAIT_TOOL_NAME} arguments: {exc}",
                is_error=True,
            )
        if plan.reached:
            return ToolResult(
                content=(
                    "No wait: the time to wait for these reviews has passed. Read the "
                    "entries again to see what they say now."
                )
            )
        return ToolResult(
            content=(
                f"{KNOWLEDGE_REVIEW_WAIT_TOOL_NAME} did not pause: it cannot pause a "
                "task-backed run that no task worker owns or a subagent such a run waits "
                "on, a subagent of an approved or answered round under a task, or a round "
                "where a tool needed approval. The entries stay withheld until a person "
                "answers or the time to wait ends. Continue without them, or call again in "
                "a later round without other tools."
            ),
            is_error=True,
        )
