"""The email question-to-reply example in `cayu guide long-running` runs as printed."""

from __future__ import annotations

import asyncio
import contextlib
import re
import sqlite3
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cayu import AgentSpec, CayuApp, RunOutcome
from cayu.approvals import (
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolArgumentReview,
    ToolCallProposalStatus,
)
from cayu.approvals.review import HumanReviewContext
from cayu.cli import main
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelRequest, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    PendingActionKind,
    PendingActionQuery,
    SessionQuery,
    SessionStatus,
    active_seconds,
)
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import TaskCreate, TaskQuery, TaskStatus, run_task_worker
from cayu.tools import (
    StaticToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
    ToolPolicyRouter,
    UserInputTool,
)

if TYPE_CHECKING:
    import pytest

_REVIEW_KEY = b"email-reply-guide-test-binding-k"
_WORKER_QUERY = TaskQuery(types=("review-item", "email-reply", "answer-question"))


class _FakeMailService:
    def __init__(self, *, send_delay_s: float = 0.0) -> None:
        self.sent: list[dict[str, str]] = []
        self._by_key: dict[str, str] = {}
        self._send_delay_s = send_delay_s

    async def send(self, *, to: str, body: str, idempotency_key: str | None) -> str:
        assert idempotency_key
        if idempotency_key in self._by_key:
            return self._by_key[idempotency_key]
        if self._send_delay_s > 0:
            await asyncio.sleep(self._send_delay_s)
        message_id = f"msg-{len(self.sent) + 1}"
        self._by_key[idempotency_key] = message_id
        self.sent.append({"id": message_id, "to": to, "body": body, "key": idempotency_key})
        return message_id


class _AskRecipientPolicy(ToolPolicy):
    """Recipient policy for `ask-...` sending sessions, matching the lost-worker guide pattern."""

    def __init__(self, approved_address: Callable[[str], Awaitable[str | None]]) -> None:
        self.approved_address = approved_address

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="ask-recipient-policy", behavior_version="1", implementation_version="1"
        )

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name != "send_question":
            return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL)
        if request.session.id.startswith("ask-"):
            item_id = request.session.labels.get("item")
            approved = await self.approved_address(item_id) if item_id else None
            if isinstance(approved, str) and approved and request.arguments.get("to") == approved:
                return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            reason="Recipient is not pre-approved for this item.",
        )


class _EmailReviewProvider(ScriptedModelProvider):
    """Deterministic request-aware provider with a stable identity across restarts."""

    def __init__(self) -> None:
        super().__init__(response_factory=self._respond)

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="email-review-guide-provider",
            behavior_version="1",
            implementation_version="1",
        )

    def _respond(self, request: ModelRequest) -> list[ModelStreamEvent]:
        tool_answers = [
            "".join(
                str(getattr(part, "content", None) or getattr(part, "text", ""))
                for part in message.content
            )
            for message in request.messages
            if message.role == "tool"
        ]
        user_text = "".join(
            getattr(part, "text", "")
            for message in request.messages
            if message.role == "user"
            for part in message.content
        )
        if "Item D" in user_text:
            if not tool_answers:
                return [
                    ModelStreamEvent.tool_call(
                        name="ask_user", arguments={"question": "Which cost center?"}
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            if len(tool_answers) == 1:
                return [
                    ModelStreamEvent.tool_call(
                        name="ask_user", arguments={"question": "Which project code?"}
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            return [
                ModelStreamEvent.text_delta(f"Resolved with: {', '.join(tool_answers)}"),
                ModelStreamEvent.completed(),
            ]
        if "Item E" in user_text:
            if not tool_answers:
                return [
                    ModelStreamEvent.tool_call(
                        name="ask_user", arguments={"question": "Confirm account?"}
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            return [
                ModelStreamEvent.error("model backend failed"),
                ModelStreamEvent.completed(),
            ]
        if tool_answers:
            return [
                ModelStreamEvent.text_delta(f"Resolved with: {tool_answers[-1]}"),
                ModelStreamEvent.completed(),
            ]
        if "Item A" in user_text or "Item F" in user_text:
            return [
                ModelStreamEvent.tool_call(
                    name="ask_user", arguments={"question": "Which cost center?"}
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        if "Item B" in user_text:
            return [
                ModelStreamEvent.text_delta("Item B approved."),
                ModelStreamEvent.completed(),
            ]
        if "Item C" in user_text:
            return [
                ModelStreamEvent.tool_call(
                    name="ask_user", arguments={"question": "Confirm vendor tax id?"}
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        raise AssertionError(f"Unexpected prompt: {user_text!r}")


def _extract_guide_namespace(capsys: pytest.CaptureFixture[str]) -> tuple[str, dict[str, Any]]:
    assert main(["guide", "long-running#ask-by-email-and-go-on-when-the-reply-comes"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("### Ask by email and go on when the reply comes\n")
    for expected in (
        "cayu guide lost-worker#send-something-once-from-a-worker",
        "cayu guide diagnostics#execution-profile-mismatch",
        "#cancel-a-whole-job",
        "HumanReviewPolicy",
        "TaskRetryBudget",
        "TaskDeferred",
        "active_time_limit",
        "execution_deadline=deadline",
    ):
        assert expected in section, expected

    snippets = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(snippets) == 1
    namespace: dict[str, Any] = {}
    exec(
        compile(snippets[0], "long-running#ask-by-email-and-go-on-when-the-reply-comes", "exec"),
        namespace,
    )

    assert main(["guide", "lost-worker#send-something-once-from-a-worker"]) == 0
    lost_worker_section = capsys.readouterr().out
    [send_snippet] = re.findall(r"```python\n(.*?)```", lost_worker_section, re.DOTALL)
    send_ns: dict[str, Any] = {}
    exec(compile(send_snippet, "lost-worker#send-something-once-from-a-worker", "exec"), send_ns)
    namespace["SendQuestion"] = send_ns["SendQuestion"]
    return section, namespace


def _make_app_builder(
    ns: dict[str, Any],
    *,
    sessions_db: Path,
    tasks_db: Path,
    mail: _FakeMailService,
    approved_addresses: dict[str, str],
) -> Callable[[], tuple[CayuApp, _EmailReviewProvider]]:
    async def lookup_approved_address(item_id: str) -> str | None:
        return approved_addresses.get(item_id)

    def build_app() -> tuple[CayuApp, _EmailReviewProvider]:
        provider = _EmailReviewProvider()
        policy = ToolPolicyRouter(
            {"send_question": _AskRecipientPolicy(lookup_approved_address)},
            default=StaticToolPolicy(allow=["ask_user"]),
        )
        app = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            human_review_policy=ToolArgumentReview(
                {"send_question": ("to", "body")},
                binding_key=_REVIEW_KEY,
            ),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="reviewer", model="scripted-model"),
            tools=[UserInputTool()],
            proposal_tools=[ns["SendQuestion"](mail)],
            tool_policy=policy,
        )
        return app, provider

    return build_app


def test_email_question_pause_to_reply_runs_with_one_worker_and_sqlite_restarts(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _section, ns = _extract_guide_namespace(capsys)
    db_path = tmp_path / "questions.db"
    ns["init_question_db"](db_path)

    mail = _FakeMailService()
    build_app = _make_app_builder(
        ns,
        sessions_db=tmp_path / "sessions.db",
        tasks_db=tmp_path / "tasks.db",
        mail=mail,
        approved_addresses={
            "item-a": "finance@example.test",
            "item-b": "finance@example.test",
            "item-c": "finance@example.test",
        },
    )
    handler = ns["make_email_review_handler"](db_path, item_limit_s=600.0, defer_seconds=0.05)

    async def scenario() -> None:
        # Phase 1: One worker runs item A (pauses on ask_user, mails once, frees worker)
        # and item B (completes while item A waits).
        app, _provider1 = build_app()
        assert app.task_store is not None
        try:
            task_a = await app.create_task(
                TaskCreate(
                    type="review-item",
                    restartable=True,
                    input={
                        "item_id": "item-a",
                        "prompt": "Review Item A.",
                        "to": "finance@example.test",
                    },
                )
            )
            task_b = await app.create_task(
                TaskCreate(
                    type="review-item",
                    restartable=True,
                    input={
                        "item_id": "item-b",
                        "prompt": "Review Item B.",
                        "to": "finance@example.test",
                    },
                )
            )
            handled = await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=2,
                ),
                timeout=30,
            )
            assert handled == 2

            done_a = await app.task_store.load_task(task_a.id)
            done_b = await app.task_store.load_task(task_b.id)
            assert done_a is not None and done_a.status is TaskStatus.COMPLETED
            assert done_a.result == {"paused_session": "review-item-a"}
            assert done_b is not None and done_b.status is TaskStatus.COMPLETED
            assert done_b.result == {
                "session_id": "review-item-b",
                "answer": "Item B approved.",
            }

            session_a = await app.session_store.load("review-item-a")
            assert session_a is not None
            assert session_a.status is SessionStatus.INTERRUPTED
            assert session_a.labels == {"item": "item-a"}
            assert session_a.execution_deadline is not None
            assert session_a.execution_deadline.source == "active_time_limit"

            pending_a = await app.session_store.query_pending_actions(
                PendingActionQuery(session_id="review-item-a", kind=PendingActionKind.USER_INPUT)
            )
            [question_a] = pending_a.actions
            assert question_a.input_id is not None
            send_a_id = f"ask-review-item-a-{question_a.input_id}"
            send_a_session = await app.session_store.load(send_a_id)
            assert send_a_session is not None
            assert send_a_session.labels == {"item": "item-a"}
            assert send_a_session.execution_deadline is not None
            assert send_a_session.execution_deadline.source == "active_time_limit"

            assert len(mail.sent) == 1
            assert mail.sent[0]["id"] == "msg-1"
            assert mail.sent[0]["to"] == "finance@example.test"
            assert mail.sent[0]["body"] == "Which cost center?"
        finally:
            await app.aclose()

        # Simulate a reply arriving before `email_questions.message_id` was stored for item A.
        with contextlib.closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute(
                "UPDATE email_questions SET message_id = NULL WHERE session_id = ?",
                ("review-item-a",),
            )

        # Phase 2: Rebuild the application on the same SQLite stores; reject a spoofed sender,
        # then deliver the real recipient's reply, verify A continues in the same session, and
        # prove a second copy of that reply changes nothing.
        app, provider2 = build_app()
        assert app.task_store is not None
        try:
            spoofed_reply = await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-a-spoof",
                sender="intruder@example.test",
                in_reply_to="msg-1",
                body="Spoofed answer.",
                max_wait_seconds=60.0,
            )
            assert spoofed_reply.created is True and spoofed_reply.task is not None
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-2",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            spoofed_task = await app.task_store.load_task(spoofed_reply.task.id)
            assert spoofed_task is not None and spoofed_task.status is TaskStatus.COMPLETED
            assert spoofed_task.result == {
                "session_id": "review-item-a",
                "status": "unexpected_sender",
            }
            assert len(provider2.requests) == 0
            still_waiting = await app.session_store.load("review-item-a")
            assert still_waiting is not None and still_waiting.status is SessionStatus.INTERRUPTED

            # Real recipient replies (mixed case + surrounding whitespace still matches).
            first_reply = await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-a-1",
                sender="  Finance@Example.Test ",
                in_reply_to="msg-1",
                body="Cost center 42.",
                max_wait_seconds=60.0,
            )
            assert first_reply.created is True and first_reply.task is not None

            # One worker runs email-reply (queues answer-question), then answer-question.
            handled = await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-2",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=2,
                ),
                timeout=30,
            )
            assert handled == 2

            reply_task = await app.task_store.load_task(first_reply.task.id)
            assert reply_task is not None and reply_task.status is TaskStatus.COMPLETED
            answer_tasks = await app.task_store.list_tasks(TaskQuery(type="answer-question"))
            assert len(answer_tasks) == 1
            assert reply_task.result == {
                "session_id": "review-item-a",
                "status": "queued_answer",
                "answer_task_id": answer_tasks[0].id,
            }
            assert answer_tasks[0].status is TaskStatus.COMPLETED
            assert answer_tasks[0].result == {
                "session_id": "review-item-a",
                "answer": "Resolved with: Cost center 42.",
            }

            # Item A continued and completed in the exact same session.
            session_a = await app.session_store.load("review-item-a")
            assert session_a is not None and session_a.status is SessionStatus.COMPLETED
            assert session_a.execution_deadline is not None
            assert session_a.execution_deadline.source == "active_time_limit"
            sessions_for_a = await app.session_store.list_sessions(
                SessionQuery(labels={"item": "item-a"})
            )
            assert sorted(s.id for s in sessions_for_a.sessions) == sorted(
                ["review-item-a", send_a_id]
            )
            events_a_after_first = await app.session_store.load_events("review-item-a")
            assert RunOutcome.from_events(events_a_after_first).final_text == (
                "Resolved with: Cost center 42."
            )
            requests_after_first = len(provider2.requests)
            assert requests_after_first == 1

            # Duplicate copy with the same mail_id: create_task_once creates nothing.
            duplicate_same_id = await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-a-1",
                sender="finance@example.test",
                in_reply_to="msg-1",
                body="Cost center 42.",
                max_wait_seconds=60.0,
            )
            assert duplicate_same_id.created is False
            assert duplicate_same_id.task is not None
            assert duplicate_same_id.task.id == first_reply.task.id

            # Second email with a new mail_id replying to the already-answered question:
            # handler sees input_id no longer waits and changes nothing.
            duplicate_new_id = await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-a-2",
                sender="finance@example.test",
                in_reply_to="msg-1",
                body="Cost center 99.",
                max_wait_seconds=60.0,
            )
            assert duplicate_new_id.created is True and duplicate_new_id.task is not None
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-2",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            settled_dup = await app.task_store.load_task(duplicate_new_id.task.id)
            assert settled_dup is not None and settled_dup.status is TaskStatus.COMPLETED
            assert settled_dup.result == {
                "session_id": "review-item-a",
                "status": "already_settled",
            }
            assert len(provider2.requests) == requests_after_first
            assert len(await app.session_store.load_events("review-item-a")) == len(
                events_a_after_first
            )

            # Phase 3: Item C uses an unapproved recipient so send_question waits for approval.
            task_c = await app.create_task(
                TaskCreate(
                    type="review-item",
                    restartable=True,
                    input={
                        "item_id": "item-c",
                        "prompt": "Review Item C.",
                        "to": "outside@example.test",
                    },
                )
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-2",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            done_c = await app.task_store.load_task(task_c.id)
            assert done_c is not None and done_c.status is TaskStatus.COMPLETED
            assert done_c.result == {"paused_session": "review-item-c"}

            pending_c = await app.session_store.query_pending_actions(
                PendingActionQuery(session_id="review-item-c", kind=PendingActionKind.USER_INPUT)
            )
            [question_c] = pending_c.actions
            assert question_c.input_id is not None
            send_c_id = f"ask-review-item-c-{question_c.input_id}"
            proposal_c = await app.read_tool_call_proposal(send_c_id)
            assert proposal_c is not None
            assert proposal_c.status is ToolCallProposalStatus.PENDING_APPROVAL
            assert len(mail.sent) == 1
        finally:
            await app.aclose()

        # Phase 4: Rebuild the app again. A reply arrives before item C's send has stored a
        # message id -> TaskDeferred; then a person approves the send (no watcher, no "sent"
        # column); then the deferred reply discovers msg-2 via read_tool_call_proposal and
        # answers item C in the same session.
        app, _provider3 = build_app()
        assert app.task_store is not None
        try:
            early_reply_c = await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-c-1",
                sender="outside@example.test",
                in_reply_to="msg-2",
                body="Tax ID 99-123.",
                max_wait_seconds=60.0,
            )
            assert early_reply_c.created is True and early_reply_c.task is not None

            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-3",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            deferred = await app.task_store.load_task(early_reply_c.task.id)
            assert deferred is not None
            assert deferred.status is TaskStatus.PENDING
            assert deferred.restart_count == 0
            assert deferred.available_at is not None

            # Approve the paused send_question proposal.
            approver = HumanReviewContext(recipient="ops-lead", purpose="approvals")
            approval_view = await app.inspect_human_review(send_c_id, context=approver)
            assert approval_view.kind == "tool_approval"
            assert approval_view.status == "permitted"
            assert approval_view.reference is not None
            assert approval_view.interaction_id is not None
            assert approval_view.tool_round_id is not None
            assert approval_view.tool_call_id is not None
            async with contextlib.aclosing(
                app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id=send_c_id,
                        approval_id=approval_view.interaction_id,
                        tool_round_id=approval_view.tool_round_id,
                        tool_call_id=approval_view.tool_call_id,
                        decision=ToolApprovalDecision.APPROVE,
                        review_reference=approval_view.reference,
                    )
                )
            ) as stream:
                async for _ in stream:
                    pass

            assert len(mail.sent) == 2
            assert mail.sent[1]["id"] == "msg-2"
            assert mail.sent[1]["to"] == "outside@example.test"
            assert mail.sent[1]["body"] == "Confirm vendor tax id?"
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                stored_mid = conn.execute(
                    "SELECT message_id FROM email_questions WHERE send_session_id = ?",
                    (send_c_id,),
                ).fetchone()
            assert stored_mid == (None,)

            await asyncio.sleep(0.08)
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-3",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=2,
                ),
                timeout=30,
            )
            settled_c = await app.task_store.load_task(early_reply_c.task.id)
            assert settled_c is not None and settled_c.status is TaskStatus.COMPLETED
            assert settled_c.result is not None
            assert settled_c.result["session_id"] == "review-item-c"
            assert settled_c.result["status"] == "queued_answer"
            assert isinstance(settled_c.result["answer_task_id"], str)

            session_c = await app.session_store.load("review-item-c")
            assert session_c is not None and session_c.status is SessionStatus.COMPLETED
            events_c = await app.session_store.load_events("review-item-c")
            assert RunOutcome.from_events(events_c).final_text == "Resolved with: Tax ID 99-123."

            # Each question was mailed exactly once across all restarts, approvals, and replies.
            assert [m["id"] for m in mail.sent] == ["msg-1", "msg-2"]
            assert [m["body"] for m in mail.sent] == [
                "Which cost center?",
                "Confirm vendor tax id?",
            ]
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_email_reply_handles_follow_up_question_and_continuation_failure(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _section, ns = _extract_guide_namespace(capsys)
    db_path = tmp_path / "questions.db"
    ns["init_question_db"](db_path)

    mail = _FakeMailService()
    build_app = _make_app_builder(
        ns,
        sessions_db=tmp_path / "sessions.db",
        tasks_db=tmp_path / "tasks.db",
        mail=mail,
        approved_addresses={
            "item-d": "finance@example.test",
            "item-e": "finance@example.test",
        },
    )
    handler = ns["make_email_review_handler"](db_path, item_limit_s=600.0, defer_seconds=0.05)

    async def scenario() -> None:
        app, _provider = build_app()
        assert app.task_store is not None
        try:
            # Item D asks a first question, then asks a second follow-up question after Reply 1.
            await app.create_task(
                TaskCreate(
                    type="review-item",
                    restartable=True,
                    input={
                        "item_id": "item-d",
                        "prompt": "Review Item D.",
                        "to": "finance@example.test",
                    },
                )
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            assert [m["id"] for m in mail.sent] == ["msg-1"]
            assert mail.sent[0]["body"] == "Which cost center?"

            # Reply 1 uses a short matching window; handing off to answer-question avoids binding
            # that window onto the review session so Reply 2 still succeeds later.
            await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-d-1",
                sender="finance@example.test",
                in_reply_to="msg-1",
                body="Cost center 42.",
                max_wait_seconds=60.0,
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=2,
                ),
                timeout=30,
            )
            # Resumed model asked a follow-up question, which was recorded and mailed once.
            assert [m["id"] for m in mail.sent] == ["msg-1", "msg-2"]
            assert mail.sent[1]["body"] == "Which project code?"
            session_d = await app.session_store.load("review-item-d")
            assert session_d is not None and session_d.status is SessionStatus.INTERRUPTED
            assert "cayu:task_event_deadline" not in session_d.metadata

            await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-d-2",
                sender="finance@example.test",
                in_reply_to="msg-2",
                body="Project 7.",
                max_wait_seconds=60.0,
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=2,
                ),
                timeout=30,
            )
            session_d = await app.session_store.load("review-item-d")
            assert session_d is not None and session_d.status is SessionStatus.COMPLETED
            events_d = await app.session_store.load_events("review-item-d")
            assert RunOutcome.from_events(events_d).final_text == (
                "Resolved with: Cost center 42., Project 7."
            )

            # Item E fails during the resumed turn: answer-question fails visibly (never "answered").
            await app.create_task(
                TaskCreate(
                    type="review-item",
                    restartable=True,
                    input={
                        "item_id": "item-e",
                        "prompt": "Review Item E.",
                        "to": "finance@example.test",
                    },
                )
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            assert [m["id"] for m in mail.sent] == ["msg-1", "msg-2", "msg-3"]
            await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-e-1",
                sender="finance@example.test",
                in_reply_to="msg-3",
                body="Account 5.",
                max_wait_seconds=60.0,
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=2,
                ),
                timeout=30,
            )
            answer_tasks = await app.task_store.list_tasks(TaskQuery(type="answer-question"))
            failed_e = [t for t in answer_tasks if t.input["session_id"] == "review-item-e"]
            assert len(failed_e) == 1
            assert failed_e[0].status is TaskStatus.FAILED
            assert failed_e[0].error is not None
            assert "model backend failed" in str(failed_e[0].error)
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_email_reply_enforces_shared_active_time_limit_including_send_session(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _section, ns = _extract_guide_namespace(capsys)
    db_path = tmp_path / "questions.db"
    ns["init_question_db"](db_path)

    # The send session sleeps 0.4s so its active time pushes the combined review + send time
    # strictly above the review session's own active time, independent of machine load.
    mail = _FakeMailService(send_delay_s=0.4)
    build_app = _make_app_builder(
        ns,
        sessions_db=tmp_path / "sessions.db",
        tasks_db=tmp_path / "tasks.db",
        mail=mail,
        approved_addresses={"item-f": "finance@example.test"},
    )

    async def scenario() -> None:
        app, provider = build_app()
        assert app.task_store is not None
        try:
            initial_handler = ns["make_email_review_handler"](
                db_path, item_limit_s=60.0, defer_seconds=0.05
            )
            await app.create_task(
                TaskCreate(
                    type="review-item",
                    restartable=True,
                    input={
                        "item_id": "item-f",
                        "prompt": "Review Item F.",
                        "to": "finance@example.test",
                    },
                )
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    initial_handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            assert len(mail.sent) == 1
            [question_f] = (
                await app.session_store.query_pending_actions(
                    PendingActionQuery(
                        session_id="review-item-f", kind=PendingActionKind.USER_INPUT
                    )
                )
            ).actions
            assert question_f.input_id is not None
            send_f_id = f"ask-review-item-f-{question_f.input_id}"
            combined_active = await active_seconds(
                app.session_store, SessionQuery(labels={"item": "item-f"})
            )
            review_events = await app.session_store.load_events("review-item-f")
            review_active = max(
                (
                    float(e.payload["active_duration_ms"]) / 1000.0
                    for e in review_events
                    if "active_duration_ms" in e.payload
                ),
                default=0.0,
            )
            send_events = await app.session_store.load_events(send_f_id)
            send_active = max(
                (
                    float(e.payload["active_duration_ms"]) / 1000.0
                    for e in send_events
                    if "active_duration_ms" in e.payload
                ),
                default=0.0,
            )
            assert send_active >= 0.35
            assert combined_active >= review_active + send_active - 0.05

            # Choose a shared limit strictly above the review session's own time, but below
            # review + send combined: resuming MUST see the shared budget as exhausted.
            shared_limit_s = review_active + send_active * 0.5
            assert review_active < shared_limit_s < combined_active

            calls_before_reply = len(provider.requests)
            tight_handler = ns["make_email_review_handler"](
                db_path, item_limit_s=shared_limit_s, defer_seconds=0.05
            )
            await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-f-1",
                sender="finance@example.test",
                in_reply_to="msg-1",
                body="Cost center 42.",
                max_wait_seconds=60.0,
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    tight_handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=2,
                ),
                timeout=30,
            )
            answer_tasks = await app.task_store.list_tasks(TaskQuery(type="answer-question"))
            assert len(answer_tasks) == 1
            assert answer_tasks[0].status is TaskStatus.COMPLETED
            assert answer_tasks[0].result == {
                "session_id": "review-item-f",
                "status": "time_limit_exceeded",
            }
            # Budget exhausted across review + send sessions: no resumed model call ran.
            assert len(provider.requests) == calls_before_reply
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_email_reply_rejects_blank_body_without_blocking_and_surfaces_failed_answer_task(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _section, ns = _extract_guide_namespace(capsys)
    db_path = tmp_path / "questions.db"
    ns["init_question_db"](db_path)

    mail = _FakeMailService()
    build_app = _make_app_builder(
        ns,
        sessions_db=tmp_path / "sessions.db",
        tasks_db=tmp_path / "tasks.db",
        mail=mail,
        approved_addresses={
            "item-a": "finance@example.test",
            "item-c": "finance@example.test",
        },
    )
    handler = ns["make_email_review_handler"](db_path, item_limit_s=600.0, defer_seconds=0.05)

    async def scenario() -> None:
        app, _provider = build_app()
        assert app.task_store is not None
        try:
            # 1. Blank/whitespace reply does not reserve `answer:{session_id}:{input_id}`, so a
            #    corrected non-empty reply still answers the waiting question.
            await app.create_task(
                TaskCreate(
                    type="review-item",
                    restartable=True,
                    input={
                        "item_id": "item-a",
                        "prompt": "Review Item A.",
                        "to": "finance@example.test",
                    },
                )
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            assert [m["id"] for m in mail.sent] == ["msg-1"]

            blank_reply = await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-a-blank",
                sender="finance@example.test",
                in_reply_to="msg-1",
                body="   \n\t ",
                max_wait_seconds=60.0,
            )
            assert blank_reply.created is True and blank_reply.task is not None
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            blank_done = await app.task_store.load_task(blank_reply.task.id)
            assert blank_done is not None and blank_done.status is TaskStatus.COMPLETED
            assert blank_done.result == {"session_id": "review-item-a", "status": "invalid_reply"}
            assert await app.task_store.list_tasks(TaskQuery(type="answer-question")) == []
            session_a = await app.session_store.load("review-item-a")
            assert session_a is not None and session_a.status is SessionStatus.INTERRUPTED

            corrected_reply = await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-a-corrected",
                sender="finance@example.test",
                in_reply_to="msg-1",
                body="Cost center 42.",
                max_wait_seconds=60.0,
            )
            assert corrected_reply.created is True and corrected_reply.task is not None
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=2,
                ),
                timeout=30,
            )
            session_a = await app.session_store.load("review-item-a")
            assert session_a is not None and session_a.status is SessionStatus.COMPLETED
            events_a = await app.session_store.load_events("review-item-a")
            assert RunOutcome.from_events(events_a).final_text == "Resolved with: Cost center 42."

            # 2. If an `answer-question` task fails before settling the question, a later reply
            #    must surface `answer_task_failed` instead of falsely reporting `queued_answer`.
            await app.create_task(
                TaskCreate(
                    type="review-item",
                    restartable=True,
                    input={
                        "item_id": "item-c",
                        "prompt": "Review Item C.",
                        "to": "finance@example.test",
                    },
                )
            )
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            assert [m["id"] for m in mail.sent] == ["msg-1", "msg-2"]

            first_c_reply = await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-c-first",
                sender="finance@example.test",
                in_reply_to="msg-2",
                body="Tax ID 99-123.",
                max_wait_seconds=60.0,
            )
            assert first_c_reply.created is True and first_c_reply.task is not None
            # Run only email-reply so answer-question is queued next.
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            queued_c_done = await app.task_store.load_task(first_c_reply.task.id)
            assert queued_c_done is not None and queued_c_done.result is not None
            assert queued_c_done.result["status"] == "queued_answer"
            failed_answer_id = queued_c_done.result["answer_task_id"]

            # Fail answer-question before resolve_user_input runs so the question still waits.
            real_inspect = app.inspect_human_review

            async def fail_inspect(session_id: str, *, context: HumanReviewContext) -> Any:
                raise RuntimeError("review service unavailable")

            app.inspect_human_review = fail_inspect  # type: ignore[method-assign]
            try:
                await asyncio.wait_for(
                    run_task_worker(
                        app,
                        app.task_store,
                        handler,
                        worker_id="worker-1",
                        query=_WORKER_QUERY,
                        concurrency=1,
                        max_tasks=1,
                    ),
                    timeout=30,
                )
            finally:
                app.inspect_human_review = real_inspect  # type: ignore[method-assign]

            failed_answer = await app.task_store.load_task(failed_answer_id)
            assert failed_answer is not None and failed_answer.status is TaskStatus.FAILED
            pending_c = await app.session_store.query_pending_actions(
                PendingActionQuery(session_id="review-item-c", kind=PendingActionKind.USER_INPUT)
            )
            assert len(pending_c.actions) == 1

            # Subsequent valid reply sees the exhausted failed answer task and reports it clearly.
            second_c_reply = await ns["enqueue_email_reply"](
                app,
                mail_id="mail-reply-c-second",
                sender="finance@example.test",
                in_reply_to="msg-2",
                body="Tax ID 99-123 (resend).",
                max_wait_seconds=60.0,
            )
            assert second_c_reply.created is True and second_c_reply.task is not None
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handler,
                    worker_id="worker-1",
                    query=_WORKER_QUERY,
                    concurrency=1,
                    max_tasks=1,
                ),
                timeout=30,
            )
            second_c_done = await app.task_store.load_task(second_c_reply.task.id)
            assert second_c_done is not None and second_c_done.status is TaskStatus.COMPLETED
            assert second_c_done.result == {
                "session_id": "review-item-c",
                "status": "answer_task_failed",
                "answer_task_id": failed_answer_id,
            }
        finally:
            await app.aclose()

    asyncio.run(scenario())
