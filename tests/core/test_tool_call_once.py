"""``CayuApp.run_tool_call_once``: one effect from application code, however often asked for."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

import cayu
from cayu import AgentSpec, CayuApp
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest, ToolCallProposalStatus
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconcilerSpec,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
)
from cayu.sessions import (
    InterruptSessionRequest,
    RunOnceMismatch,
    SessionExecutionInProgress,
)
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec

ARGS = {"to": "a@example.test"}


class SendMail(Tool):
    spec = ToolSpec(
        name="send_mail",
        description="Send one email.",
        input_schema={"type": "object", "properties": {"to": {"type": "string"}}},
        effect=ToolEffect.IDEMPOTENT,
        max_terminal_payload_bytes=4096,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:once:send-mail", behavior_version="1", implementation_version="1"
        ),
    )

    def __init__(self, *, fails: bool = False) -> None:
        self.calls = 0
        self.fails = fails
        self.entered = asyncio.Event()
        self.go = asyncio.Event()
        self.go.set()

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.calls += 1
        self.entered.set()
        await self.go.wait()
        if self.fails:
            raise RuntimeError("mailbox refused")
        return ToolResult(content="Sent.", structured={"message_id": f"msg-{self.calls}"})


def _app(tool: Tool, store=None, clock=None, **fields) -> CayuApp:
    # No model provider is registered: no step of this calls one.
    app = CayuApp(session_store=store, clock=clock, enable_logging=False)
    app.register_agent(AgentSpec(name="mailer", model="unused"), tools=[tool], **fields)
    return app


def _once(app: CayuApp, session_id: str = "mail-1", arguments=ARGS, **fields):
    return app.run_tool_call_once("mailer", "send_mail", arguments, session_id=session_id, **fields)


def _process(folder: Path, effect: str, dies_at: str = "never") -> dict | None:
    """Ask in a process of its own; None when it died at the chosen point."""

    done = subprocess.run(
        [sys.executable, "-m", "tests.core._tool_call_once_process", folder, effect, dies_at],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if dies_at not in {"never", "swept"}:
        assert done.returncode == 9, done.stderr
        return None
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def test_a_repeat_reads_the_first_result_back() -> None:
    async def scenario():
        tool = SendMail()
        app = _app(tool)
        first = await _once(app)
        epoch = (await app.session_store.load("mail-1")).run_epoch
        again = await _once(app)
        other = await _once(app, "mail-2")
        assert (await app.session_store.load("mail-1")).run_epoch == epoch  # nothing ran
        return tool.calls, first, again, other

    calls, first, again, other = asyncio.run(scenario())
    assert calls == 2
    assert first.status is again.status is ToolCallProposalStatus.COMPLETED
    assert first.result == again.result and first.result.structured == {"message_id": "msg-1"}
    assert other.result.structured == {"message_id": "msg-2"}


def test_the_guides_example_sends_once_and_returns_the_message_id(tmp_path: Path) -> None:
    guide = Path(cayu.__file__).parent / "guides" / "lost-worker.md"
    [example] = [
        block
        for block in re.findall(r"```python\n(.*?)```", guide.read_text("utf-8"), re.DOTALL)
        if "run_tool_call_once" in block
    ]
    names: dict = {}
    exec(compile(example, "lost-worker", "exec"), names)

    class FakeMailService:
        def __init__(self) -> None:
            self.sent: list[dict[str, str]] = []
            self._by_key: dict[str, str] = {}

        async def send(self, *, to: str, body: str, idempotency_key: str | None) -> str:
            assert idempotency_key
            if idempotency_key in self._by_key:
                return self._by_key[idempotency_key]
            message_id = f"msg-{len(self.sent) + 1}"
            self._by_key[idempotency_key] = message_id
            self.sent.append({"id": message_id, "to": to, "body": body, "key": idempotency_key})
            return message_id

    items_db = tmp_path / "items.db"
    with contextlib.closing(sqlite3.connect(items_db)) as conn, conn:
        conn.execute("CREATE TABLE items (id TEXT PRIMARY KEY, approved_to TEXT NOT NULL)")
        conn.executemany(
            "INSERT INTO items (id, approved_to) VALUES (?, ?)",
            [("7", "finance@example.test"), ("8", "finance@example.test")],
        )

    async def approved_address(item_id: str) -> str | None:
        def _lookup() -> str | None:
            with contextlib.closing(sqlite3.connect(items_db)) as db:
                row = db.execute(
                    "SELECT approved_to FROM items WHERE id = ?", (item_id,)
                ).fetchone()
            return None if row is None else row[0]

        return await asyncio.to_thread(_lookup)

    mail = FakeMailService()
    sessions_db = tmp_path / "sessions.db"

    def build_app() -> CayuApp:
        tool = names["SendQuestion"](mail)
        policy = names["ApprovedRecipientPolicy"](approved_address)
        assert tool.execution_profile_identity is not None
        assert policy.execution_profile_identity is not None
        app = CayuApp(session_store=SQLiteSessionStore(sessions_db), enable_logging=False)
        app.register_agent(
            AgentSpec(name="reviewer", model="unused"),
            tools=[tool],
            tool_policy=policy,
        )
        return app

    async def scenario() -> None:
        approved_item = {"id": "7", "to": "finance@example.test", "body": "Which project?"}
        unapproved_item = {"id": "8", "to": "other@example.test", "body": "Which project?"}

        app = build_app()
        try:
            first_id = await names["send_question"](app, approved_item)
            assert first_id == "msg-1"
            assert len(mail.sent) == 1
            assert mail.sent[0]["to"] == "finance@example.test"

            assert await names["send_question"](app, unapproved_item) is None
            waiting = await app.read_tool_call_proposal("question-8")
            assert waiting is not None
            assert waiting.status is ToolCallProposalStatus.PENDING_APPROVAL
            assert len(mail.sent) == 1
        finally:
            await app.aclose()

        rebuilt = build_app()
        try:
            again_id = await names["send_question"](rebuilt, approved_item)
            assert again_id == "msg-1"
            assert len(mail.sent) == 1

            model_session = await rebuilt.run_tool_call_once(
                "reviewer",
                "send_question",
                {"to": "finance@example.test", "body": "Which project?"},
                session_id="review-7",
            )
            assert model_session.status is ToolCallProposalStatus.PENDING_APPROVAL
            assert len(mail.sent) == 1
        finally:
            await rebuilt.aclose()

    asyncio.run(scenario())


def test_a_failed_call_is_not_tried_again() -> None:
    async def scenario():
        tool = SendMail(fails=True)
        app = _app(tool)
        return [(await _once(app)).status for _ in range(2)], tool.calls

    assert asyncio.run(scenario()) == ([ToolCallProposalStatus.FAILED] * 2, 1)


def test_a_waiting_call_stays_one_approval_and_runs_once_approved() -> None:
    async def scenario():
        tool = SendMail()
        app = _app(tool, tool_policy=AlwaysRequireApprovalToolPolicy(tools=["send_mail"]))
        waiting = [await _once(app) for _ in range(2)]
        assert waiting[0].approval_id == waiting[1].approval_id and tool.calls == 0
        async for _ in app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id="mail-1",
                approval_id=waiting[0].approval_id,
                tool_round_id=waiting[0].tool_round_id,
                tool_call_id=waiting[0].tool_call_id,
                decision=ToolApprovalDecision.APPROVE,
            )
        ):
            pass
        return waiting, await _once(app), tool.calls

    waiting, done, calls = asyncio.run(scenario())
    assert {outcome.status for outcome in waiting} == {ToolCallProposalStatus.PENDING_APPROVAL}
    assert done.status is ToolCallProposalStatus.COMPLETED and calls == 1


@pytest.mark.parametrize("durable", [False, True])
def test_two_callers_at_once_run_it_once(durable: bool, tmp_path: Path) -> None:
    async def scenario():
        tool = SendMail()
        tool.go.clear()
        app = _app(tool, SQLiteSessionStore(tmp_path / "s.db") if durable else None)
        callers = [asyncio.create_task(_once(app)) for _ in range(3)]
        await tool.entered.wait()
        with pytest.raises(SessionExecutionInProgress):
            await _once(app)
        tool.go.set()
        results = await asyncio.gather(*callers, return_exceptions=True)
        done = await _once(app)
        await app.aclose()
        return results, done, tool.calls

    results, done, calls = asyncio.run(scenario())
    assert calls == 1 and done.status is ToolCallProposalStatus.COMPLETED
    for result in results:
        assert isinstance(result, SessionExecutionInProgress) or result.result == done.result
    assert any(not isinstance(result, Exception) for result in results)


def test_a_call_someone_stopped_stays_stopped() -> None:
    async def scenario():
        tool = SendMail()
        tool.go.clear()
        app = _app(tool)
        running = asyncio.create_task(_once(app))
        await tool.entered.wait()
        async for _ in app.interrupt_session(
            InterruptSessionRequest(session_id="mail-1", reason="Stop.")
        ):
            pass
        await asyncio.gather(running, return_exceptions=True)
        tool.go.set()
        epoch = (await app.session_store.load("mail-1")).run_epoch
        outcome = await _once(app)
        assert (await app.session_store.load("mail-1")).run_epoch == epoch
        return outcome.status, tool.calls

    status, calls = asyncio.run(scenario())
    assert status is not ToolCallProposalStatus.COMPLETED and calls == 1


def test_an_unknown_outcome_the_tools_reconciler_settled_is_read_back() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)

    class Lookup:
        async def reconcile(self, *, context, receipt):
            return ToolEffectReconciliationResult(
                outcome="completed",
                observation="sent",
                receipt=ToolEffectReceipt(
                    receipt_id="receipt-1",
                    receipt_schema="mail",
                    receipt_schema_version=1,
                    tool_call_id=context.tool_call_id,
                    tool_name=context.tool_name,
                    idempotency_key=context.idempotency_key,
                    outcome="completed",
                    message="Found it.",
                    source="reconciler",
                    observed_at=now,
                ),
            )

    class ExternalMail(SendMail):
        spec = SendMail.spec.model_copy(update={"effect": ToolEffect.EXTERNAL})

    async def scenario():
        tool = ExternalMail()
        tool.go.clear()
        registration = ToolEffectReconciliationRegistration(
            reconciler=Lookup(),
            spec=ToolEffectReconcilerSpec(
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="tests:once:lookup", behavior_version="1", implementation_version="1"
                ),
                receipt_schema="mail",
                receipt_schema_version=1,
                supports_lookup=True,
                result_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
        )
        app = _app(
            tool,
            clock=lambda: now,
            tool_effect_reconcilers={"send_mail": registration},
        )
        running = asyncio.create_task(_once(app))
        await tool.entered.wait()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        unknown = await _once(app)
        target = await app.inspect_tool_effect(
            "mail-1", tool_round_id=unknown.tool_round_id, tool_call_id=unknown.tool_call_id
        )
        request = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
        async for _ in app.reconcile_tool_effect(request):
            pass
        return unknown.status, (await _once(app)).status, tool.calls

    assert asyncio.run(scenario()) == (
        ToolCallProposalStatus.UNSETTLED,
        ToolCallProposalStatus.COMPLETED,
        1,
    )


def test_a_session_id_holds_one_call() -> None:
    async def scenario():
        tool = SendMail()
        app = _app(tool)
        app.register_agent(AgentSpec(name="other", model="unused"), tools=[SendMail()])
        await _once(app)
        for agent, arguments in (("mailer", {"to": "b@example.test"}), ("other", ARGS)):
            with pytest.raises(RunOnceMismatch) as refused:
                await app.run_tool_call_once(agent, "send_mail", arguments, session_id="mail-1")
            assert refused.value.field == "tool_call"
        with pytest.raises(ValueError, match="task_id"):
            await _once(app, "mail-2", task_id="task-1")
        with pytest.raises(ValueError, match="session_id"):
            await _once(app, " ")
        with pytest.raises(KeyError):
            await app.run_tool_call_once("nobody", "send_mail", ARGS, session_id="mail-3")
        return tool.calls

    assert asyncio.run(scenario()) == 1


def test_a_repeatable_call_that_died_after_its_effect_finishes_with_the_same_key(tmp_path) -> None:
    assert _process(tmp_path, "idempotent", "effect") is None
    done = _process(tmp_path, "idempotent")
    assert done["status"] == "completed" and done["message_id"] == "msg-1"
    assert done["session"] == "completed" and (done["requests"], done["keys"]) == (2, 1)
    assert _process(tmp_path, "idempotent") == done


def test_an_external_call_that_died_is_never_sent_again(tmp_path) -> None:
    assert _process(tmp_path, "external", "effect") is None
    unknown = _process(tmp_path, "external")
    assert unknown["status"] == "unsettled" and unknown["session"] == "interrupted"
    assert unknown["requests"] == 1
    assert _process(tmp_path, "external") == unknown  # nor does asking again add a run


@pytest.mark.parametrize("dies_at", ["setup", "first_step"])
@pytest.mark.parametrize("effect", ["idempotent", "external"])
def test_a_process_that_died_before_raising_the_call_leaves_it_to_the_next(
    effect, dies_at, tmp_path
):
    assert _process(tmp_path, effect, dies_at) is None
    done = _process(tmp_path, effect)
    assert done["status"] == "completed" and done["requests"] == 1


def test_a_result_saved_before_the_process_died_is_kept(tmp_path) -> None:
    assert _process(tmp_path, "external", "result") is None
    done = _process(tmp_path, "external")
    assert done["status"] == "completed" and done["message_id"] == "msg-1"
    assert done["session"] == "completed" and done["requests"] == 1


def _expire_the_takeovers_claim(folder: Path) -> None:
    """Stand in for the minutes until the claim of a takeover that died runs out."""

    with sqlite3.connect(folder / "sessions.db") as db:
        [stored] = db.execute("SELECT state_json FROM cayu_checkpoints").fetchone()
        checkpoint = json.loads(stored)
        checkpoint["incomplete_session_recovery_claim"].update(
            claimed_at="2026-01-01T00:00:00+00:00",
            renewed_at="2026-01-01T00:00:00+00:00",
            claim_expires_at="2026-01-01T00:05:00+00:00",
        )
        db.execute("UPDATE cayu_checkpoints SET state_json = ?", (json.dumps(checkpoint),))
    db.close()


@pytest.mark.parametrize("dies_at", ["interrupting", "unreleased", "takeover"])
def test_a_process_that_died_taking_over_leaves_it_to_the_next(dies_at, tmp_path) -> None:
    assert _process(tmp_path, "idempotent", "effect") is None
    assert _process(tmp_path, "idempotent", dies_at) is None
    if dies_at == "interrupting":
        with pytest.raises(AssertionError, match="SessionExecutionInProgress"):
            _process(tmp_path, "idempotent")
        _expire_the_takeovers_claim(tmp_path)
    done = _process(tmp_path, "idempotent")
    assert done["status"] == "completed" and (done["requests"], done["keys"]) == (2, 1)


@pytest.mark.parametrize(
    ("effect", "dies_at", "status"),
    [("external", "setup", "completed"), ("external", "effect", "unsettled")],
)
def test_ordinary_recovery_may_reach_the_call_first(effect, dies_at, status, tmp_path) -> None:
    assert _process(tmp_path, effect, dies_at) is None
    found = _process(tmp_path, effect, "swept")
    assert (found["status"], found["requests"]) == (status, 1)
    assert _process(tmp_path, effect) == found


def test_a_saved_result_is_read_back_when_its_session_cannot_continue(
    tmp_path, monkeypatch
) -> None:
    assert _process(tmp_path, "external", "result") is None

    async def scenario():
        app = _app(SendMail(), SQLiteSessionStore(tmp_path / "sessions.db"))

        async def refuse(request):
            raise ExecutionDeadlineExceeded(ExecutionDeadline(), "resume")
            yield

        monkeypatch.setattr(app, "resume", refuse)
        saved = await _once(app)
        await app.aclose()
        return saved

    saved = asyncio.run(scenario())
    assert saved.status is ToolCallProposalStatus.COMPLETED
    assert saved.result.structured == {"message_id": "msg-1"}


def test_a_refusal_to_continue_an_unsettled_call_is_raised(tmp_path, monkeypatch) -> None:
    assert _process(tmp_path, "idempotent", "effect") is None

    async def scenario():
        app = _app(SendMail(), SQLiteSessionStore(tmp_path / "sessions.db"))

        async def refuse(request):
            raise ExecutionDeadlineExceeded(ExecutionDeadline(), "resume")
            yield

        monkeypatch.setattr(app, "resume", refuse)
        try:
            await _once(app)
        finally:
            await app.aclose()

    with pytest.raises(ExecutionDeadlineExceeded):
        asyncio.run(scenario())


def test_a_process_that_died_while_policy_decided_leaves_a_person_to_decide(tmp_path) -> None:
    assert _process(tmp_path, "external", "policy") is None
    waiting = _process(tmp_path, "external")
    assert waiting["status"] == "pending_approval" and waiting["requests"] == 0
    assert _process(tmp_path, "external") == waiting
