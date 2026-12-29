"""One process of ``test_approved_tool_call_replay``: run one step and maybe die via ``os._exit``."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.approvals import (
    ResolutionActor,
    ToolApprovalDecision,
    ToolApprovalFinishRefused,
    ToolApprovalRequest,
)
from cayu.budgets.run_limits import RunLimits
from cayu.events import EventType
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime._durable_tool_round import DurableToolRound
from cayu.runtime._tool_call_proposals import ToolCallProposalProvider
from cayu.runtime._tool_round_continuation import ToolRoundContinuation
from cayu.sessions import IncompleteSessionRecoveryRequest, SessionStatus
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tools import AlwaysRequireApprovalToolPolicy, ToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult

BASE_TIME = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


def _load_config() -> dict[str, Any]:
    return json.loads(Path(sys.argv[1]).read_text("utf-8"))


def _mailbox_record(
    mailbox_path: Path,
    key: str,
    args: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> str:
    """Append one request to the idempotent mailbox and return the message id for ``key``."""

    entries: list[dict[str, Any]] = []
    if mailbox_path.exists():
        entries = [
            json.loads(line) for line in mailbox_path.read_text("utf-8").splitlines() if line
        ]
    existing = next((entry["message_id"] for entry in entries if entry["key"] == key), None)
    if existing is None:
        unique_ids = {entry["message_id"] for entry in entries}
        message_id = f"msg-{len(unique_ids) + 1}"
    else:
        message_id = existing
    with mailbox_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "key": key,
                    "args": args,
                    "metadata": dict(metadata or {}),
                    "message_id": message_id,
                }
            )
            + "\n"
        )
    return message_id


class _FakeModelProvider(ModelProvider):
    """Emits one ``send_mail`` call on step 1, then finishes after its tool result."""

    name = "fake-approved-replay"
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:approved-replay:fake-provider",
        behavior_version="1",
        implementation_version="1",
    )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        has_result = any(
            part.type == "tool_result" for message in request.messages for part in message.content
        )
        if not has_result:
            yield ModelStreamEvent.tool_call(
                name="send_mail",
                arguments={"to": "a@example.test"},
                id="call-model-1",
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("Done sending mail.")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _SwitchablePolicy(ToolPolicy):
    """Policy with a stable execution profile whose decision can switch to DENY on restart."""

    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:approved-replay:switchable",
        behavior_version="1",
        implementation_version="1",
    )

    def __init__(
        self,
        *,
        deny: bool,
        replay_after_worker_loss: bool,
        expires_in_seconds: float | None = None,
        vip_expires_in_seconds: float | None = None,
    ) -> None:
        self._deny = deny
        self._replay = replay_after_worker_loss
        self._expires = expires_in_seconds
        self._vip_expires = vip_expires_in_seconds

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name != "send_mail":
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        if self._deny:
            return ToolPolicyResult(decision=ToolPolicyDecision.DENY, reason="Denied now.")
        expires = (
            self._vip_expires
            if self._vip_expires is not None and request.arguments.get("to") == "vip@example.test"
            else self._expires
        )
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            reason="Approval required.",
            approval_expires_in_seconds=expires,
            replay_after_worker_loss=self._replay,
        )


def _make_store(config: dict[str, Any]):
    if config["store_kind"] == "sqlite":
        return SQLiteSessionStore(Path(config["store_target"]))
    return PostgresSessionStore(config["store_target"], schema_mode=SchemaMode.CREATE)


def _mailbox_summary(mailbox_path: Path) -> dict[str, Any]:
    if not mailbox_path.exists():
        return {"requests": 0, "messages": 0, "keys": 0, "sent_args": []}
    entries = [json.loads(line) for line in mailbox_path.read_text("utf-8").splitlines() if line]
    return {
        "requests": len(entries),
        "messages": len({entry["message_id"] for entry in entries}),
        "keys": len({entry["key"] for entry in entries}),
        "sent_args": [entry["args"] for entry in entries],
    }


async def main() -> None:
    config = _load_config()
    folder = Path(config["folder"])
    mailbox_path = folder / "mailbox.jsonl"
    dies_at: str = config.get("dies_at", "never")
    effect = ToolEffect(config.get("effect", "idempotent"))
    behavior_version: str = config.get("behavior_version", "1")
    replay_opt_in: bool = config.get("replay_opt_in", True)
    expires_in_seconds: float | None = config.get("expires_in_seconds")
    base_now = datetime.now(UTC) if config.get("use_wall_clock") else BASE_TIME
    now = base_now + timedelta(seconds=float(config.get("now_offset_seconds", 0)))
    session_id: str = config.get("session_id", "approved-mail-1")
    mode: str = config["mode"]

    def die(point: str) -> None:
        if dies_at == point:
            os._exit(9)

    class SendMail(Tool):
        spec = ToolSpec(
            name="send_mail",
            description="Send one email.",
            input_schema={"type": "object", "properties": {"to": {"type": "string"}}},
            effect=effect,
            max_terminal_payload_bytes=4096,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:approved-replay:send-mail",
                behavior_version=behavior_version,
                implementation_version="1",
            ),
        )

        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            die("before_send")
            assert ctx.idempotency_key is not None
            message_id = _mailbox_record(
                mailbox_path, ctx.idempotency_key, dict(args), dict(ctx.metadata)
            )
            die("after_send")
            return ToolResult(content="Sent.", structured={"message_id": message_id})

    if config.get("policy_kind") == "switchable":
        policy: ToolPolicy = _SwitchablePolicy(
            deny=bool(config.get("deny_now", False)),
            replay_after_worker_loss=replay_opt_in,
            expires_in_seconds=expires_in_seconds,
            vip_expires_in_seconds=config.get("vip_expires_in_seconds"),
        )
    else:
        policy = AlwaysRequireApprovalToolPolicy(
            tools=["send_mail"],
            expires_in_seconds=expires_in_seconds,
            replay_after_worker_loss=replay_opt_in,
        )

    store = _make_store(config)
    app = CayuApp(session_store=store, clock=lambda: now, enable_logging=False)
    if mode.startswith("ordinary"):
        app.register_provider(_FakeModelProvider(), default=True)
    app.register_agent(
        AgentSpec(
            name="mailer",
            model="unused",
            provider_name="fake-approved-replay" if mode.startswith("ordinary") else None,
            system_prompt="You send mail.",
        ),
        tools=[SendMail()],
        tool_policy=policy,
    )

    if dies_at == "result":
        orig_stream = ToolCallProposalProvider.stream

        async def dying_stream(self, request):
            if any(part.type == "tool_result" for m in request.messages for part in m.content):
                die("result")
            async for event in orig_stream(self, request):
                yield event

        ToolCallProposalProvider.stream = dying_stream  # type: ignore[method-assign]

    if dies_at == "after_stage":
        orig_for_continuation = DurableToolRound.for_continuation.__func__

        @classmethod
        def deferring_for_continuation(cls, *args, **kwargs):
            kwargs["defer_terminals"] = True
            return orig_for_continuation(cls, *args, **kwargs)

        DurableToolRound.for_continuation = deferring_for_continuation  # type: ignore[method-assign]
        orig_stage = ToolRoundContinuation.stage_terminal

        async def dying_stage(self, *args, **kwargs):
            event = await orig_stage(self, *args, **kwargs)
            die("after_stage")
            return event

        ToolRoundContinuation.stage_terminal = dying_stage  # type: ignore[method-assign]

    if dies_at == "after_publish":
        orig_commit_close = DurableToolRound.commit_continuation_close

        async def dying_commit_close(self, close):
            die("after_publish")
            return await orig_commit_close(self, close)

        DurableToolRound.commit_continuation_close = dying_commit_close  # type: ignore[method-assign]

    if dies_at == "takeover":
        orig_resume = app.resume

        async def dying_resume(request):
            async for event in orig_resume(request):
                yield event
                if event.type == EventType.SESSION_INTERRUPTED:
                    die("takeover")

        app.resume = dying_resume  # type: ignore[method-assign]

    if dies_at in {"interrupting", "unreleased"}:
        store_cls = type(store)
        orig_transition = store_cls.transition_status_and_checkpoint
        orig_release = store_cls.release_session_invocation

        async def dying_transition(self, *args, **kwargs):
            session = await orig_transition(self, *args, **kwargs)
            if kwargs.get("to_status") is SessionStatus.INTERRUPTING:
                die("interrupting")
            return session

        async def dying_release(self, *args, **kwargs):
            die("unreleased")
            return await orig_release(self, *args, **kwargs)

        store_cls.transition_status_and_checkpoint = dying_transition  # type: ignore[method-assign]
        store_cls.release_session_invocation = dying_release  # type: ignore[method-assign]

    try:
        if mode == "propose_and_approve":
            waiting = await app.run_tool_call_once(
                "mailer",
                "send_mail",
                {"to": "a@example.test"},
                session_id=session_id,
                metadata=dict(config.get("run_metadata") or {}),
            )
            assert waiting.approval_id is not None
            assert waiting.tool_round_id is not None
            assert waiting.tool_call_id is not None
            edited_to = config.get("edited_to")
            req = ToolApprovalRequest(
                session_id=session_id,
                approval_id=waiting.approval_id,
                tool_round_id=waiting.tool_round_id,
                tool_call_id=waiting.tool_call_id,
                decision=ToolApprovalDecision.APPROVE,
                arguments={"to": edited_to} if edited_to is not None else None,
                metadata=dict(config.get("approval_metadata") or {}),
                resolved_by=ResolutionActor(subject="approver-a"),
            )
            async for _ in app.resolve_tool_approval(req):
                pass
            outcome = await app.read_tool_call_proposal(session_id)
            assert outcome is not None
            output = await _proposal_output(app, session_id, outcome, mailbox_path)
        elif mode == "subject_propose_and_approve":
            subject = config["subject"]
            waiting = await app.propose_tool_call_once(
                "mailer",
                "send_mail",
                {"to": "a@example.test"},
                subject=subject,
            )
            assert waiting.approval_id is not None
            assert waiting.tool_round_id is not None
            assert waiting.tool_call_id is not None
            req = ToolApprovalRequest(
                session_id=waiting.session_id,
                approval_id=waiting.approval_id,
                tool_round_id=waiting.tool_round_id,
                tool_call_id=waiting.tool_call_id,
                decision=ToolApprovalDecision.APPROVE,
                resolved_by=ResolutionActor(subject="approver-a"),
            )
            async for _ in app.resolve_tool_approval(req):
                pass
            outcome = await app.read_tool_call_proposal(waiting.session_id)
            assert outcome is not None
            output = await _proposal_output(app, waiting.session_id, outcome, mailbox_path)
        elif mode == "subject_continue":
            subject = config["subject"]
            outcome = await app.propose_tool_call_once(
                "mailer",
                "send_mail",
                {"to": "a@example.test"},
                subject=subject,
            )
            output = await _proposal_output(app, outcome.session_id, outcome, mailbox_path)
        elif mode == "run_once":
            error_type: str | None = None
            try:
                outcome = await app.run_tool_call_once(
                    "mailer",
                    "send_mail",
                    {"to": "a@example.test"},
                    session_id=session_id,
                )
            except Exception as exc:
                error_type = type(exc).__name__
                outcome = await app.read_tool_call_proposal(session_id)
                assert outcome is not None
            output = await _proposal_output(app, session_id, outcome, mailbox_path)
            output["error_type"] = error_type
        elif mode == "ordinary_start_and_approve":
            max_elapsed_seconds = config.get("max_elapsed_seconds")
            run_kwargs: dict[str, Any] = {}
            if max_elapsed_seconds is not None:
                run_kwargs["limits"] = RunLimits(
                    max_elapsed_seconds=int(max_elapsed_seconds), scope="session"
                )
            approval_event = None
            async for event in app.run(
                RunRequest(
                    agent_name="mailer",
                    session_id=session_id,
                    messages=[Message.text("user", "Send the email.")],
                    **run_kwargs,
                )
            ):
                if event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED:
                    approval_event = event
            assert approval_event is not None
            payload = approval_event.payload
            req = ToolApprovalRequest(
                session_id=session_id,
                approval_id=payload["approval_id"],
                tool_round_id=payload["tool_round_id"],
                tool_call_id=payload["tool_call_id"],
                decision=ToolApprovalDecision.APPROVE,
                resolved_by=ResolutionActor(subject="approver-a"),
            )
            async for _ in app.resolve_tool_approval(req):
                pass
            output = await _ordinary_output(app, session_id, mailbox_path)
        elif mode == "ordinary_resume":
            error_type = None
            try:
                async for _ in app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "Continue.")],
                    )
                ):
                    pass
            except Exception as exc:
                error_type = type(exc).__name__
            output = await _ordinary_output(app, session_id, mailbox_path)
            output["error_type"] = error_type
        elif mode == "check_finish_refused":
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id)
            )
            outcome = await app.read_tool_call_proposal(session_id)
            assert outcome is not None and outcome.approval_id is not None
            refusal: str | None = None
            try:
                async for _ in app.finish_tool_approval(
                    session_id, approval_id=outcome.approval_id
                ):
                    pass
            except ToolApprovalFinishRefused as exc:
                refusal = exc.refusal.value
            output = await _proposal_output(app, session_id, outcome, mailbox_path)
            output["finish_refusal"] = refusal
        else:
            raise ValueError(f"Unknown mode: {mode}")
        print(json.dumps(output))
    finally:
        await app.aclose()


async def _proposal_output(
    app: CayuApp, session_id: str, outcome: Any, mailbox_path: Path
) -> dict[str, Any]:
    session = await app.session_store.load(session_id)
    events = await app.session_store.load_events(session_id)
    approval_requests = [e for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED]
    completed = [e for e in events if e.type == EventType.TOOL_CALL_COMPLETED]
    return {
        "session_id": session_id,
        "status": outcome.status.value,
        "decision": outcome.decision,
        "message_id": (outcome.result.structured or {}).get("message_id")
        if outcome.result
        else None,
        "result_content": outcome.result.content if outcome.result else None,
        "session": None if session is None else session.status.value,
        "approval_requests": len(approval_requests),
        "replayed_after_recovery": any(
            e.payload.get("replayed_after_recovery") is True for e in completed
        ),
        "approved_with_changes": any(
            e.payload.get("approved_with_changes") is True for e in completed
        ),
        **_mailbox_summary(mailbox_path),
    }


async def _ordinary_output(app: CayuApp, session_id: str, mailbox_path: Path) -> dict[str, Any]:
    session = await app.session_store.load(session_id)
    events = await app.session_store.load_events(session_id)
    approval_requests = [e for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED]
    completed = [e for e in events if e.type == EventType.TOOL_CALL_COMPLETED]
    cleared = [
        e
        for e in events
        if e.type == EventType.SESSION_CHECKPOINTED and e.payload.get("cleared") is True
    ]
    message_id = None
    if completed:
        structured = (completed[-1].payload.get("result") or {}).get("structured") or {}
        message_id = structured.get("message_id")
    return {
        "session_id": session_id,
        "session": None if session is None else session.status.value,
        "message_id": message_id,
        "approval_requests": len(approval_requests),
        "approval_cleared": len(cleared),
        "replayed_after_recovery": any(
            e.payload.get("replayed_after_recovery") is True for e in completed
        ),
        **_mailbox_summary(mailbox_path),
    }


asyncio.run(main())
