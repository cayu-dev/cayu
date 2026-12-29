"""Replay of opted-in approved idempotent tool calls after worker loss."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from tests._session_provenance import fixture_session_invocation

from cayu import AgentSpec, CayuApp, Message, ResumeRequest
from cayu.approvals import (
    InMemoryToolAuthorizationGrantStore,
    PendingToolApprovalEventView,
    ToolApprovalDecision,
    ToolApprovalFinishRefusal,
    ToolApprovalFinishRefused,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolAuthorizationGrantPolicy,
    ToolAuthorizationGrantScopeKind,
    ToolCallProposalStatus,
)
from cayu.budgets.run_limits import RunLimits
from cayu.events import EventType
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileComponentClass,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyRequest,
    ExecutionProfilePolicyResult,
)
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime import (
    ExecutionProfileBehaviorIdentity,
    ExecutionProfileMismatchError,
    ExecutionProfilePolicy,
)
from cayu.sessions import (
    IncompleteSessionRecoveryRequest,
    InMemorySessionStore,
    InterruptSessionRequest,
    Session,
    SessionStatus,
)
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tools import AlwaysRequireApprovalToolPolicy, ToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult

REPO_ROOT = Path(__file__).parents[2]
BASE_TIME = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


@pytest.fixture(params=["sqlite", "postgres"])
def durable_backend(request, tmp_path: Path) -> tuple[str, str, Path]:
    if request.param == "sqlite":
        return ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    dsn = request.getfixturevalue("postgres_test_dsn")
    return ("postgres", dsn, tmp_path)


def _kill_in_subprocess(
    backend: tuple[str, str, Path],
    *,
    mode: str,
    dies_at: str,
    **extra: Any,
) -> None:
    """Run one worker step in a separate OS process until it dies via ``os._exit(9)``."""

    store_kind, store_target, folder = backend
    config_path = folder / f"config-{mode}-{dies_at}-{len(list(folder.glob('config-*.json')))}.json"
    config = {
        "store_kind": store_kind,
        "store_target": store_target,
        "folder": str(folder),
        "mode": mode,
        "dies_at": dies_at,
        **extra,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-m", "tests.core._approved_tool_call_replay_process", str(config_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 9, done.stderr


def _open_store(backend: tuple[str, str, Path]):
    store_kind, store_target, _folder = backend
    if store_kind == "sqlite":
        return SQLiteSessionStore(Path(store_target))
    return PostgresSessionStore(store_target, schema_mode=SchemaMode.CREATE)


def _mailbox_record(
    mailbox_path: Path,
    key: str,
    args: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> str:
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


def _mailbox_summary(folder: Path) -> dict[str, Any]:
    mailbox_path = folder / "mailbox.jsonl"
    if not mailbox_path.exists():
        return {"requests": 0, "messages": 0, "keys": 0, "sent_args": [], "sent_metadata": []}
    entries = [json.loads(line) for line in mailbox_path.read_text("utf-8").splitlines() if line]
    return {
        "requests": len(entries),
        "messages": len({entry["message_id"] for entry in entries}),
        "keys": len({entry["key"] for entry in entries}),
        "sent_args": [entry["args"] for entry in entries],
        "sent_metadata": [entry.get("metadata", {}) for entry in entries],
    }


class _FakeModelProvider(ModelProvider):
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


def _fresh_app(
    backend: tuple[str, str, Path],
    *,
    effect: ToolEffect = ToolEffect.IDEMPOTENT,
    behavior_version: str = "1",
    replay_opt_in: bool = True,
    expires_in_seconds: float | None = None,
    vip_expires_in_seconds: float | None = None,
    now_offset_seconds: float = 0,
    use_wall_clock: bool = False,
    policy_kind: str = "always",
    deny_now: bool = False,
    ordinary: bool = False,
    execution_profile_policy: ExecutionProfilePolicy | None = None,
) -> CayuApp:
    _store_kind, _store_target, folder = backend
    mailbox_path = folder / "mailbox.jsonl"
    base_now = datetime.now(UTC) if use_wall_clock else BASE_TIME
    now = base_now + timedelta(seconds=now_offset_seconds)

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
            assert ctx.idempotency_key is not None
            message_id = _mailbox_record(
                mailbox_path, ctx.idempotency_key, dict(args), dict(ctx.metadata)
            )
            return ToolResult(content="Sent.", structured={"message_id": message_id})

    policy: ToolPolicy = (
        _SwitchablePolicy(
            deny=deny_now,
            replay_after_worker_loss=replay_opt_in,
            expires_in_seconds=expires_in_seconds,
            vip_expires_in_seconds=vip_expires_in_seconds,
        )
        if policy_kind == "switchable"
        else AlwaysRequireApprovalToolPolicy(
            tools=["send_mail"],
            expires_in_seconds=expires_in_seconds,
            replay_after_worker_loss=replay_opt_in,
        )
    )
    app = CayuApp(
        session_store=_open_store(backend),
        clock=lambda: now,
        execution_profile_policy=execution_profile_policy,
        enable_logging=False,
    )
    if ordinary:
        app.register_provider(_FakeModelProvider(), default=True)
    app.register_agent(
        AgentSpec(
            name="mailer",
            model="unused",
            provider_name="fake-approved-replay" if ordinary else None,
            system_prompt="You send mail.",
        ),
        tools=[SendMail()],
        tool_policy=policy,
    )
    return app


# --- Policy, PendingToolApproval & batch-target unit tests ---


def test_tool_policy_result_replay_after_worker_loss_validation_and_serialization() -> None:
    allowed = ToolPolicyResult(
        decision=ToolPolicyDecision.REQUIRE_APPROVAL,
        replay_after_worker_loss=True,
    )
    assert allowed.replay_after_worker_loss is True
    assert allowed.model_dump(mode="json")["replay_after_worker_loss"] is True

    default = ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL)
    assert default.replay_after_worker_loss is False
    assert "replay_after_worker_loss" not in default.model_dump(mode="json")

    for decision in (ToolPolicyDecision.ALLOW, ToolPolicyDecision.DENY, ToolPolicyDecision.HOLD):
        with pytest.raises(ValidationError, match="REQUIRE_APPROVAL"):
            ToolPolicyResult(decision=decision, replay_after_worker_loss=True)

    for bad in (1, 0, "true"):
        with pytest.raises(ValidationError):
            ToolPolicyResult(
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                replay_after_worker_loss=bad,  # type: ignore[arg-type]
            )


def test_always_require_approval_policy_profile_material_and_opt_in() -> None:
    default_policy = AlwaysRequireApprovalToolPolicy(tools=["send_mail"])
    false_policy = AlwaysRequireApprovalToolPolicy(
        tools=["send_mail"], replay_after_worker_loss=False
    )
    opted_in = AlwaysRequireApprovalToolPolicy(tools=["send_mail"], replay_after_worker_loss=True)

    assert (
        default_policy._execution_profile_material() == false_policy._execution_profile_material()
    )
    assert "replay_after_worker_loss" not in default_policy._execution_profile_material()
    assert opted_in._execution_profile_material() == {
        **default_policy._execution_profile_material(),
        "replay_after_worker_loss": True,
    }

    req = ToolPolicyRequest(
        session=Session(
            id="s",
            agent_name="mailer",
            provider_name="fake",
            model="fake",
            invocation=fixture_session_invocation("s"),
            status=SessionStatus.RUNNING,
        ),
        agent=AgentSpec(name="mailer", model="fake"),
        tool_name="send_mail",
        tool_call_id="call_1",
    )
    assert asyncio.run(opted_in.authorize(req)).replay_after_worker_loss is True
    assert asyncio.run(default_policy.authorize(req)).replay_after_worker_loss is False


def test_pending_approval_omits_replay_flag_when_false_and_round_trips_when_true() -> None:
    class SendMail(Tool):
        spec = ToolSpec(
            name="send_mail",
            description="Send mail.",
            input_schema={"type": "object", "properties": {"to": {"type": "string"}}},
            effect=ToolEffect.IDEMPOTENT,
            max_terminal_payload_bytes=4096,
        )

        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            return ToolResult(content="Sent.")

    async def scenario(opt_in: bool) -> tuple[dict[str, Any], PendingToolApprovalEventView]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_agent(
            AgentSpec(name="mailer", model="unused"),
            tools=[SendMail()],
            tool_policy=AlwaysRequireApprovalToolPolicy(
                tools=["send_mail"], replay_after_worker_loss=opt_in
            ),
        )
        await app.propose_tool_call(
            "mailer", "send_mail", {"to": "a@example.test"}, session_id="s1"
        )
        checkpoint = await app.session_store.load_checkpoint("s1")
        assert checkpoint is not None
        events = await app.session_store.load_events("s1")
        requested = next(e for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED)
        return checkpoint["pending_tool_approval"], PendingToolApprovalEventView.from_event(
            requested
        )

    off_raw, off_view = asyncio.run(scenario(False))
    assert "replay_after_worker_loss" not in off_raw
    assert off_view.replay_after_worker_loss is False

    on_raw, on_view = asyncio.run(scenario(True))
    assert on_raw["replay_after_worker_loss"] is True
    assert on_view.replay_after_worker_loss is True


def test_batch_targets_opt_in_only_when_every_approval_target_sets_it() -> None:
    class BatchMail(Tool):
        spec = ToolSpec(
            name="batch_mail",
            description="Send to several recipients.",
            input_schema={
                "type": "object",
                "properties": {"recipients": {"type": "array", "items": {"type": "string"}}},
                "required": ["recipients"],
            },
            effect=ToolEffect.IDEMPOTENT,
            max_terminal_payload_bytes=4096,
        )

        def _policy_argument_sets(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], ...]:
            return tuple({"to": r} for r in arguments["recipients"])

        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            return ToolResult(content="Sent.")

    class PerRecipientPolicy(ToolPolicy):
        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            target = request.arguments.get("to")
            if target == "free@example.test":
                return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
            return ToolPolicyResult(
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                replay_after_worker_loss=(target != "strict@example.test"),
            )

    async def checkpoint_flag(recipients: list[str], session_id: str) -> bool:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_agent(
            AgentSpec(name="mailer", model="unused"),
            tools=[BatchMail()],
            tool_policy=PerRecipientPolicy(),
        )
        await app.propose_tool_call(
            "mailer", "batch_mail", {"recipients": recipients}, session_id=session_id
        )
        checkpoint = await app.session_store.load_checkpoint(session_id)
        assert checkpoint is not None
        return bool(checkpoint["pending_tool_approval"].get("replay_after_worker_loss", False))

    assert asyncio.run(checkpoint_flag(["a@example.test", "b@example.test"], "s-all")) is True
    assert asyncio.run(checkpoint_flag(["a@example.test", "free@example.test"], "s-allow")) is True
    assert (
        asyncio.run(checkpoint_flag(["a@example.test", "strict@example.test"], "s-mixed")) is False
    )


# --- Real process-kill restart tests on SQLite AND PostgreSQL ---


@pytest.mark.parametrize("dies_at", ["before_send", "after_send"])
def test_approved_opted_in_idempotent_call_replays_once_after_kill(
    durable_backend: tuple[str, str, Path], dies_at: str
) -> None:
    _kill_in_subprocess(durable_backend, mode="propose_and_approve", dies_at=dies_at)

    async def recover():
        app = _fresh_app(durable_backend)
        try:
            done = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            again = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            session = await app.session_store.load("approved-mail-1")
            events = await app.session_store.load_events("approved-mail-1")
            return done, again, session, events
        finally:
            await app.aclose()

    done, again, session, events = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert done.status is ToolCallProposalStatus.COMPLETED
    assert done.decision == "approved"
    assert done.result is not None and done.result.structured == {"message_id": "msg-1"}
    assert again == done
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert box["messages"] == 1 and box["keys"] == 1
    assert box["requests"] == (1 if dies_at == "before_send" else 2)
    assert sum(1 for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED) == 1
    completed = [e for e in events if e.type == EventType.TOOL_CALL_COMPLETED]
    assert len(completed) == 1 and completed[0].payload.get("replayed_after_recovery") is True


def test_approved_call_without_opt_in_stays_unsettled(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(
        durable_backend, mode="propose_and_approve", dies_at="after_send", replay_opt_in=False
    )

    async def recover():
        app = _fresh_app(durable_backend, replay_opt_in=False)
        try:
            first = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            second = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            session = await app.session_store.load("approved-mail-1")
            return first, second, session
        finally:
            await app.aclose()

    first, second, session = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert first.status is ToolCallProposalStatus.UNSETTLED and second == first
    assert session is not None and session.status is SessionStatus.INTERRUPTED
    assert box["requests"] == 1


def test_crash_during_replay_stays_unsettled_and_never_sends_again(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(durable_backend, mode="propose_and_approve", dies_at="after_send")
    _kill_in_subprocess(durable_backend, mode="run_once", dies_at="after_send")

    async def recover():
        app = _fresh_app(durable_backend)
        try:
            first = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            second = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            session = await app.session_store.load("approved-mail-1")
            return first, second, session
        finally:
            await app.aclose()

    first, second, session = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert first.status is ToolCallProposalStatus.UNSETTLED and second == first
    assert session is not None and session.status is SessionStatus.INTERRUPTED
    assert box["requests"] == 2 and box["keys"] == 1 and box["messages"] == 1


def test_approver_edited_arguments_are_replayed(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(
        durable_backend,
        mode="propose_and_approve",
        dies_at="before_send",
        edited_to="edited@example.test",
    )

    async def recover():
        app = _fresh_app(durable_backend)
        try:
            done = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            events = await app.session_store.load_events("approved-mail-1")
            return done, events
        finally:
            await app.aclose()

    done, events = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert done.status is ToolCallProposalStatus.COMPLETED
    assert done.result is not None and done.result.structured == {"message_id": "msg-1"}
    assert box["sent_args"] == [{"to": "edited@example.test"}]
    assert sum(1 for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED) == 1
    completed = [e for e in events if e.type == EventType.TOOL_CALL_COMPLETED]
    assert len(completed) == 1
    assert completed[0].payload.get("approved_with_changes") is True
    assert completed[0].payload.get("replayed_after_recovery") is True


def test_expired_approval_is_not_replayed(durable_backend: tuple[str, str, Path]) -> None:
    _kill_in_subprocess(
        durable_backend,
        mode="propose_and_approve",
        dies_at="before_send",
        expires_in_seconds=60,
        now_offset_seconds=0,
    )

    async def recover():
        app = _fresh_app(durable_backend, expires_in_seconds=60, now_offset_seconds=120)
        try:
            outcome = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            session = await app.session_store.load("approved-mail-1")
            return outcome, session
        finally:
            await app.aclose()

    outcome, session = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert outcome.status is ToolCallProposalStatus.UNSETTLED
    assert session is not None and session.status is SessionStatus.INTERRUPTED
    assert box["requests"] == 0


def test_changed_tool_behavior_version_is_not_replayed(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(
        durable_backend, mode="propose_and_approve", dies_at="before_send", behavior_version="1"
    )

    async def recover():
        app = _fresh_app(durable_backend, behavior_version="2")
        try:
            with pytest.raises(ExecutionProfileMismatchError):
                await app.run_tool_call_once(
                    "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
                )
            return await app.read_tool_call_proposal("approved-mail-1")
        finally:
            await app.aclose()

    outcome = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert outcome is not None and outcome.status is ToolCallProposalStatus.UNSETTLED
    assert box["requests"] == 0


def test_external_tool_with_opt_in_is_not_replayed(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(
        durable_backend,
        mode="propose_and_approve",
        dies_at="after_send",
        effect="external",
        replay_opt_in=True,
    )

    async def recover():
        app = _fresh_app(durable_backend, effect=ToolEffect.EXTERNAL, replay_opt_in=True)
        try:
            outcome = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            session = await app.session_store.load("approved-mail-1")
            return outcome, session
        finally:
            await app.aclose()

    outcome, session = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert outcome.status is ToolCallProposalStatus.UNSETTLED
    assert session is not None and session.status is SessionStatus.INTERRUPTED
    assert box["requests"] == 1


def test_current_policy_changing_to_deny_blocks_replay(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(
        durable_backend,
        mode="propose_and_approve",
        dies_at="before_send",
        policy_kind="switchable",
        deny_now=False,
    )

    async def recover():
        app = _fresh_app(durable_backend, policy_kind="switchable", deny_now=True)
        try:
            outcome = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            session = await app.session_store.load("approved-mail-1")
            return outcome, session
        finally:
            await app.aclose()

    outcome, session = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert outcome.status is ToolCallProposalStatus.UNSETTLED
    assert session is not None and session.status is SessionStatus.INTERRUPTED
    assert box["requests"] == 0


def test_stored_result_returned_first_without_replaying(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(durable_backend, mode="propose_and_approve", dies_at="result")

    async def recover():
        app = _fresh_app(durable_backend)
        try:
            done = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            events = await app.session_store.load_events("approved-mail-1")
            return done, events
        finally:
            await app.aclose()

    done, events = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert done.status is ToolCallProposalStatus.COMPLETED
    assert done.result is not None and done.result.structured == {"message_id": "msg-1"}
    assert box["requests"] == 1
    assert not any(e.payload.get("replayed_after_recovery") for e in events)


def test_propose_tool_call_once_replays_approved_opted_in_call(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(
        durable_backend,
        mode="subject_propose_and_approve",
        dies_at="after_send",
        subject="question-42",
    )

    async def recover():
        app = _fresh_app(durable_backend)
        try:
            done = await app.propose_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, subject="question-42"
            )
            events = await app.session_store.load_events(done.session_id)
            return done, events
        finally:
            await app.aclose()

    done, events = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert done.status is ToolCallProposalStatus.COMPLETED
    assert done.result is not None and done.result.structured == {"message_id": "msg-1"}
    assert box["messages"] == 1 and box["keys"] == 1 and box["requests"] == 2
    assert sum(1 for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED) == 1
    completed = [e for e in events if e.type == EventType.TOOL_CALL_COMPLETED]
    assert len(completed) == 1 and completed[0].payload.get("replayed_after_recovery") is True


def test_ordinary_session_resume_replays_approved_opted_in_call(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(
        durable_backend,
        mode="ordinary_start_and_approve",
        dies_at="after_send",
        session_id="ordinary-1",
    )

    async def recover():
        app = _fresh_app(durable_backend, ordinary=True)
        try:
            async for _ in app.resume(
                ResumeRequest(session_id="ordinary-1", messages=[Message.text("user", "Continue.")])
            ):
                pass
            session = await app.session_store.load("ordinary-1")
            events = await app.session_store.load_events("ordinary-1")
            return session, events
        finally:
            await app.aclose()

    session, events = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert box["messages"] == 1 and box["keys"] == 1 and box["requests"] == 2
    assert sum(1 for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED) == 1
    assert (
        sum(
            1
            for e in events
            if e.type == EventType.SESSION_CHECKPOINTED and e.payload.get("cleared") is True
        )
        == 1
    )
    completed = [e for e in events if e.type == EventType.TOOL_CALL_COMPLETED]
    assert len(completed) == 1
    assert completed[0].payload.get("replayed_after_recovery") is True
    assert (completed[0].payload.get("result") or {}).get("structured") == {"message_id": "msg-1"}


def test_takeover_killed_before_dispatch_still_replays_on_next_worker(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(durable_backend, mode="propose_and_approve", dies_at="after_send")
    _kill_in_subprocess(durable_backend, mode="run_once", dies_at="takeover")

    async def recover():
        app = _fresh_app(durable_backend)
        try:
            return await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
        finally:
            await app.aclose()

    done = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert done.status is ToolCallProposalStatus.COMPLETED
    assert done.result is not None and done.result.structured == {"message_id": "msg-1"}
    assert box["messages"] == 1 and box["keys"] == 1 and box["requests"] == 2


def test_finish_tool_approval_still_refuses_started_opted_in_call(
    durable_backend: tuple[str, str, Path],
) -> None:
    _kill_in_subprocess(durable_backend, mode="propose_and_approve", dies_at="after_send")

    async def check_finish():
        app = _fresh_app(durable_backend)
        try:
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="approved-mail-1")
            )
            outcome = await app.read_tool_call_proposal("approved-mail-1")
            assert outcome is not None and outcome.approval_id is not None
            with pytest.raises(ToolApprovalFinishRefused) as refused:
                async for _ in app.finish_tool_approval(
                    "approved-mail-1", approval_id=outcome.approval_id
                ):
                    pass
            return refused.value.refusal
        finally:
            await app.aclose()

    assert asyncio.run(check_finish()) is ToolApprovalFinishRefusal.ALREADY_STARTED
    assert _mailbox_summary(durable_backend[2])["requests"] == 1


def test_elected_replay_refused_if_behavior_version_adopted_before_dispatch(tmp_path: Path) -> None:
    """Even if a takeover elected replay under v1 and died before dispatch, adopting v2 refuses replay."""

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(
        backend, mode="propose_and_approve", dies_at="before_send", behavior_version="1"
    )
    _kill_in_subprocess(backend, mode="run_once", dies_at="takeover", behavior_version="1")

    class AdoptToolsPolicy(ExecutionProfilePolicy):
        @property
        def identity(self) -> str:
            return "tests:approved-replay:adopt:v1"

        async def decide(
            self, request: ExecutionProfilePolicyRequest
        ) -> ExecutionProfilePolicyResult:
            if set(request.changed_component_classes) <= {ExecutionProfileComponentClass.TOOLS}:
                return ExecutionProfilePolicyResult(
                    action=ExecutionProfilePolicyAction.ADOPT,
                    reason="Adopt tool upgrade.",
                )
            return ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.REJECT,
                reason="Reject other drift.",
            )

    async def scenario():
        app = _fresh_app(backend, behavior_version="2", execution_profile_policy=AdoptToolsPolicy())
        try:
            try:
                outcome = await app.run_tool_call_once(
                    "mailer",
                    "send_mail",
                    {"to": "a@example.test"},
                    session_id="approved-mail-1",
                    profile_adoption=ExecutionProfileAdoptionIntent(reason="Upgrade tool."),
                )
                return outcome.status
            except Exception:
                outcome = await app.read_tool_call_proposal("approved-mail-1")
                assert outcome is not None
                return outcome.status
        finally:
            await app.aclose()

    assert asyncio.run(scenario()) is ToolCallProposalStatus.UNSETTLED
    assert _mailbox_summary(tmp_path)["requests"] == 0


@pytest.mark.parametrize("dies_at", ["after_stage", "after_publish"])
def test_crash_after_stage_or_publish_finishes_via_run_tool_call_once(
    durable_backend: tuple[str, str, Path], dies_at: str
) -> None:
    """Crash after stage_terminal or TOOL_CALL_COMPLETED closes approval without re-running."""

    _kill_in_subprocess(durable_backend, mode="propose_and_approve", dies_at=dies_at)

    async def recover():
        app = _fresh_app(durable_backend)
        try:
            outcome = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            checkpoint = await app.session_store.load_checkpoint("approved-mail-1")
            events = await app.session_store.load_events("approved-mail-1")
            return outcome, checkpoint, events
        finally:
            await app.aclose()

    outcome, checkpoint, events = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert outcome.status is ToolCallProposalStatus.COMPLETED
    assert outcome.result is not None
    assert outcome.result.structured == {"message_id": "msg-1"}
    assert box["requests"] == 1
    assert box["messages"] == 1
    assert (checkpoint or {}).get("pending_tool_approval") is None
    completed_events = [event for event in events if event.type is EventType.TOOL_CALL_COMPLETED]
    assert len(completed_events) == 1
    assert completed_events[0].payload.get("replayed_after_recovery") is not True


@pytest.mark.parametrize("dies_at", ["after_stage", "after_publish"])
def test_crash_after_stage_or_publish_finishes_via_ordinary_resume(
    durable_backend: tuple[str, str, Path], dies_at: str
) -> None:
    """Ordinary resume closes an approval that crashed after staging or publishing its result."""

    _kill_in_subprocess(
        durable_backend,
        mode="ordinary_start_and_approve",
        dies_at=dies_at,
        session_id="ordinary-1",
    )

    async def recover():
        app = _fresh_app(durable_backend, ordinary=True)
        try:
            async for _ in app.resume(
                ResumeRequest(session_id="ordinary-1", messages=[Message.text("user", "Continue.")])
            ):
                pass
            session = await app.session_store.load("ordinary-1")
            checkpoint = await app.session_store.load_checkpoint("ordinary-1")
            events = await app.session_store.load_events("ordinary-1")
            return session, checkpoint, events
        finally:
            await app.aclose()

    session, checkpoint, events = asyncio.run(recover())
    box = _mailbox_summary(durable_backend[2])
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert (checkpoint or {}).get("pending_tool_approval") is None
    assert box["requests"] == 1
    assert box["messages"] == 1
    completed_events = [event for event in events if event.type is EventType.TOOL_CALL_COMPLETED]
    assert len(completed_events) == 1
    assert completed_events[0].payload.get("replayed_after_recovery") is not True


def test_operator_stop_during_elected_replay_preserves_approval_and_spends_replay(
    tmp_path: Path,
) -> None:
    """Operator stop during elected approval replay keeps approval intact and prevents replay."""

    from cayu.runtime import _tool_call_replay as tool_call_replay
    from cayu.sessions._pending_approval_reader import (
        approval_resolution_intent_from_checkpoint,
        pending_approval_from_checkpoint,
    )

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(backend, mode="propose_and_approve", dies_at="before_send")

    async def scenario():
        app = _fresh_app(backend)
        try:
            orig_authorize = app._session_engine._pending_tool_round_recovery._tool_invocation.admission.authorize

            async def interrupt_before_replay(*args, **kwargs):
                async for _ in app.interrupt_session(
                    InterruptSessionRequest(session_id="approved-mail-1", reason="Operator stop.")
                ):
                    pass
                return await orig_authorize(*args, **kwargs)

            app._session_engine._pending_tool_round_recovery._tool_invocation.admission.authorize = (  # type: ignore[method-assign]
                interrupt_before_replay
            )
            outcome = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            session = await app.session_store.load("approved-mail-1")
            checkpoint = await app.session_store.load_checkpoint("approved-mail-1")
            events = await app.session_store.load_events("approved-mail-1")
            approval = pending_approval_from_checkpoint(checkpoint)
            intent = approval_resolution_intent_from_checkpoint(checkpoint)
            assert session is not None and approval is not None
            replay_record = await tool_call_replay.load_record(
                app.session_store, session, approval.tool_round_id
            )
            return outcome, session, approval, intent, events, replay_record
        finally:
            await app.aclose()

    outcome, session, approval, intent, events, replay_record = asyncio.run(scenario())
    assert outcome.status is ToolCallProposalStatus.UNSETTLED
    assert session.status is SessionStatus.INTERRUPTED
    assert approval is not None
    assert intent is not None and intent.decision is ToolApprovalDecision.APPROVE
    assert replay_record is not None and replay_record[0] == "dispatched"
    assert not [event for event in events if event.type is EventType.TOOL_CALL_FAILED]
    assert _mailbox_summary(tmp_path)["requests"] == 0

    async def retry_after_stop():
        app = _fresh_app(backend)
        try:
            return await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
        finally:
            await app.aclose()

    retried = asyncio.run(retry_after_stop())
    assert retried.status is ToolCallProposalStatus.UNSETTLED
    assert _mailbox_summary(tmp_path)["requests"] == 0


def test_multi_call_round_with_unexecuted_simulated_sibling_refuses_election(
    tmp_path: Path,
) -> None:
    """A multi-call approval round with an unstaged simulated sibling refuses election."""

    from cayu.runtime import _tool_call_replay as tool_call_replay
    from cayu.runtime._fork_simulation import simulated_in
    from cayu.sessions._fork_simulation import (
        FORK_SIMULATED_TOOLS_METADATA_KEY,
        fork_simulation_record,
    )
    from cayu.sessions._pending_approval_reader import pending_approval_from_checkpoint
    from cayu.sessions._pending_tool_round import PendingToolCallApproval, PendingToolRound
    from cayu.sessions._pending_tool_round_reader import pending_tool_round_from_checkpoint
    from cayu.sessions.fork_overlays import FORK_OVERLAY_METADATA_KEY

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(backend, mode="propose_and_approve", dies_at="before_send")

    class ReserveNumber(Tool):
        spec = ToolSpec(
            name="reserve_number",
            description="Reserve a sequential number.",
            input_schema={"type": "object", "properties": {}},
            effect=ToolEffect.IDEMPOTENT,
            max_terminal_payload_bytes=4096,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:approved-replay:reserve-number",
                behavior_version="1",
                implementation_version="1",
            ),
        )

        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            return ToolResult(content="Reserved.", structured={"number": 1})

    async def scenario():
        app = _fresh_app(backend)
        try:
            session = await app.session_store.load("approved-mail-1")
            checkpoint = await app.session_store.load_checkpoint("approved-mail-1")
            assert session is not None and checkpoint is not None
            approval = pending_approval_from_checkpoint(checkpoint)
            pending_round = pending_tool_round_from_checkpoint(checkpoint)
            assert approval is not None and pending_round is not None
            simulated_call = PendingToolCallApproval(
                tool_call_id="sim-sibling-1",
                tool_name="reserve_number",
                arguments={},
                policy_evidence="authoritative",
                policy_decision="allow",
            )
            round_data = pending_round.model_dump(mode="python")
            if round_data.get("tool_exposure") is not None:
                exposure = dict(round_data["tool_exposure"])
                exposure["tool_names"] = [*exposure["tool_names"], "reserve_number"]
                exposure["registered_count"] = len(exposure["tool_names"])
                exposure["ceiling_count"] = len(exposure["tool_names"])
                round_data["tool_exposure"] = exposure
            multi_round = PendingToolRound.model_validate(
                {
                    **round_data,
                    "tool_calls": [
                        *[call.model_dump(mode="python") for call in pending_round.tool_calls],
                        simulated_call.model_dump(mode="python"),
                    ],
                }
            )
            forked_session = session.model_copy(
                update={
                    "metadata": {
                        **session.metadata,
                        FORK_OVERLAY_METADATA_KEY: {"schema_version": 1},
                        FORK_SIMULATED_TOOLS_METADATA_KEY: fork_simulation_record(
                            ["reserve_number"],
                            effect_authority_fingerprint="0" * 64,
                        ),
                    }
                }
            )
            app2 = CayuApp(
                session_store=InMemorySessionStore(),
                clock=lambda: BASE_TIME,
                enable_logging=False,
            )
            app2.register_agent(
                AgentSpec(name="mailer", model="unused", system_prompt="You send mail."),
                tools=[
                    app._session_engine._get_registered_agent("mailer").tools["send_mail"].tool,
                    ReserveNumber(),
                ],
                tool_policy=AlwaysRequireApprovalToolPolicy(
                    tools=["send_mail"], replay_after_worker_loss=True
                ),
            )
            try:
                registered_agent = app2._session_engine._get_registered_agent("mailer")
                assert simulated_in(forked_session, registered_agent)(simulated_call)
                events = await app.session_store.load_events("approved-mail-1")
                plan = await app._session_engine._pending_tool_round_recovery._approved_replay_plan(
                    session=forked_session,
                    checkpoint=checkpoint,
                    registered_agent=registered_agent,
                    registered_environment=None,
                    pending_round=multi_round,
                    pending_approval=approval,
                    resolution_intent=(
                        app._session_engine._pending_tool_round_recovery._secret_redactor
                        and __import__(
                            "cayu.sessions._pending_approval_reader",
                            fromlist=["approval_resolution_intent_from_checkpoint"],
                        ).approval_resolution_intent_from_checkpoint(checkpoint)
                    ),
                    execution_profile_fingerprint=approval.execution_profile_fingerprint,
                    lifecycle_events=events,
                    recorded_outcomes={},
                    effective_started_ids={approval.tool_call_id},
                )
                replay_record = await tool_call_replay.load_record(
                    app.session_store, session, approval.tool_round_id
                )
                return plan, replay_record
            finally:
                await app2.aclose()
        finally:
            await app.aclose()

    plan, replay_record = asyncio.run(scenario())
    assert plan is None
    assert replay_record is None


def test_refused_replay_does_not_leak_resume_message_into_deferred_input(tmp_path: Path) -> None:
    """Refusing an elected replay never leaves takeover/resume text in deferred input or transcript."""

    from cayu.runtime._tool_call_once import _TAKEOVER_MESSAGE

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(
        backend, mode="propose_and_approve", dies_at="before_send", policy_kind="switchable"
    )

    async def scenario():
        app = _fresh_app(backend, policy_kind="switchable", deny_now=True)
        try:
            outcome = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            assert outcome.status is ToolCallProposalStatus.UNSETTLED
            deferred = await app.session_store.load_deferred_interaction_input("approved-mail-1")
            assert deferred is None or deferred.source_messages == []
            assert outcome.approval_id is not None
            assert outcome.tool_round_id is not None
            assert outcome.tool_call_id is not None
            async for _ in app.recover_tool_approval(
                ToolApprovalRecoveryRequest(
                    session_id="approved-mail-1",
                    approval_id=outcome.approval_id,
                    tool_round_id=outcome.tool_round_id,
                    tool_call_id=outcome.tool_call_id,
                    outcome=ToolApprovalRecoveryOutcome.FAILED,
                    message="Not sent before worker died.",
                )
            ):
                pass
            transcript = await app.session_store.load_transcript("approved-mail-1")
            return transcript
        finally:
            await app.aclose()

    transcript = asyncio.run(scenario())
    rendered = "\n".join(
        part.text for msg in transcript for part in msg.content if getattr(part, "text", None)
    )
    assert _TAKEOVER_MESSAGE not in rendered


def test_replay_refused_by_run_limits_emits_limit_evaluation(tmp_path: Path) -> None:
    """When run limits reject replay admission, limit_reached is emitted instead of silently dropped."""

    from cayu.runtime import _tool_call_replay as tool_call_replay
    from cayu.sessions._pending_approval_reader import pending_approval_from_checkpoint

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(
        backend,
        mode="ordinary_start_and_approve",
        dies_at="before_send",
        session_id="ordinary-1",
        max_elapsed_seconds=10,
    )

    async def scenario():
        app = _fresh_app(backend, ordinary=True)
        app._clock = lambda: datetime.now(UTC) + timedelta(seconds=60)  # type: ignore[assignment]
        app._session_engine._clock = app._clock  # type: ignore[assignment]
        app._session_engine._run_limit_controller._clock = app._clock  # type: ignore[assignment]
        try:
            yielded: list[Any] = []
            async for event in app.resume(
                ResumeRequest(
                    session_id="ordinary-1",
                    messages=[Message.text("user", "Continue.")],
                    limits=RunLimits(max_elapsed_seconds=10, scope="session"),
                )
            ):
                yielded.append(event)
            session = await app.session_store.load("ordinary-1")
            checkpoint = await app.session_store.load_checkpoint("ordinary-1")
            deferred = await app.session_store.load_deferred_interaction_input("ordinary-1")
            approval = pending_approval_from_checkpoint(checkpoint)
            assert session is not None and approval is not None
            replay_record = await tool_call_replay.load_record(
                app.session_store, session, approval.tool_round_id
            )
            return yielded, session, approval, deferred, replay_record
        finally:
            await app.aclose()

    yielded, session, approval, deferred, replay_record = asyncio.run(scenario())
    assert session.status is SessionStatus.INTERRUPTED
    assert approval is not None
    assert deferred is not None
    assert [
        part.text
        for msg in deferred.source_messages
        for part in msg.content
        if getattr(part, "text", None)
    ] == ["Continue."]
    assert replay_record is not None and replay_record[0] == "dispatched"
    assert _mailbox_summary(tmp_path)["requests"] == 0
    assert any(
        event.type is EventType.SESSION_INTERRUPTED
        and event.payload.get("interruption_type") == "limit_reached"
        for event in yielded
    )


def test_replay_policy_recheck_uses_dry_run_and_does_not_consume_grant(tmp_path: Path) -> None:
    """Replay policy re-authorization passes dry_run=True and does not consume unrelated grants."""

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(
        backend, mode="propose_and_approve", dies_at="before_send", policy_kind="switchable"
    )

    async def verify_dry_run_grant():
        from cayu.approvals.authorization_grants import (
            ToolAuthorizationGrant,
            ToolAuthorizationGrantActor,
            ToolAuthorizationGrantBoundary,
            ToolAuthorizationGrantOrigin,
            ToolAuthorizationGrantScope,
            ToolCallGrantMatcher,
            tool_authorization_grant_id,
        )
        from cayu.tools.policy import TOOL_POLICY_DRY_RUN_METADATA_KEY

        dry_run_flags: list[bool] = []
        base_policy = AlwaysRequireApprovalToolPolicy(
            tools=["send_mail"], replay_after_worker_loss=True
        )
        grant_store = InMemoryToolAuthorizationGrantStore()
        grant_policy = ToolAuthorizationGrantPolicy(
            policy_id="mail-grants",
            store=grant_store,
            grantable={"send_mail": "tool_call"},
            then=base_policy,
            clock=lambda: BASE_TIME,
        )

        class RecordingDryRunPolicy(ToolPolicy):
            execution_profile_identity = ExecutionProfileBehaviorIdentity(
                name="tests:approved-replay:switchable",
                behavior_version="1",
                implementation_version="1",
            )

            async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
                dry_run_flags.append(request.metadata.get(TOOL_POLICY_DRY_RUN_METADATA_KEY) is True)
                return await grant_policy.authorize(request)

        mailbox_path = tmp_path / "mailbox.jsonl"

        class SendMail(Tool):
            spec = ToolSpec(
                name="send_mail",
                description="Send one email.",
                input_schema={"type": "object", "properties": {"to": {"type": "string"}}},
                effect=ToolEffect.IDEMPOTENT,
                max_terminal_payload_bytes=4096,
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="tests:approved-replay:send-mail",
                    behavior_version="1",
                    implementation_version="1",
                ),
            )

            async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
                assert ctx.idempotency_key is not None
                message_id = _mailbox_record(mailbox_path, ctx.idempotency_key, dict(args))
                return ToolResult(content="Sent.", structured={"message_id": message_id})

        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            clock=lambda: BASE_TIME,
            enable_logging=False,
        )
        app.register_agent(
            AgentSpec(name="mailer", model="unused", system_prompt="You send mail."),
            tools=[SendMail()],
            tool_policy=RecordingDryRunPolicy(),
        )
        try:
            session = await app.session_store.load("approved-mail-1")
            assert session is not None
            grant_id = tool_authorization_grant_id(
                session_id=session.id, approval_id="unrelated-approval-1"
            )
            await grant_store.stage(
                ToolAuthorizationGrant(
                    grant_id=grant_id,
                    policy_id="mail-grants",
                    tool_name="send_mail",
                    matcher=ToolCallGrantMatcher(kind="tool_call"),
                    scope=ToolAuthorizationGrantScope(
                        kind=ToolAuthorizationGrantScopeKind.SESSION, id=session.id
                    ),
                    boundary=ToolAuthorizationGrantBoundary(agent_name="mailer"),
                    origin=ToolAuthorizationGrantOrigin(
                        session_id=session.id,
                        session_instance_id=session.instance_id,
                        approval_id="unrelated-approval-1",
                        tool_round_id="earlier-round",
                        tool_call_id="earlier-call",
                    ),
                    resolution_request_digests=("sha256:earlier",),
                    created_at=BASE_TIME,
                    lifetime_seconds=600,
                    expires_at=BASE_TIME + timedelta(minutes=10),
                )
            )
            await grant_store.activate(
                grant_id,
                resolved_by=ToolAuthorizationGrantActor(subject="approver-a"),
                activated_at=BASE_TIME,
            )
            outcome = await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
            uses = await grant_store.list_uses(grant_id)
            return outcome, dry_run_flags, uses
        finally:
            await app.aclose()

    outcome, dry_run_flags, uses = asyncio.run(verify_dry_run_grant())
    assert outcome.status is ToolCallProposalStatus.COMPLETED
    assert dry_run_flags == [True]
    assert list(uses) == []
    assert _mailbox_summary(tmp_path)["messages"] == 1


def test_edited_arguments_shorter_approval_window_blocks_replay(tmp_path: Path) -> None:
    """Replay enforces a shorter approval window required by approver-edited arguments."""

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(
        backend,
        mode="propose_and_approve",
        dies_at="before_send",
        policy_kind="switchable",
        expires_in_seconds=3600,
        vip_expires_in_seconds=60,
        edited_to="vip@example.test",
        use_wall_clock=True,
    )

    async def recover():
        app = _fresh_app(
            backend,
            policy_kind="switchable",
            expires_in_seconds=3600,
            vip_expires_in_seconds=60,
            now_offset_seconds=120,
            use_wall_clock=True,
        )
        try:
            return await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
        finally:
            await app.aclose()

    outcome = asyncio.run(recover())
    assert outcome.status is ToolCallProposalStatus.UNSETTLED
    assert _mailbox_summary(tmp_path)["requests"] == 0


def test_replay_preserves_approval_request_metadata(tmp_path: Path) -> None:
    """Replay passes the approved ToolApprovalRequest.metadata into ToolContext.metadata."""

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(
        backend,
        mode="propose_and_approve",
        dies_at="before_send",
        run_metadata={"account": "original-model-round"},
        approval_metadata={"account": "billing"},
    )

    async def recover():
        app = _fresh_app(backend)
        try:
            return await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
        finally:
            await app.aclose()

    outcome = asyncio.run(recover())
    box = _mailbox_summary(tmp_path)
    assert outcome.status is ToolCallProposalStatus.COMPLETED
    assert box["messages"] == 1
    assert [meta.get("account") for meta in box["sent_metadata"]] == ["billing"]


def test_replay_refused_when_approval_request_metadata_held_secret(tmp_path: Path) -> None:
    """If the stored approval request could not retain its metadata, replay is refused."""

    from cayu.sessions._pending_approval_reader import APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(
        backend,
        mode="propose_and_approve",
        dies_at="before_send",
        approval_metadata={"account": "billing"},
    )

    async def recover():
        app = _fresh_app(backend)
        try:
            await app.session_store.transform_checkpoint(
                "approved-mail-1",
                lambda _session, cp: {
                    **(cp or {}),
                    APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY: {
                        **(cp or {})[APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY],
                        "holds_secret": True,
                    },
                },
            )
            return await app.run_tool_call_once(
                "mailer", "send_mail", {"to": "a@example.test"}, session_id="approved-mail-1"
            )
        finally:
            await app.aclose()

    outcome = asyncio.run(recover())
    assert outcome.status is ToolCallProposalStatus.UNSETTLED
    assert _mailbox_summary(tmp_path)["requests"] == 0


def test_refused_ordinary_resume_preserves_caller_message_in_deferred_input(
    tmp_path: Path,
) -> None:
    """When ordinary resume's elected replay is refused, the caller's message is not dropped."""

    from cayu.sessions._pending_approval_reader import pending_approval_from_checkpoint

    backend = ("sqlite", str(tmp_path / "sessions.db"), tmp_path)
    _kill_in_subprocess(
        backend,
        mode="ordinary_start_and_approve",
        dies_at="before_send",
        session_id="ordinary-1",
        policy_kind="switchable",
    )

    async def scenario():
        app = _fresh_app(backend, ordinary=True, policy_kind="switchable", deny_now=True)
        try:
            async for _ in app.resume(
                ResumeRequest(
                    session_id="ordinary-1",
                    messages=[Message.text("user", "Keep this caller message.")],
                )
            ):
                pass
            deferred = await app.session_store.load_deferred_interaction_input("ordinary-1")
            checkpoint = await app.session_store.load_checkpoint("ordinary-1")
            approval = pending_approval_from_checkpoint(checkpoint)
            assert deferred is not None
            assert approval is not None
            async for _ in app.recover_tool_approval(
                ToolApprovalRecoveryRequest(
                    session_id="ordinary-1",
                    approval_id=approval.approval_id,
                    tool_round_id=approval.tool_round_id,
                    tool_call_id=approval.tool_call_id,
                    outcome=ToolApprovalRecoveryOutcome.FAILED,
                    message="Not sent before worker died.",
                )
            ):
                pass
            transcript = await app.session_store.load_transcript("ordinary-1")
            return deferred, transcript
        finally:
            await app.aclose()

    deferred, transcript = asyncio.run(scenario())
    assert [
        part.text
        for msg in deferred.source_messages
        for part in msg.content
        if getattr(part, "text", None)
    ] == ["Keep this caller message."]
    rendered = "\n".join(
        part.text for msg in transcript for part in msg.content if getattr(part, "text", None)
    )
    assert "Keep this caller message." in rendered
