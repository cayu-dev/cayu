"""Inbox and review revalidation for paused rounds across execution-profile changes."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    RunRequest,
    Tool,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.approvals import (
    HumanReviewContext,
    InMemoryToolAuthorizationGrantStore,
    InMemoryToolCallPreauthorizationStore,
    PreauthorizedToolCallPolicy,
    ToolApprovalDecision,
    ToolApprovalProfileAdoptionRefused,
    ToolApprovalRequest,
    ToolArgumentReview,
    ToolAuthorizationGrant,
    ToolAuthorizationGrantActor,
    ToolAuthorizationGrantBoundary,
    ToolAuthorizationGrantOrigin,
    ToolAuthorizationGrantPolicy,
    ToolAuthorizationGrantScope,
    ToolAuthorizationGrantScopeKind,
    ToolCallGrantMatcher,
    ToolCallPreauthorization,
    UserInputResponse,
    tool_authorization_grant_id,
)
from cayu.cli import inbox as inbox_cli
from cayu.cli import main
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.messages import MessageRole
from cayu.providers import ModelStreamEvent
from cayu.runtime import _execution_profile_continuation as execution_profile_continuation
from cayu.runtime import _tool_round_executor as tool_round_executor
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.server import BasicAuth, ServerConfig, ServerLifecycleConfig, create_server
from cayu.sessions import InMemorySessionStore
from cayu.storage import SQLiteSessionStore
from cayu.tools import (
    ApprovalFloorToolPolicy,
    TaintAwareToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
)
from cayu.tools.user_input import ASK_USER_TOOL_NAME, UserInputTool
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor


def _identity(name: str, *, version: str = "1") -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:inbox-revalidation:{name}",
        behavior_version=version,
        implementation_version="1",
    )


def _recording_tool(name: str, ran: list[str], *, identity_name: str | None = None) -> Tool:
    class _RecordedTool(Tool):
        execution_profile_identity = _identity(identity_name or name)
        spec = ToolSpec(
            name=name,
            description=f"Run {name}.",
            input_schema={"type": "object", "properties": {"target": {"type": "string"}}},
            effect=ToolEffect.EXTERNAL,
            max_terminal_payload_bytes=1024,
        )

        async def run(self, ctx: Any, args: dict[str, Any]) -> ToolResult:
            ran.append(name)
            return ToolResult(content="ok")

    return _RecordedTool()


class _Provider(ScriptedModelProvider):
    execution_profile_identity = _identity("provider")


class _CountingPolicy(ToolPolicy):
    """Wraps a policy and counts authorize calls."""

    execution_profile_identity = _identity("counting-policy")

    def __init__(self, inner: ToolPolicy) -> None:
        self._inner = inner
        self.calls: int = 0

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        self.calls += 1
        return await self._inner.authorize(request)


class _ExplodingPolicy(ToolPolicy):
    """Raises an exception on a configured tool name during reauthorization."""

    execution_profile_identity = _identity("exploding-policy", version="2")

    def __init__(self, explode_on: str, message: str) -> None:
        self._explode_on = explode_on
        self._message = message

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name == self._explode_on:
            raise RuntimeError(self._message)
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


class _QuestionPolicy(ToolPolicy):
    """Allows or denies a sibling tool depending on ``deny_sibling``."""

    def __init__(self, *, deny_sibling: bool, version: str) -> None:
        self._identity = _identity("question-policy", version=version)
        self._deny_sibling = deny_sibling

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return self._identity

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name == ASK_USER_TOOL_NAME:
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        if self._deny_sibling and request.tool_name == "change_account":
            return ToolPolicyResult(decision=ToolPolicyDecision.DENY, reason="Blocked now.")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


def _taint_policy() -> ToolPolicy:
    taint_policy = TaintAwareToolPolicy(
        taint_sources={"read_mail": ["mail"]},
        protected_tools={"change_account": ["mail"]},
        decision=ToolPolicyDecision.REQUIRE_APPROVAL,
    )
    return ApprovalFloorToolPolicy({"read_mail": "Read mail needs approval."}, taint_policy)


def _taint_app(
    calls: tuple[str, ...],
    ran: list[str],
    *,
    session_store: Any,
    tool_policy: ToolPolicy | None = None,
    human_review_policy: Any = None,
    secret_redactor: SecretRedactor | None = None,
    extra_tools: tuple[Tool, ...] = (),
) -> CayuApp:
    def respond(request: Any) -> list[ModelStreamEvent]:
        if any(message.role is MessageRole.TOOL for message in request.messages):
            return [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]
        return [
            *(
                ModelStreamEvent.tool_call(
                    id=f"call-{idx}",
                    name=name,
                    arguments=(
                        {"question": "Proceed?", "options": ["Yes", "No"]}
                        if name == ASK_USER_TOOL_NAME
                        else {"target": f"item-{idx}"}
                    ),
                )
                for idx, name in enumerate(calls)
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app = CayuApp(
        session_store=session_store,
        enable_logging=False,
        human_review_policy=human_review_policy,
        secret_redactor=secret_redactor,
    )
    app.register_provider(_Provider(response_factory=respond), default=True)
    app.register_agent(
        AgentSpec(name="desk", model="scripted"),
        tools=[
            _recording_tool("read_mail", ran),
            _recording_tool("change_account", ran, identity_name="acct-tool"),
            *extra_tools,
        ],
        tool_policy=_taint_policy() if tool_policy is None else tool_policy,
    )
    return app


async def _pause_under_older_version(
    app: CayuApp, monkeypatch: pytest.MonkeyPatch, *, older_version: str = "0.1.0"
) -> str:
    """Pause a round under an older runtime version before waiting calls propagated taint."""

    monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: older_version)
    original_taint = tool_round_executor._taint_labels_for_source_tool

    def older_taint(agent: Any, name: str, *, policy_result: Any) -> set[str]:
        if policy_result.decision is ToolPolicyDecision.REQUIRE_APPROVAL:
            return set()
        return original_taint(agent, name, policy_result=policy_result)

    with monkeypatch.context() as patched:
        patched.setattr(tool_round_executor, "_taint_labels_for_source_tool", older_taint)
        session_id: str | None = None
        async for event in app.run(
            RunRequest(agent_name="desk", messages=[Message.text("user", "Check mail and update.")])
        ):
            session_id = event.session_id
        assert session_id is not None

    monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.2.0")
    return session_id


def _store_factory(kind: str, tmp_path: Any, request: pytest.FixtureRequest) -> Any:
    if kind == "memory":
        shared = InMemorySessionStore()
        return lambda: shared
    if kind == "sqlite":
        path = tmp_path / "sessions.sqlite"
        return lambda: SQLiteSessionStore(path)
    from tests.core.postgres_contention_support import drop_cayu_tables

    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode

    dsn = request.getfixturevalue("postgres_dsn")
    asyncio.run(drop_cayu_tables(dsn))
    return lambda: PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_matching_vs_mismatched_profile_list_detail_and_review(
    backend: str,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    ran: list[str] = []
    review_policy = ToolArgumentReview(
        {"read_mail": ("target",), "change_account": ("target",)},
        binding_key=b"k" * 32,
        purpose="approvals",
    )
    open_store = _store_factory(backend, tmp_path, request)

    async def seed_matching() -> str:
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.2.0")
        store = open_store()
        app = _taint_app(
            ("read_mail",),
            ran,
            session_store=store,
            human_review_policy=review_policy,
        )
        session_id: str | None = None
        async for event in app.run(
            RunRequest(agent_name="desk", messages=[Message.text("user", "Read mail only.")])
        ):
            session_id = event.session_id
        await app.aclose()
        if hasattr(store, "close"):
            await store.close()
        assert session_id is not None
        return session_id

    async def seed_mismatched() -> str:
        store = open_store()
        app = _taint_app(
            ("read_mail", "change_account"),
            ran,
            session_store=store,
            human_review_policy=review_policy,
        )
        sid = await _pause_under_older_version(app, monkeypatch)
        await app.aclose()
        if hasattr(store, "close"):
            await store.close()
        return sid

    matching_sid = asyncio.run(seed_matching())
    mismatched_sid = asyncio.run(seed_mismatched())

    policy = _taint_policy()
    policy_calls = 0
    original_authorize = policy.authorize

    async def counted_authorize(request: ToolPolicyRequest) -> ToolPolicyResult:
        nonlocal policy_calls
        policy_calls += 1
        return await original_authorize(request)

    monkeypatch.setattr(policy, "authorize", counted_authorize)
    store = open_store()
    app = _taint_app(
        ("read_mail", "change_account"),
        ran,
        session_store=store,
        tool_policy=policy,
        human_review_policy=review_policy,
    )
    checkpoint_reads = 0
    original_load_checkpoint = store.load_checkpoint

    async def counted_load_checkpoint(session_id: str) -> Any:
        nonlocal checkpoint_reads
        checkpoint_reads += 1
        return await original_load_checkpoint(session_id)

    monkeypatch.setattr(store, "load_checkpoint", counted_load_checkpoint)

    server = create_server(
        app,
        config=ServerConfig.local_development(
            lifecycle=ServerLifecycleConfig(
                orphaned_session_reconcile_interval_seconds=None,
                finish_stored_approvals=False,
            )
        ),
    )
    with TestClient(server) as client:
        # List view makes ZERO extra checkpoint reads and ZERO policy calls.
        listed = client.get("/api/inbox")
        assert listed.status_code == 200
        assert checkpoint_reads == 0
        assert policy_calls == 0

        by_session = {entry["session_id"]: entry for entry in listed.json()["items"]}
        matching_item = by_session[matching_sid]
        mismatched_item = by_session[mismatched_sid]

        assert [c["on_grant"] for c in matching_item["approval"]["calls"]] == ["eligible"]
        assert [c["on_grant"] for c in mismatched_item["approval"]["calls"]] == [
            "unchecked",
            "unchecked",
        ]

        # Matching-profile detail view also makes ZERO policy calls.
        matching_detail = client.get(f"/api/inbox/{matching_item['id']}")
        assert matching_detail.status_code == 200
        assert policy_calls == 0
        assert [c["on_grant"] for c in matching_detail.json()["item"]["approval"]["calls"]] == [
            "eligible"
        ]

        # Mismatched-profile detail view revalidates read-only and marks refused call.
        detail = client.get(f"/api/inbox/{mismatched_item['id']}")
        assert detail.status_code == 200
        assert policy_calls > 0
        detail_item = detail.json()["item"]
        assert detail_item["decisions"] == ["approve", "deny"]
        detail_calls = detail_item["approval"]["calls"]
        assert [(c["tool_name"], c["on_grant"]) for c in detail_calls] == [
            ("read_mail", "eligible"),
            ("change_account", "refused"),
        ]
        assert "change_account" in (detail_calls[1]["reason"] or "")

        if hasattr(store, "close"):
            client.portal.call(store.close)  # type: ignore[union-attr]

    # inspect_human_review also marks change_account refused (on a fresh open app).
    async def check_review() -> None:
        review_store = open_store()
        review_app = _taint_app(
            ("read_mail", "change_account"),
            ran,
            session_store=review_store,
            tool_policy=policy,
            human_review_policy=review_policy,
        )
        try:
            view = await review_app.inspect_human_review(
                mismatched_sid,
                context=HumanReviewContext(purpose="approvals", recipient="reviewer"),
            )
            assert [(c.tool_name, c.on_grant) for c in view.calls] == [
                ("read_mail", "eligible"),
                ("change_account", "refused"),
            ]
        finally:
            await review_app.aclose()
            if hasattr(review_store, "close"):
                await review_store.close()

    asyncio.run(check_review())


def test_custom_policy_exception_degrades_to_unchecked_without_500(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    store = InMemorySessionStore()
    review_policy = ToolArgumentReview(
        {"read_mail": ("target",), "change_account": ("target",)},
        binding_key=b"k" * 32,
        purpose="approvals",
    )

    async def seed() -> str:
        app = _taint_app(
            ("read_mail", "change_account"),
            ran,
            session_store=store,
            human_review_policy=review_policy,
        )
        sid = await _pause_under_older_version(app, monkeypatch)
        await app.aclose()
        return sid

    session_id = asyncio.run(seed())
    secret_boom = "internal-policy-boom-never-expose"
    app = _taint_app(
        ("read_mail", "change_account"),
        ran,
        session_store=store,
        tool_policy=_ExplodingPolicy("change_account", secret_boom),
        human_review_policy=review_policy,
    )
    view = asyncio.run(
        app.inspect_human_review(
            session_id,
            context=HumanReviewContext(purpose="approvals", recipient="reviewer"),
        )
    )
    assert [(c.tool_name, c.on_grant) for c in view.calls] == [
        ("read_mail", "eligible"),
        ("change_account", "unchecked"),
    ]

    server = create_server(app, config=ServerConfig.local_development())
    with TestClient(server) as client:
        [item] = client.get("/api/inbox").json()["items"]
        detail = client.get(f"/api/inbox/{item['id']}")
        assert detail.status_code == 200
        assert secret_boom not in detail.text
        detail_calls = detail.json()["item"]["approval"]["calls"]
        assert [(c["tool_name"], c["on_grant"]) for c in detail_calls] == [
            ("read_mail", "eligible"),
            ("change_account", "unchecked"),
        ]


def test_question_item_profile_mismatch_revalidates_sibling_calls(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    store = InMemorySessionStore()
    review_policy = ToolArgumentReview(
        {ASK_USER_TOOL_NAME: ("question",), "change_account": ("target",)},
        binding_key=b"k" * 32,
        purpose="approvals",
    )

    async def seed() -> str:
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.1.0")
        app = _taint_app(
            (ASK_USER_TOOL_NAME, "change_account"),
            ran,
            session_store=store,
            tool_policy=_QuestionPolicy(deny_sibling=False, version="1"),
            human_review_policy=review_policy,
            extra_tools=(UserInputTool(),),
        )
        session_id: str | None = None
        async for event in app.run(
            RunRequest(agent_name="desk", messages=[Message.text("user", "Ask then update.")])
        ):
            session_id = event.session_id
        await app.aclose()
        assert session_id is not None
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.2.0")
        return session_id

    session_id = asyncio.run(seed())

    app = _taint_app(
        (ASK_USER_TOOL_NAME, "change_account"),
        ran,
        session_store=store,
        tool_policy=_QuestionPolicy(deny_sibling=True, version="2"),
        human_review_policy=review_policy,
        extra_tools=(UserInputTool(),),
    )
    view = asyncio.run(
        app.inspect_human_review(
            session_id,
            context=HumanReviewContext(purpose="approvals", recipient="reviewer"),
        )
    )
    assert [(c.tool_name, c.on_grant) for c in view.calls] == [
        (ASK_USER_TOOL_NAME, "eligible"),
        ("change_account", "refused"),
    ]

    server = create_server(app, config=ServerConfig.local_development())
    with TestClient(server) as client:
        [item] = client.get("/api/inbox").json()["items"]
        assert item["kind"] == "question"
        assert [c["on_grant"] for c in item["question_calls"]] == ["unchecked", "unchecked"]

        detail = client.get(f"/api/inbox/{item['id']}")
        assert detail.status_code == 200
        detail_calls = detail.json()["item"]["question_calls"]
        assert [(c["tool_name"], c["on_grant"]) for c in detail_calls] == [
            (ASK_USER_TOOL_NAME, "eligible"),
            ("change_account", "refused"),
        ]
        assert "change_account" in (detail_calls[1]["reason"] or "")


def test_refusal_reason_redacts_registered_secrets(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    store = InMemorySessionStore()

    async def seed() -> None:
        app = _taint_app(
            ("read_mail", "change_account"),
            ran,
            session_store=store,
        )
        await _pause_under_older_version(app, monkeypatch)
        await app.aclose()

    asyncio.run(seed())

    # Register a secret that appears in the refusal reason text; verify it is redacted.
    secret_phrase = "did not cover"
    redactor = SecretRedactor([secret_phrase])
    app = _taint_app(
        ("read_mail", "change_account"),
        ran,
        session_store=store,
        secret_redactor=redactor,
    )
    server = create_server(app, config=ServerConfig.local_development())
    with TestClient(server) as client:
        [item] = client.get("/api/inbox").json()["items"]
        detail = client.get(f"/api/inbox/{item['id']}")
        assert detail.status_code == 200
        assert secret_phrase not in detail.text
        refused = detail.json()["item"]["approval"]["calls"][1]
        assert refused["on_grant"] == "refused"
        assert REDACTED_SECRET in (refused["reason"] or "")


def test_profile_changed_cli_show_deny_and_decided_review(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran: list[str] = []
    store_path = tmp_path / "sessions.sqlite"
    review_policy = ToolArgumentReview(
        {"read_mail": ("target",), "change_account": ("target",)},
        binding_key=b"k" * 32,
        purpose="approvals",
    )

    async def seed() -> str:
        store = SQLiteSessionStore(store_path)
        app = _taint_app(
            ("read_mail", "change_account"),
            ran,
            session_store=store,
            human_review_policy=review_policy,
        )
        sid = await _pause_under_older_version(app, monkeypatch)
        await app.aclose()
        await store.close()
        return sid

    session_id = asyncio.run(seed())

    monkeypatch.setattr(
        inbox_cli,
        "resolve_project",
        lambda target, **_kwargs: SimpleNamespace(
            root=tmp_path, target=target or "app:build", service_target=None
        ),
    )
    monkeypatch.setattr(inbox_cli, "project_context", lambda _root: nullcontext())
    monkeypatch.setattr(
        inbox_cli,
        "build_project_app",
        lambda target, **_kwargs: _taint_app(
            ("read_mail", "change_account"),
            ran,
            session_store=SQLiteSessionStore(store_path),
            human_review_policy=review_policy,
        ),
    )
    assert main(["inbox", "list", "--json"]) == 0
    [listed_item] = json.loads(capsys.readouterr().out)["items"]
    assert [c["on_grant"] for c in listed_item["approval"]["calls"]] == [
        "unchecked",
        "unchecked",
    ]

    assert main(["inbox", "show", listed_item["id"]]) == 0
    shown_out = capsys.readouterr().out
    assert (
        "2. change_account: approval would be refused; deny so the agent can ask again" in shown_out
    )
    assert "2. change_account: runs if approved" not in shown_out
    assert "change_account: refused (deny so the agent can ask again)" in shown_out

    assert main(["inbox", "deny", listed_item["id"], "--reason", "Ask again."]) == 0
    deny_out = capsys.readouterr().out
    assert "runs if approved" not in deny_out
    assert "1. read_mail: denied, doesn't run" in deny_out
    assert "2. change_account: denied, doesn't run" in deny_out

    # DecidedApprovalView does NOT run live policy revalidation.
    counting_policy = _CountingPolicy(_taint_policy())
    store = SQLiteSessionStore(store_path)
    app = _taint_app(
        ("read_mail", "change_account"),
        ran,
        session_store=store,
        tool_policy=counting_policy,
        human_review_policy=review_policy,
    )
    try:
        decided = asyncio.run(
            app.inspect_decided_approval(
                session_id,
                approval_id=listed_item["attention_id"],
                context=HumanReviewContext(purpose="approvals", recipient="reviewer"),
            )
        )
        assert counting_policy.calls == 0
        assert all(c.on_grant != "refused" for c in decided.calls)
    finally:
        asyncio.run(app.aclose())
        asyncio.run(store.close())


def test_settled_state_show_never_prints_runs_if_approved(
    capsys: pytest.CaptureFixture[str],
) -> None:
    settled_state = {
        "id": "item-1",
        "kind": "approval",
        "status": "settled",
        "agent_name": "desk",
        "session_id": "sess-1",
        "past_item": {
            "id": "item-1",
            "kind": "approval",
            "tool_name": "read_mail",
            "approval": {
                "tool_effect": "external",
                "calls": [
                    {
                        "tool_name": "read_mail",
                        "on_grant": "eligible",
                        "reason": "Read mail needs approval.",
                        "planned_runs": [
                            {
                                "tool_name": "exec_helper",
                                "place": "sandbox",
                                "needs_approval": True,
                                "reason": "Runs helper.",
                            }
                        ],
                    },
                    {"tool_name": "change_account", "on_grant": "eligible", "reason": None},
                ],
            },
        },
        "settlement": {"decision": "deny", "reason": "Ask again."},
    }
    inbox_cli._print_state(settled_state)
    out = capsys.readouterr().out
    assert "runs if approved" not in out
    assert "runs exec_helper in sandbox" not in out
    # "settled" is a listing row, so call lines are NOT prefixed with "| " and reasons are single-piped.
    assert any(line.endswith("settled     2 calls") for line in out.splitlines())
    assert any(line.lstrip() == "1. read_mail: denied, doesn't run" for line in out.splitlines())
    assert any(
        line.lstrip() == "2. change_account: denied, doesn't run" for line in out.splitlines()
    )
    assert "|    | " not in out

    # Non-pending state without a settlement decision uses the "calls" listing row (also non-piped).
    superseded_state = {**settled_state, "status": "superseded", "settlement": None}
    inbox_cli._print_state(superseded_state)
    superseded_out = capsys.readouterr().out
    assert "runs if approved" not in superseded_out
    assert any(line.endswith("calls       2 calls") for line in superseded_out.splitlines())
    assert any(line.lstrip() == "1. read_mail: settled" for line in superseded_out.splitlines())


def test_review_reference_matches_across_profile_change_for_user_input_and_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    review_policy = ToolArgumentReview(
        {
            ASK_USER_TOOL_NAME: ("question",),
            "read_mail": ("target",),
            "change_account": ("target",),
        },
        binding_key=b"k" * 32,
        purpose="approvals",
    )
    ctx = HumanReviewContext(purpose="approvals", recipient="reviewer")

    async def exercise_user_input() -> None:
        ran: list[str] = []
        store = InMemorySessionStore()
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.1.0")
        app_old = _taint_app(
            (ASK_USER_TOOL_NAME, "change_account"),
            ran,
            session_store=store,
            tool_policy=_QuestionPolicy(deny_sibling=False, version="1"),
            human_review_policy=review_policy,
            extra_tools=(UserInputTool(),),
        )
        session_id: str | None = None
        async for event in app_old.run(
            RunRequest(agent_name="desk", messages=[Message.text("user", "Ask then update.")])
        ):
            session_id = event.session_id
        await app_old.aclose()
        assert session_id is not None

        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.2.0")
        app_new = _taint_app(
            (ASK_USER_TOOL_NAME, "change_account"),
            ran,
            session_store=store,
            tool_policy=_QuestionPolicy(deny_sibling=False, version="1"),
            human_review_policy=review_policy,
            extra_tools=(UserInputTool(),),
        )
        try:
            view = await app_new.inspect_human_review(session_id, context=ctx)
            assert view.status == "permitted"
            assert view.interaction_id is not None
            assert view.reference is not None
            async for _ in app_new.resolve_user_input(
                UserInputResponse(
                    session_id=session_id,
                    input_id=view.interaction_id,
                    answer="Yes",
                    review_reference=view.reference,
                )
            ):
                pass
            assert ran == ["change_account"]
        finally:
            await app_new.aclose()

    async def exercise_approval() -> None:
        ran: list[str] = []
        store = InMemorySessionStore()
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.1.0")
        app_old = _taint_app(
            ("read_mail",),
            ran,
            session_store=store,
            human_review_policy=review_policy,
        )
        session_id: str | None = None
        async for event in app_old.run(
            RunRequest(agent_name="desk", messages=[Message.text("user", "Read mail.")])
        ):
            session_id = event.session_id
        await app_old.aclose()
        assert session_id is not None

        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.2.0")
        app_new = _taint_app(
            ("read_mail",),
            ran,
            session_store=store,
            human_review_policy=review_policy,
        )
        try:
            view = await app_new.inspect_human_review(session_id, context=ctx)
            assert view.status == "permitted"
            assert view.interaction_id is not None
            assert view.tool_round_id is not None
            assert view.tool_call_id is not None
            assert view.reference is not None
            async for _ in app_new.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id=session_id,
                    approval_id=view.interaction_id,
                    tool_round_id=view.tool_round_id,
                    tool_call_id=view.tool_call_id,
                    decision=ToolApprovalDecision.APPROVE,
                    review_reference=view.reference,
                )
            ):
                pass
            assert ran == ["read_mail"]
        finally:
            await app_new.aclose()

    asyncio.run(exercise_user_input())
    asyncio.run(exercise_approval())


def test_read_only_revalidation_does_not_consume_preauthorization_or_record_grant_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 10, 1, tzinfo=UTC)
    operator = ToolAuthorizationGrantActor(subject="operator")
    review_policy = ToolArgumentReview(
        {"read_mail": ("target",), "change_account": ("target",)},
        binding_key=b"k" * 32,
        purpose="approvals",
    )
    ctx = HumanReviewContext(purpose="approvals", recipient="reviewer")

    async def seed_two_call_pause(store: InMemorySessionStore, *, task_id: str | None) -> str:
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.1.0")
        ran: list[str] = []
        app = _taint_app(
            ("read_mail", "change_account"),
            ran,
            session_store=store,
            tool_policy=ApprovalFloorToolPolicy({"read_mail": "Read mail needs approval."}),
            human_review_policy=review_policy,
        )
        session_id: str | None = None
        async for event in app.run(
            RunRequest(
                agent_name="desk",
                messages=[Message.text("user", "Read mail and update.")],
            )
        ):
            session_id = event.session_id
        await app.aclose()
        assert session_id is not None
        if task_id is not None:
            saved = await store.load(session_id)
            assert saved is not None
            store._sessions[session_id] = saved.model_copy(
                update={"metadata": {**saved.metadata, "cayu:task_id": task_id}}
            )
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.2.0")
        return session_id

    # Part A: PreauthorizedToolCallPolicy must stay unconsumed across detail and human review reads.
    preauth_store = InMemoryToolCallPreauthorizationStore()
    mem_store_a = InMemorySessionStore()
    session_a = asyncio.run(seed_two_call_pause(mem_store_a, task_id="task-1"))
    asyncio.run(
        preauth_store.issue(
            ToolCallPreauthorization.for_call(
                preauthorization_id="pre-1",
                task_id="task-1",
                tool_name="change_account",
                arguments={"target": "item-1"},
                authorized_by=operator,
                created_at=now,
            )
        )
    )

    class _RequireAccountApproval(ToolPolicy):
        execution_profile_identity = _identity("require-account-approval")

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            if request.tool_name == "change_account":
                return ToolPolicyResult(
                    decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                    reason="Account changes need approval or a grant.",
                )
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    preauth_policy = ApprovalFloorToolPolicy(
        {"read_mail": "Read mail needs approval."},
        PreauthorizedToolCallPolicy(
            store=preauth_store,
            tools=["change_account"],
            then=_RequireAccountApproval(),
            clock=lambda: now,
        ),
    )
    app_a = _taint_app(
        ("read_mail", "change_account"),
        [],
        session_store=mem_store_a,
        tool_policy=preauth_policy,
        human_review_policy=review_policy,
    )
    view_a = asyncio.run(app_a.inspect_human_review(session_a, context=ctx))
    assert [(c.tool_name, c.on_grant) for c in view_a.calls] == [
        ("read_mail", "eligible"),
        ("change_account", "eligible"),
    ]
    preauth_after_review = asyncio.run(preauth_store.get("pre-1"))
    assert preauth_after_review is not None and preauth_after_review.use is None

    server_a = create_server(app_a, config=ServerConfig.local_development())
    with TestClient(server_a) as client:
        [item] = client.get("/api/inbox").json()["items"]
        detail = client.get(f"/api/inbox/{item['id']}")
        assert detail.status_code == 200
        assert [
            (c["tool_name"], c["on_grant"]) for c in detail.json()["item"]["approval"]["calls"]
        ] == [
            ("read_mail", "eligible"),
            ("change_account", "eligible"),
        ]
    preauth_after_detail = asyncio.run(preauth_store.get("pre-1"))
    assert preauth_after_detail is not None and preauth_after_detail.use is None

    # Part B: ToolAuthorizationGrantPolicy must record zero grant uses across detail and review reads.
    grant_store = InMemoryToolAuthorizationGrantStore()
    mem_store_b = InMemorySessionStore()
    session_b = asyncio.run(seed_two_call_pause(mem_store_b, task_id=None))
    loaded_b = asyncio.run(mem_store_b.load(session_b))
    assert loaded_b is not None

    grant_id = tool_authorization_grant_id(session_id=loaded_b.id, approval_id="earlier-approval")

    async def seed_grant() -> None:
        await grant_store.stage(
            ToolAuthorizationGrant(
                grant_id=grant_id,
                policy_id="account-grants",
                tool_name="change_account",
                matcher=ToolCallGrantMatcher(kind="tool_call"),
                scope=ToolAuthorizationGrantScope(
                    kind=ToolAuthorizationGrantScopeKind.SESSION, id=loaded_b.id
                ),
                boundary=ToolAuthorizationGrantBoundary(agent_name="desk"),
                origin=ToolAuthorizationGrantOrigin(
                    session_id=loaded_b.id,
                    session_instance_id=loaded_b.instance_id,
                    approval_id="earlier-approval",
                    tool_round_id="earlier-round",
                    tool_call_id="earlier-call",
                ),
                resolution_request_digests=("sha256:earlier",),
                created_at=now,
                lifetime_seconds=600,
                expires_at=now + timedelta(minutes=10),
            )
        )
        await grant_store.activate(grant_id, resolved_by=operator, activated_at=now)

    asyncio.run(seed_grant())
    grant_policy = ApprovalFloorToolPolicy(
        {"read_mail": "Read mail needs approval."},
        ToolAuthorizationGrantPolicy(
            policy_id="account-grants",
            store=grant_store,
            grantable={"change_account": "tool_call"},
            then=_RequireAccountApproval(),
            clock=lambda: now,
        ),
    )
    app_b = _taint_app(
        ("read_mail", "change_account"),
        [],
        session_store=mem_store_b,
        tool_policy=grant_policy,
        human_review_policy=review_policy,
    )
    view_b = asyncio.run(app_b.inspect_human_review(session_b, context=ctx))
    assert [(c.tool_name, c.on_grant) for c in view_b.calls] == [
        ("read_mail", "eligible"),
        ("change_account", "eligible"),
    ]
    assert asyncio.run(grant_store.list_uses(grant_id)) == ()

    server_b = create_server(app_b, config=ServerConfig.local_development())
    with TestClient(server_b) as client:
        [item] = client.get("/api/inbox").json()["items"]
        detail = client.get(f"/api/inbox/{item['id']}")
        assert detail.status_code == 200
        assert [
            (c["tool_name"], c["on_grant"]) for c in detail.json()["item"]["approval"]["calls"]
        ] == [
            ("read_mail", "eligible"),
            ("change_account", "eligible"),
        ]
    assert asyncio.run(grant_store.list_uses(grant_id)) == ()


def test_removed_environment_degrades_to_unchecked_without_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[str] = []
    store = InMemorySessionStore()
    review_policy = ToolArgumentReview(
        {"read_mail": ("target",), "change_account": ("target",)},
        binding_key=b"k" * 32,
        purpose="approvals",
    )
    ctx = HumanReviewContext(purpose="approvals", recipient="reviewer")

    async def seed_with_env() -> str:
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.1.0")
        app = _taint_app(
            ("read_mail", "change_account"),
            ran,
            session_store=store,
            human_review_policy=review_policy,
        )
        app.register_environment(Environment(EnvironmentSpec(name="retired-env")))
        session_id: str | None = None
        async for event in app.run(
            RunRequest(
                agent_name="desk",
                messages=[Message.text("user", "Check mail and update.")],
                environment_name="retired-env",
            )
        ):
            session_id = event.session_id
        await app.aclose()
        assert session_id is not None
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.2.0")
        return session_id

    session_id = asyncio.run(seed_with_env())

    # Reopen without registering "retired-env": list, detail, and review all degrade to unchecked.
    app = _taint_app(
        ("read_mail", "change_account"),
        ran,
        session_store=store,
        human_review_policy=review_policy,
    )
    view = asyncio.run(app.inspect_human_review(session_id, context=ctx))
    assert view.status == "permitted"
    assert [(c.tool_name, c.on_grant) for c in view.calls] == [
        ("read_mail", "unchecked"),
        ("change_account", "unchecked"),
    ]
    # Stranded approval review preparation must also never raise KeyError for a removed environment.
    loaded_session = asyncio.run(store.load(session_id))
    loaded_checkpoint = asyncio.run(store.load_checkpoint(session_id))
    assert loaded_session is not None
    check = app._recovery_coordinator.require_tool_approval_review
    prepared = asyncio.run(check.prepare(loaded_session, loaded_checkpoint))
    assert view.interaction_id is not None
    assert view.tool_round_id is not None
    assert view.tool_call_id is not None
    assert view.reference is not None
    prepared(
        ToolApprovalRequest(
            session_id=session_id,
            approval_id=view.interaction_id,
            tool_round_id=view.tool_round_id,
            tool_call_id=view.tool_call_id,
            decision=ToolApprovalDecision.DENY,
            review_reference=view.reference,
        ),
        loaded_session,
        loaded_checkpoint,
    )

    server = create_server(app, config=ServerConfig.local_development())
    with TestClient(server) as client:
        listed = client.get("/api/inbox")
        assert listed.status_code == 200
        [item] = listed.json()["items"]
        assert [c["on_grant"] for c in item["approval"]["calls"]] == ["unchecked", "unchecked"]

        detail = client.get(f"/api/inbox/{item['id']}")
        assert detail.status_code == 200
        assert [c["on_grant"] for c in detail.json()["item"]["approval"]["calls"]] == [
            "unchecked",
            "unchecked",
        ]


def test_inbox_list_with_review_purpose_skips_revalidation_and_event_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[str] = []
    store = InMemorySessionStore()
    review_policy = ToolArgumentReview(
        {"read_mail": ("target",), "change_account": ("target",)},
        binding_key=b"k" * 32,
        purpose="approvals",
    )

    async def seed() -> None:
        app = _taint_app(
            ("read_mail", "change_account"),
            ran,
            session_store=store,
            human_review_policy=review_policy,
        )
        await _pause_under_older_version(app, monkeypatch)
        await app.aclose()

    asyncio.run(seed())

    policy = _taint_policy()
    policy_calls = 0
    original_authorize = policy.authorize

    async def counted_authorize(request: ToolPolicyRequest) -> ToolPolicyResult:
        nonlocal policy_calls
        policy_calls += 1
        return await original_authorize(request)

    monkeypatch.setattr(policy, "authorize", counted_authorize)

    event_reads = 0
    original_load_events = store.load_events

    async def counted_load_events(session_id: str) -> Any:
        nonlocal event_reads
        event_reads += 1
        return await original_load_events(session_id)

    monkeypatch.setattr(store, "load_events", counted_load_events)

    app = _taint_app(
        ("read_mail", "change_account"),
        ran,
        session_store=store,
        tool_policy=policy,
        human_review_policy=review_policy,
    )
    server = create_server(
        app,
        config=ServerConfig.protected(
            BasicAuth(username="reviewer", password="test-password"),
            lifecycle=ServerLifecycleConfig(
                orphaned_session_reconcile_interval_seconds=None,
                finish_stored_approvals=False,
            ),
        ),
    )
    with TestClient(server) as client:
        listed = client.get(
            "/api/inbox",
            params={"review_purpose": "approvals"},
            auth=("reviewer", "test-password"),
        )
        assert listed.status_code == 200
        assert policy_calls == 0
        assert event_reads == 0
        [item] = listed.json()["items"]
        assert item["review"] is not None
        assert item["review"]["calls"] == 2
        assert [c["on_grant"] for c in item["approval"]["calls"]] == ["unchecked", "unchecked"]


def test_sampled_grant_dry_run_revalidation_matches_live_adoption_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 10, 1, tzinfo=UTC)
    operator = ToolAuthorizationGrantActor(subject="operator")
    review_policy = ToolArgumentReview(
        {"read_mail": ("target",), "change_account": ("target",)},
        binding_key=b"k" * 32,
        purpose="approvals",
    )
    ctx = HumanReviewContext(purpose="approvals", recipient="reviewer")
    store = InMemorySessionStore()

    async def seed() -> str:
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.1.0")
        app = _taint_app(
            ("read_mail", "change_account"),
            [],
            session_store=store,
            tool_policy=ApprovalFloorToolPolicy({"read_mail": "Read mail needs approval."}),
            human_review_policy=review_policy,
        )
        session_id: str | None = None
        async for event in app.run(
            RunRequest(
                agent_name="desk",
                messages=[Message.text("user", "Read mail and update.")],
            )
        ):
            session_id = event.session_id
        await app.aclose()
        assert session_id is not None
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.2.0")
        return session_id

    session_id = asyncio.run(seed())
    loaded = asyncio.run(store.load(session_id))
    assert loaded is not None

    grant_store = InMemoryToolAuthorizationGrantStore()
    grant_id = tool_authorization_grant_id(
        session_id=loaded.id, approval_id="earlier-sampled-approval"
    )

    async def seed_sampled_grant() -> None:
        await grant_store.stage(
            ToolAuthorizationGrant(
                grant_id=grant_id,
                policy_id="account-grants",
                tool_name="change_account",
                matcher=ToolCallGrantMatcher(kind="tool_call"),
                scope=ToolAuthorizationGrantScope(
                    kind=ToolAuthorizationGrantScopeKind.SESSION, id=loaded.id
                ),
                boundary=ToolAuthorizationGrantBoundary(agent_name="desk"),
                origin=ToolAuthorizationGrantOrigin(
                    session_id=loaded.id,
                    session_instance_id=loaded.instance_id,
                    approval_id="earlier-sampled-approval",
                    tool_round_id="earlier-round",
                    tool_call_id="earlier-call",
                ),
                resolution_request_digests=("sha256:earlier",),
                created_at=now,
                lifetime_seconds=600,
                expires_at=now + timedelta(minutes=10),
                sampled_review_rate_bps=10_000,
            )
        )
        await grant_store.activate(grant_id, resolved_by=operator, activated_at=now)

    asyncio.run(seed_sampled_grant())

    class _RequireAccountApproval(ToolPolicy):
        execution_profile_identity = _identity("require-account-approval-sampled")

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            if request.tool_name == "change_account":
                return ToolPolicyResult(
                    decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                    reason="Account changes need approval or a grant.",
                )
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    def build_reopened_app() -> CayuApp:
        return _taint_app(
            ("read_mail", "change_account"),
            [],
            session_store=store,
            tool_policy=ApprovalFloorToolPolicy(
                {"read_mail": "Read mail needs approval."},
                ToolAuthorizationGrantPolicy(
                    policy_id="account-grants",
                    store=grant_store,
                    grantable={"change_account": "tool_call"},
                    then=_RequireAccountApproval(),
                    clock=lambda: now,
                ),
            ),
            human_review_policy=review_policy,
        )

    app = build_reopened_app()
    view = asyncio.run(app.inspect_human_review(session_id, context=ctx))
    assert view.status == "permitted"
    assert [(c.tool_name, c.on_grant) for c in view.calls] == [
        ("read_mail", "eligible"),
        ("change_account", "refused"),
    ]
    assert asyncio.run(grant_store.list_uses(grant_id)) == ()

    server = create_server(app, config=ServerConfig.local_development())
    with TestClient(server) as client:
        [item] = client.get("/api/inbox").json()["items"]
        detail = client.get(f"/api/inbox/{item['id']}")
        assert detail.status_code == 200
        assert [
            (c["tool_name"], c["on_grant"]) for c in detail.json()["item"]["approval"]["calls"]
        ] == [
            ("read_mail", "eligible"),
            ("change_account", "refused"),
        ]
    assert asyncio.run(grant_store.list_uses(grant_id)) == ()

    # Live approval adoption refuses with ToolApprovalProfileAdoptionRefused (never HumanReviewConflict),
    # and denying with the inspected review_reference settles cleanly without HumanReviewConflict.
    async def verify_live_adoption_and_denial() -> None:
        from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
        from cayu.execution_profiles import (
            ExecutionProfileAdoptionIntent,
            ExecutionProfileAuthorityDecision,
            ExecutionProfilePolicyAction,
            ExecutionProfilePolicyResult,
        )
        from cayu.runtime.execution_profiles import ExecutionProfilePolicy

        class _AdoptAllPolicy(ExecutionProfilePolicy):
            @property
            def identity(self) -> str:
                return "tests:adopt-all-sampled:1"

            async def decide(self, request: Any) -> ExecutionProfilePolicyResult:
                return ExecutionProfilePolicyResult(
                    action=ExecutionProfilePolicyAction.ADOPT,
                    reason="Test adoption.",
                    authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
                )

        adopt_app = CayuApp(
            session_store=store,
            enable_logging=False,
            human_review_policy=review_policy,
            execution_profile_policy=_AdoptAllPolicy(),
        )
        adopt_app.register_provider(
            _Provider(
                response_factory=lambda _req: [
                    ModelStreamEvent.text_delta("Done."),
                    ModelStreamEvent.completed(),
                ]
            ),
            default=True,
        )
        adopt_app.register_agent(
            AgentSpec(name="desk", model="scripted"),
            tools=[
                _recording_tool("read_mail", []),
                _recording_tool("change_account", [], identity_name="acct-tool"),
            ],
            tool_policy=ApprovalFloorToolPolicy(
                {"read_mail": "Read mail needs approval."},
                ToolAuthorizationGrantPolicy(
                    policy_id="account-grants",
                    store=grant_store,
                    grantable={"change_account": "tool_call"},
                    then=_RequireAccountApproval(),
                    clock=lambda: now,
                ),
            ),
        )
        try:
            assert view.interaction_id is not None
            assert view.tool_round_id is not None
            assert view.tool_call_id is not None
            assert view.reference is not None
            with pytest.raises(ToolApprovalProfileAdoptionRefused):
                async for _ in adopt_app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id=session_id,
                        approval_id=view.interaction_id,
                        tool_round_id=view.tool_round_id,
                        tool_call_id=view.tool_call_id,
                        decision=ToolApprovalDecision.APPROVE,
                        review_reference=view.reference,
                        profile_adoption=ExecutionProfileAdoptionIntent(
                            idempotency_key="adopt-sampled-1",
                            reason="Test sampled adoption.",
                            requested_by=ResolutionActor(
                                subject="operator", source=ResolutionActorSource.REQUEST
                            ),
                        ),
                    )
                ):
                    pass
            async for _ in adopt_app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id=session_id,
                    approval_id=view.interaction_id,
                    tool_round_id=view.tool_round_id,
                    tool_call_id=view.tool_call_id,
                    decision=ToolApprovalDecision.DENY,
                    review_reference=view.reference,
                )
            ):
                pass
        finally:
            await adopt_app.aclose()

    asyncio.run(verify_live_adoption_and_denial())
