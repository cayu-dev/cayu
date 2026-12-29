"""Orphan reconciliation completes a lost worker's stored final answer.

When a worker dies after the model's final answer (plain text, validated
structured output, or a completing tool result) is already durable and before
the session reaches ``completed``, orphan reconciliation finishes the turn and
commits ``completed`` instead of interrupting the attempt and forcing callers
such as ``run_once`` to pay for another model call. Every guard condition
preserves today's interrupted, abandoned, or refused outcome.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from pydantic import SecretStr

from cayu import (
    AgentSpec,
    CayuApp,
    Event,
    EventType,
    Message,
    RunRequest,
    SessionStatus,
)
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetWindow, ModelPrice, PriceBook, RunLimits
from cayu.context.structured_output import (
    STRUCTURED_OUTPUT_TOOL_NAME,
    StructuredOutputSpec,
    StructuredOutputStrategy,
)
from cayu.environments import (
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    EnvironmentSpec,
)
from cayu.environments.bindings import SyncBinding
from cayu.observability.events import EventSink
from cayu.observability.hooks import RuntimeHook, RuntimeHookContext
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime.loop_policies import BeforeStopContext, BeforeStopDecision, LoopPolicy
from cayu.runtime.public_authority import (
    PublicAuthorityAliasCodec,
    PublicAuthorityAliasKeyring,
)
from cayu.runtime.session_steering import StopAfterCurrentToolRoundRequest
from cayu.runtime.tool_completion import ToolCompletionPolicy
from cayu.sessions import (
    EnqueueSessionMessageRequest,
    EventQuery,
    IncompleteSessionRecoveryAction,
    InMemorySessionStore,
    InterruptSessionRequest,
    SessionExecutionConfig,
    SessionMessageDeliveryMode,
    run_once,
    run_once_attempt_id,
)
from cayu.sessions.messaging import SessionQueuedMessagesPending
from cayu.storage import (
    PostgresSessionStore,
    PostgresTaskStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
)
from cayu.tasks import TaskCreate, run_task_worker
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces import LocalWorkspace

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
    "additionalProperties": False,
}
_ALIAS_KEYRING = PublicAuthorityAliasKeyring(
    active_key_id="test",
    keys={"test": SecretStr(base64.urlsafe_b64encode(b"k" * 32).decode().rstrip("="))},
)


def _identity(name: str, *, version: str = "1") -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:orphan-final-answer:{name}",
        behavior_version=version,
        implementation_version=version,
    )


def _model_calls(folder: Path) -> int:
    calls = folder / "calls"
    return len(calls.read_text().split()) if calls.exists() else 0


class _FinishTool(Tool):
    spec = ToolSpec(
        name="finish",
        description="Complete the run with a structured payload.",
        input_schema={"type": "object", "properties": {"value": {"type": "integer"}}},
        effect=ToolEffect.NONE,
        max_terminal_payload_bytes=4096,
        execution_profile_identity=_identity("finish"),
    )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content=json.dumps({"finished": args.get("value", 1)}))


class _CheckPolicy(LoopPolicy):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("loop-policy")

    async def before_stop(self, context: BeforeStopContext) -> BeforeStopDecision:
        return BeforeStopDecision.complete()


class _RecordingHook(RuntimeHook):
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("hook")

    async def after_session_completed(self, context: RuntimeHookContext) -> None:
        with (self._folder / "hooks").open("a") as log:
            log.write(f"completed:{context.session.id}\n")

    async def after_session_interrupted(self, context: RuntimeHookContext) -> None:
        with (self._folder / "hooks").open("a") as log:
            log.write(f"interrupted:{context.session.id}\n")


class _ScriptedProvider(ModelProvider):
    name = "scripted"
    supports_native_structured_output = True

    def __init__(self, options: dict[str, Any]) -> None:
        self._options = options
        self._folder = Path(options["folder"])
        self._identity = _identity("provider", version=options.get("provider_version", "1"))

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return self._identity

    async def stream(self, request: Any):
        with (self._folder / "calls").open("a") as log:
            log.write("call\n")
        first = _model_calls(self._folder) == 1
        kind = self._options["kind"]
        if first and self._options.get("dies_at") == "before_answer":
            os._exit(9)
        usage = self._options.get("usage")
        if kind == "text":
            yield ModelStreamEvent.text_delta("final answer")
            completed_payload: dict[str, Any] = {"finish_reason": "stop"}
            if usage is not None:
                completed_payload["usage"] = usage
            yield ModelStreamEvent.completed(completed_payload)
            return
        if kind == "structured_tool":
            payload = (
                {"wrong": "shape"}
                if first and self._options.get("invalid_output")
                else {"answer": 42}
            )
            if first and self._options.get("plain_text_for_tool_output"):
                yield ModelStreamEvent.text_delta("not a tool call")
                yield ModelStreamEvent.completed({"finish_reason": "stop"})
                return
            yield ModelStreamEvent.tool_call(
                id="call-structured-1",
                name=STRUCTURED_OUTPUT_TOOL_NAME,
                arguments={"output": payload},
            )
            finish_reason = self._options.get("finish_reason", "tool_calls")
            yield ModelStreamEvent.completed({"finish_reason": finish_reason})
            return
        if kind == "structured_native":
            if self._options.get("native_text") is not None:
                text = self._options["native_text"]
            else:
                text = (
                    "not valid json"
                    if first and self._options.get("invalid_output")
                    else json.dumps({"answer": 42})
                )
            yield ModelStreamEvent.text_delta(text)
            yield ModelStreamEvent.completed({"finish_reason": "stop"})
            return
        if kind == "tool_completion":
            yield ModelStreamEvent.tool_call(
                id="call-finish-1",
                name="finish",
                arguments={"value": 7},
            )
            finish_reason = self._options.get("finish_reason", "tool_calls")
            yield ModelStreamEvent.completed({"finish_reason": finish_reason})
            return
        raise AssertionError(f"Unknown test kind: {kind}")


class _KillSink(EventSink):
    def __init__(self, dies_at: str | None) -> None:
        self._dies_at = dies_at

    async def emit(self, event: Event) -> None:
        if self._dies_at is not None and str(event.type) == self._dies_at:
            os._exit(9)


def _install_store_kill_hook(
    store: Any, dies_at: str | None, *, on_before_exit: Any | None = None
) -> None:
    from cayu.sessions._invocation_lifecycle import SettleInvocationCommand

    store_type = type(store)
    if dies_at == "staged":
        original = store_type.complete_model_completion_stage

        async def complete_then_die(self: Any, *args: Any, **kwargs: Any) -> Any:
            await original(self, *args, **kwargs)
            os._exit(9)

        store_type.complete_model_completion_stage = complete_then_die
    elif dies_at == "before_completed":
        original_pub = store_type.publish_interaction_transition
        original_cmd = store_type.apply_invocation_lifecycle_command

        async def die_before_completed(self: Any, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("to_status") is SessionStatus.COMPLETED:
                os._exit(9)
            return await original_pub(self, *args, **kwargs)

        async def die_before_completed_cmd(
            self: Any, command: Any, *args: Any, **kwargs: Any
        ) -> Any:
            if (
                isinstance(command, SettleInvocationCommand)
                and command.transition.to_status is SessionStatus.COMPLETED
            ):
                os._exit(9)
            return await original_cmd(self, command, *args, **kwargs)

        store_type.publish_interaction_transition = die_before_completed
        store_type.apply_invocation_lifecycle_command = die_before_completed_cmd
    elif dies_at == "after_completed_commit":
        original_pub = store_type.publish_interaction_transition
        original_cmd = store_type.apply_invocation_lifecycle_command

        async def die_after_completed_commit(self: Any, *args: Any, **kwargs: Any) -> Any:
            result = await original_pub(self, *args, **kwargs)
            if kwargs.get("to_status") is SessionStatus.COMPLETED:
                if on_before_exit is not None:
                    await on_before_exit()
                os._exit(9)
            return result

        async def die_after_completed_cmd(
            self: Any, command: Any, *args: Any, **kwargs: Any
        ) -> Any:
            result = await original_cmd(self, command, *args, **kwargs)
            if (
                isinstance(command, SettleInvocationCommand)
                and command.transition.to_status is SessionStatus.COMPLETED
            ):
                if on_before_exit is not None:
                    await on_before_exit()
                os._exit(9)
            return result

        store_type.publish_interaction_transition = die_after_completed_commit
        store_type.apply_invocation_lifecycle_command = die_after_completed_cmd


class _CustomFactory(EnvironmentFactory):
    secret_resolution_scope = "static"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("custom-factory")

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        env = Environment(
            EnvironmentSpec(
                name=request.environment_name,
                execution_profile_identity=_identity("custom-factory-env"),
            )
        )
        return EnvironmentFactoryResult(environment=env)


def _build_request(options: dict[str, Any]) -> RunRequest:
    kind = options["kind"]
    structured_output = None
    tool_completion = None
    if kind == "structured_tool":
        structured_output = StructuredOutputSpec(
            name="answer_result",
            json_schema=options.get("json_schema", ANSWER_SCHEMA),
            strategy=StructuredOutputStrategy.TOOL,
        )
    elif kind == "structured_native":
        structured_output = StructuredOutputSpec(
            name="answer_result",
            json_schema=options.get("json_schema", ANSWER_SCHEMA),
            strategy=StructuredOutputStrategy.NATIVE,
        )
    elif kind == "tool_completion":
        tool_completion = ToolCompletionPolicy(tool_names=("finish",))
    agent_name = options.get("agent_name", "worker")
    request_loop_policies = (_CheckPolicy(),) if options.get("policy_scope") == "request" else ()
    max_total_tokens = options.get("max_total_tokens")
    limits = (
        RunLimits(max_total_tokens=max_total_tokens)
        if max_total_tokens is not None
        else RunLimits()
    )
    budget_cap = options.get("budget_cap_usd")
    budget_action = options.get("budget_action", "interrupt")
    request_budget_limits = (
        (
            BudgetLimit(
                scope="session",
                max_estimated_cost=Decimal(budget_cap),
                window=BudgetWindow.all_time(),
                pricing=_budget_price_book(),
                action=budget_action,
            ),
        )
        if budget_cap is not None and options.get("budget_scope") == "request"
        else ()
    )
    return RunRequest(
        agent_name=agent_name,
        session_id=options["session"],
        messages=[Message.text("user", "Produce the answer.")],
        structured_output=structured_output,
        tool_completion=tool_completion,
        loop_policies=request_loop_policies,
        limits=limits,
        budget_limits=request_budget_limits,
    )


def _budget_price_book() -> PriceBook:
    return PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="scripted",
                model="scripted-model",
                input_per_million=Decimal("1000"),
                output_per_million=Decimal("1000"),
            ),
        )
    )


def _build_app(
    store: Any,
    options: dict[str, Any],
    *,
    task_store: Any | None = None,
    dies_at: str | None = None,
) -> CayuApp:
    folder = Path(options["folder"])
    agent_name = options.get("agent_name", "worker")
    policy_scope = options.get("policy_scope")
    secret_value = options.get("secret_value")
    redactor = SecretRedactor([secret_value]) if secret_value is not None else None
    budget_cap = options.get("budget_cap_usd")
    budget_action = options.get("budget_action", "interrupt")
    policy_limits: list[BudgetLimit] = []
    if budget_cap is not None and options.get("budget_scope") == "policy":
        policy_limits.append(
            BudgetLimit(
                scope="agent",
                key=agent_name,
                max_estimated_cost=Decimal(budget_cap),
                window=BudgetWindow.all_time(),
                pricing=_budget_price_book(),
                action=budget_action,
            )
        )
    if options.get("mixed_notify_and_interrupt_budget"):
        policy_limits.extend(
            [
                BudgetLimit(
                    scope="agent",
                    key=agent_name,
                    max_estimated_cost=Decimal("0.001"),
                    window=BudgetWindow.all_time(),
                    pricing=_budget_price_book(),
                    action="notify",
                ),
                BudgetLimit(
                    scope="agent",
                    key=agent_name,
                    max_estimated_cost=Decimal("0.002"),
                    window=BudgetWindow.all_time(),
                    pricing=_budget_price_book(),
                    action="interrupt",
                ),
            ]
        )
    budget_policy = BudgetPolicy(limits=tuple(policy_limits)) if policy_limits else None
    app = CayuApp(
        session_store=store,
        task_store=task_store,
        event_sinks=[_KillSink(dies_at)] if dies_at is not None else [],
        loop_policies=(_CheckPolicy(),) if policy_scope == "app" else (),
        runtime_hooks=[_RecordingHook(folder)],
        budget_policy=budget_policy,
        secret_redactor=redactor,
        public_authority_alias_keyring=_ALIAS_KEYRING,
        enable_logging=False,
        session_execution=SessionExecutionConfig(
            lease_seconds=60,
            heartbeat_interval_seconds=10,
        ),
    )
    app.register_provider(_ScriptedProvider(options), default=True)
    if options.get("with_custom_factory"):
        app.register_environment_factory(
            EnvironmentSpec(
                name="custom-box",
                execution_profile_identity=_identity("custom-factory-spec"),
            ),
            _CustomFactory(),
            default=True,
        )
    elif options.get("with_sync_binding"):
        source_dir = folder / "workspace_src"
        target_dir = folder / "workspace_dst"
        source_dir.mkdir(exist_ok=True)
        target_dir.mkdir(exist_ok=True)
        (source_dir / "note.txt").write_text("hello")
        env = Environment(
            EnvironmentSpec(
                name="synced",
                execution_profile_identity=_identity("synced-env"),
            ),
            workspace=LocalWorkspace(source_dir),
            binding=SyncBinding(
                target_workspace=LocalWorkspace(target_dir),
                sync_back="always",
            ),
        )
        app.register_environment(env, default=True)
    elif options.get("with_environment"):
        env = Environment(
            EnvironmentSpec(
                name="box",
                execution_profile_identity=_identity("box-env"),
            )
        )
        app.register_environment(env, default=True)
    app.register_agent(
        AgentSpec(
            name=agent_name,
            model="scripted-model",
            system_prompt=options.get("system_prompt", "Answer concisely."),
        ),
        tools=[_FinishTool()],
        loop_policies=(_CheckPolicy(),) if policy_scope == "agent" else (),
    )
    return app


async def _run_worker_action(options: dict[str, Any]) -> dict[str, Any]:
    folder = Path(options["folder"])
    dsn = options.get("dsn")
    alias_codec = PublicAuthorityAliasCodec(_ALIAS_KEYRING)
    store = (
        SQLiteSessionStore(folder / "sessions.db", public_authority_alias_codec=alias_codec)
        if dsn is None
        else PostgresSessionStore(
            dsn, min_size=1, max_size=3, public_authority_alias_codec=alias_codec
        )
    )
    task_store = (
        None
        if not options.get("attached_task")
        else SQLiteTaskStore(folder / "tasks.db")
        if dsn is None
        else PostgresTaskStore(dsn, min_size=1, max_size=3)
    )
    dies_at = options.get("dies_at")
    app_box: list[CayuApp] = []

    async def shorten_claim() -> None:
        from tests.lost_worker_lease import end_recovery_claim_soon

        if app_box:
            await end_recovery_claim_soon(app_box[0], options["session"])

    _install_store_kill_hook(store, dies_at, on_before_exit=shorten_claim)
    app = _build_app(store, options, task_store=task_store, dies_at=dies_at)
    app_box.append(app)
    try:
        action = options["action"]
        if action == "run":
            request = _build_request(options)
            await run_once(app, request, attempts=options.get("attempts", 1))
        elif action == "run_attached_task":
            assert task_store is not None
            await app.create_task(TaskCreate(task_id=f"task-{options['session']}", type="work"))

            async def handler(worker_app: CayuApp, task: Any, worker_id: str) -> None:
                req = _build_request(options).model_copy(
                    update={
                        "task_id": task.id,
                        "task_worker_id": worker_id,
                        "task_lease_expires_at": task.lease_expires_at,
                    }
                )
                async for _ in worker_app.run(req):
                    pass

            await run_task_worker(
                app,
                task_store,
                handler,
                worker_id="lost-worker",
                lease_seconds=3600,
                max_tasks=1,
                reclaim=False,
            )
        elif action == "reconcile_and_die":
            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        else:
            raise AssertionError(f"Unknown worker action: {action}")
        return {"finished": True}
    finally:
        await app.aclose()
        if task_store is not None:
            await task_store.close()
        await store.close()


def _spawn_until_dead(options: dict[str, Any]) -> None:
    command = [
        sys.executable,
        "-m",
        "tests.core.test_orphan_recovery_stored_final_answer",
        json.dumps(options),
    ]
    proc = subprocess.run(
        command,
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert proc.returncode == 9, (proc.stdout, proc.stderr)


@pytest.fixture(params=["sqlite", "postgres"])
def env(request: pytest.FixtureRequest, tmp_path: Path) -> SimpleNamespace:
    dsn = request.getfixturevalue("postgres_dsn") if request.param == "postgres" else None
    if dsn is not None:
        request.getfixturevalue("migrated_postgres_url")
    session_id = f"orphan-answer-{uuid4().hex}"

    def open_store() -> Any:
        alias_codec = PublicAuthorityAliasCodec(_ALIAS_KEYRING)
        return (
            SQLiteSessionStore(tmp_path / "sessions.db", public_authority_alias_codec=alias_codec)
            if dsn is None
            else PostgresSessionStore(
                dsn, min_size=1, max_size=3, public_authority_alias_codec=alias_codec
            )
        )

    def base_options(**extra: Any) -> dict[str, Any]:
        return {
            "folder": str(tmp_path),
            "dsn": dsn,
            "session": session_id,
            "kind": "text",
            "action": "run",
            **extra,
        }

    return SimpleNamespace(
        backend=request.param,
        folder=tmp_path,
        dsn=dsn,
        session_id=session_id,
        open_store=open_store,
        base_options=base_options,
        calls=lambda: _model_calls(tmp_path),
        hooks=lambda: (
            (tmp_path / "hooks").read_text().splitlines() if (tmp_path / "hooks").exists() else []
        ),
    )


@pytest.mark.parametrize(
    ("kind", "dies_at", "settle_first"),
    [
        pytest.param("text", "staged", False, id="text-staged-run_once"),
        pytest.param("text", "model.completed", True, id="text-published-reconcile"),
        pytest.param("structured_tool", "model.completed", False, id="structured-tool-pending"),
        pytest.param(
            "structured_tool",
            "structured_output.validated",
            True,
            id="structured-tool-validated",
        ),
        pytest.param("structured_native", "model.completed", False, id="structured-native-pending"),
        pytest.param(
            "structured_native",
            "structured_output.validated",
            True,
            id="structured-native-validated",
        ),
        pytest.param("tool_completion", "tool.call.completed", False, id="tool-completion-pending"),
        pytest.param("tool_completion", "before_completed", True, id="tool-completion-closed"),
    ],
)
def test_killed_after_answer_stored_completes_without_second_model_call(
    kind: str, dies_at: str, settle_first: bool, env: SimpleNamespace
) -> None:
    opts = env.base_options(kind=kind, dies_at=dies_at)
    _spawn_until_dead(opts)
    assert env.calls() == 1

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind=kind))
        try:
            if settle_first:
                results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
                matching = [r for r in results if r.session_id == env.session_id]
                assert len(matching) == 1
                assert matching[0].status is SessionStatus.COMPLETED

            outcome = await run_once(app, _build_request(env.base_options(kind=kind)), attempts=3)
            assert outcome.status is SessionStatus.COMPLETED
            assert outcome.session_id == env.session_id
            assert env.calls() == 1

            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.COMPLETED
            assert f"completed:{env.session_id}" in env.hooks()

            if kind == "text":
                assert outcome.final_text == "final answer"
            elif kind in {"structured_tool", "structured_native"}:
                assert outcome.structured_output is not None
                assert outcome.structured_output.output == {"answer": 42}
            elif kind == "tool_completion":
                assert outcome.tool_completion is not None
                assert outcome.tool_completion.call.tool_name == "finish"
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_killed_before_answer_stored_starts_next_attempt(env: SimpleNamespace) -> None:
    _spawn_until_dead(env.base_options(kind="text", dies_at="before_answer"))
    assert env.calls() == 1

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text"))
        try:
            outcome = await run_once(app, _build_request(env.base_options(kind="text")), attempts=3)
            assert outcome.status is SessionStatus.COMPLETED
            assert outcome.session_id == run_once_attempt_id(env.session_id, 2)
            assert env.calls() == 2
            first = await store.load(env.session_id)
            assert first is not None and first.status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_runtime_build_only_change_still_completes(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spawn_until_dead(env.base_options(kind="text", dies_at="model.completed"))
    assert env.calls() == 1

    import cayu.applications as applications_mod
    import cayu.build_provenance as build_provenance
    import cayu.runtime._execution_profile_continuation as continuation
    import cayu.runtime._runtime_upgrade as runtime_upgrade

    upgraded = build_provenance.RuntimeBuildProvenance.from_artifact_digest(
        origin=build_provenance.RuntimeBuildProvenanceOrigin.WHEEL_RECORD,
        artifact_kind=build_provenance.RuntimeBuildArtifactKind.WHEEL,
        artifact_digest="1" * 64,
    )
    monkeypatch.setattr(applications_mod, "current_runtime_build_provenance", lambda: upgraded)
    monkeypatch.setattr(build_provenance, "current_runtime_build_provenance", lambda: upgraded)
    monkeypatch.setattr(continuation, "current_runtime_build_provenance", lambda: upgraded)
    monkeypatch.setattr(runtime_upgrade, "current_runtime_build_provenance", lambda: upgraded)

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text"))
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.COMPLETED
            outcome = await run_once(app, _build_request(env.base_options(kind="text")), attempts=3)
            assert outcome.status is SessionStatus.COMPLETED
            assert outcome.session_id == env.session_id
            assert outcome.final_text == "final answer"
            assert env.calls() == 1
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_crash_after_completed_status_commit_is_idempotent(env: SimpleNamespace) -> None:
    _spawn_until_dead(env.base_options(kind="text", dies_at="model.completed"))
    _spawn_until_dead(
        env.base_options(kind="text", action="reconcile_and_die", dies_at="after_completed_commit")
    )

    async def verify() -> None:
        from tests.lost_worker_lease import recovery_claim_expired

        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text"))
        try:
            await recovery_claim_expired(store, env.session_id)
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.COMPLETED
            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            outcome = await run_once(app, _build_request(env.base_options(kind="text")), attempts=3)
            assert outcome.status is SessionStatus.COMPLETED
            assert outcome.session_id == env.session_id
            assert outcome.final_text == "final answer"
            assert env.calls() == 1
            completed_events = await store.query_events(
                EventQuery(session_id=env.session_id, event_type=EventType.SESSION_COMPLETED)
            )
            turn_events = await store.query_events(
                EventQuery(session_id=env.session_id, event_type=EventType.TURN_COMPLETED)
            )
            assert len(completed_events) == 1
            assert len(turn_events) == 1
            assert not any(
                r.session_id == env.session_id
                for r in await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            )
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


@pytest.mark.parametrize("policy_scope", ["app", "agent", "request"])
def test_guard_1_loop_policies_keep_interrupted(policy_scope: str, env: SimpleNamespace) -> None:
    opts = env.base_options(kind="text", dies_at="model.completed", policy_scope=policy_scope)
    _spawn_until_dead(opts)

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text", policy_scope=policy_scope))
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
            assert f"interrupted:{env.session_id}" in env.hooks()
            assert f"completed:{env.session_id}" not in env.hooks()
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


@pytest.mark.parametrize(
    ("kind", "extra"),
    [
        pytest.param("structured_native", {"invalid_output": True}, id="native-invalid"),
        pytest.param("structured_tool", {"plain_text_for_tool_output": True}, id="tool-plain-text"),
        pytest.param("structured_tool", {"invalid_output": True}, id="tool-invalid-payload"),
    ],
)
def test_guard_2_invalid_or_repairable_structured_output_keeps_interrupted(
    kind: str, extra: dict[str, Any], env: SimpleNamespace
) -> None:
    opts = env.base_options(kind=kind, dies_at="model.completed", **extra)
    _spawn_until_dead(opts)

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind=kind))
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_guard_3_queued_message_behind_answer_keeps_interrupted(env: SimpleNamespace) -> None:
    _spawn_until_dead(env.base_options(kind="text", dies_at="model.completed"))

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text"))
        try:
            await app.enqueue_session_message(
                EnqueueSessionMessageRequest(
                    session_id=env.session_id,
                    idempotency_key=f"follow-up-{env.session_id}",
                    content="Follow up before you stop.",
                    message=Message.text("user", "Follow up before you stop."),
                    delivery_mode=SessionMessageDeliveryMode.ON_IDLE,
                )
            )
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_guard_4a_requested_stop_keeps_interrupted(env: SimpleNamespace) -> None:
    _spawn_until_dead(env.base_options(kind="text", dies_at="model.completed"))

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text"))
        try:
            stopping = asyncio.create_task(
                _drain(
                    app.interrupt_session(
                        InterruptSessionRequest(session_id=env.session_id, reason="Operator stop.")
                    )
                )
            )
            while True:
                current = await store.load(env.session_id)
                if current is not None and current.status is SessionStatus.INTERRUPTING:
                    break
                await asyncio.sleep(0.02)
            stopping.cancel()
            await asyncio.gather(stopping, return_exceptions=True)

            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_guard_4b_non_terminal_attached_task_is_left_alone(env: SimpleNamespace) -> None:
    _spawn_until_dead(
        env.base_options(
            kind="text",
            action="run_attached_task",
            attached_task=True,
            dies_at="model.completed",
        )
    )

    async def verify() -> None:
        store = env.open_store()
        task_store = (
            SQLiteTaskStore(env.folder / "tasks.db")
            if env.dsn is None
            else PostgresTaskStore(env.dsn, min_size=1, max_size=3)
        )
        app = _build_app(store, env.base_options(kind="text"), task_store=task_store)
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert not any(r.session_id == env.session_id for r in results)
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.RUNNING
        finally:
            await app.aclose()
            await task_store.close()
            await store.close()

    asyncio.run(verify())


def test_guard_5a_workspace_copy_back_owed_keeps_interrupted(env: SimpleNamespace) -> None:
    opts = env.base_options(kind="text", dies_at="model.completed", with_sync_binding=True)
    _spawn_until_dead(opts)

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text", with_sync_binding=True))
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_guard_5b_unregistered_environment_abandons_as_failed(env: SimpleNamespace) -> None:
    opts = env.base_options(kind="text", dies_at="model.completed", with_environment=True)
    _spawn_until_dead(opts)

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text", with_environment=False))
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.FAILED
            assert IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN in matching[0].actions
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.FAILED
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_guard_6_non_runtime_profile_change_refuses(env: SimpleNamespace) -> None:
    _spawn_until_dead(env.base_options(kind="text", dies_at="model.completed"))

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(
            store,
            env.base_options(kind="text", provider_version="2", system_prompt="Different prompt."),
        )
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].actions == (IncompleteSessionRecoveryAction.FAILED,)
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.RUNNING
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_defect_1_in_memory_abort_if_queued_messages_writes_nothing() -> None:
    async def verify() -> None:
        from cayu.sessions.records import SessionIdentity

        store = InMemorySessionStore()
        session = await store.create(
            RunRequest(
                agent_name="worker",
                session_id="mem-queued-abort",
                messages=[Message.text("user", "Start.")],
            ),
            identity=SessionIdentity(provider_name="scripted", model="scripted-model"),
        )
        await store.transition_status(
            session.id,
            from_statuses={SessionStatus.PENDING},
            to_status=SessionStatus.RUNNING,
        )
        await store.enqueue_session_message(
            EnqueueSessionMessageRequest(
                session_id=session.id,
                idempotency_key="msg-1",
                content="Wait!",
                message=Message.text("user", "Wait!"),
                delivery_mode=SessionMessageDeliveryMode.ON_IDLE,
            )
        )
        with pytest.raises(SessionQueuedMessagesPending):
            await store.publish_interaction_transition(
                session.id,
                event=Event(
                    type=EventType.INTERACTION_COMPLETED,
                    session_id=session.id,
                    interaction_id="interaction-1",
                    agent_name="worker",
                    payload={"status": "completed"},
                ),
                from_statuses={SessionStatus.RUNNING},
                to_status=SessionStatus.COMPLETED,
                only_if_no_queued_messages=True,
                abort_if_queued_messages=True,
            )
        reloaded = await store.load(session.id)
        assert reloaded is not None and reloaded.status is SessionStatus.RUNNING
        completed_events = await store.query_events(
            EventQuery(session_id=session.id, event_type=EventType.INTERACTION_COMPLETED)
        )
        assert completed_events == []

    asyncio.run(verify())


def test_defect_1_queued_message_race_aborts_without_interaction_completed(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spawn_until_dead(env.base_options(kind="text", dies_at="model.completed"))

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text"))
        try:
            raced = False
            original = app._session_finalization.publish_interaction_transition

            async def enqueue_right_before_completed(*args: Any, **kwargs: Any) -> Any:
                nonlocal raced
                if not raced and kwargs.get("to_status") is SessionStatus.COMPLETED:
                    raced = True
                    await app.enqueue_session_message(
                        EnqueueSessionMessageRequest(
                            session_id=env.session_id,
                            idempotency_key=f"race-{env.session_id}",
                            content="Concurrent follow-up.",
                            message=Message.text("user", "Concurrent follow-up."),
                            delivery_mode=SessionMessageDeliveryMode.ON_IDLE,
                        )
                    )
                return await original(*args, **kwargs)

            monkeypatch.setattr(
                app._session_finalization,
                "publish_interaction_transition",
                enqueue_right_before_completed,
            )
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert raced
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
            interaction_completed = await store.query_events(
                EventQuery(session_id=env.session_id, event_type=EventType.INTERACTION_COMPLETED)
            )
            interaction_interrupted = await store.query_events(
                EventQuery(session_id=env.session_id, event_type=EventType.INTERACTION_INTERRUPTED)
            )
            session_interrupted = await store.query_events(
                EventQuery(session_id=env.session_id, event_type=EventType.SESSION_INTERRUPTED)
            )
            assert interaction_completed == []
            assert len(interaction_interrupted) == 1
            assert len(session_interrupted) == 1
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


@pytest.mark.parametrize("concurrent_race", [False, True], ids=["pre-accepted", "concurrent"])
def test_defect_2_accepted_steering_stop_keeps_interrupted(
    concurrent_race: bool, env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spawn_until_dead(env.base_options(kind="text", dies_at="model.completed"))

    async def verify() -> None:
        from cayu.sessions._execution_profile_checkpoint import (
            active_invocation_execution_profile_from_checkpoint,
        )

        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text"))
        try:
            loaded = await store.load(env.session_id)
            assert loaded is not None and loaded.status is SessionStatus.RUNNING
            checkpoint = await store.load_checkpoint(env.session_id)
            active = active_invocation_execution_profile_from_checkpoint(checkpoint)
            assert active is not None
            steering_request = StopAfterCurrentToolRoundRequest(
                session_id=loaded.id,
                session_instance_id=loaded.instance_id,
                interaction_id=active.interaction_id,
                expected_run_epoch=loaded.run_epoch,
                idempotency_key=f"steer-{loaded.id}",
            )
            if not concurrent_race:
                await app.stop_after_current_tool_round(steering_request)
            else:
                raced = False
                original = app._session_finalization.publish_interaction_transition

                async def steer_right_before_completed(*args: Any, **kwargs: Any) -> Any:
                    nonlocal raced
                    if not raced and kwargs.get("to_status") is SessionStatus.COMPLETED:
                        raced = True
                        current = await store.load(env.session_id)
                        assert current is not None
                        await app.stop_after_current_tool_round(
                            steering_request.model_copy(
                                update={"expected_run_epoch": current.run_epoch}
                            )
                        )
                    return await original(*args, **kwargs)

                monkeypatch.setattr(
                    app._session_finalization,
                    "publish_interaction_transition",
                    steer_right_before_completed,
                )

            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
            completed_events = await store.query_events(
                EventQuery(session_id=env.session_id, event_type=EventType.SESSION_COMPLETED)
            )
            assert completed_events == []
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


@pytest.mark.parametrize(
    ("constraint", "expect_completed"),
    [
        pytest.param({"minLength": 20}, True, id="valid-before-redaction-completes"),
        pytest.param({"maxLength": 18}, False, id="invalid-before-redaction-stays-interrupted"),
    ],
)
def test_defect_3_native_structured_output_uses_durable_part_across_redaction(
    constraint: dict[str, int], expect_completed: bool, env: SimpleNamespace
) -> None:
    secret_val = "super-secret-value-1234567890"
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"code": {"type": "string", **constraint}},
        "required": ["code"],
        "additionalProperties": False,
    }
    raw_json = json.dumps({"code": secret_val})
    opts = env.base_options(
        kind="structured_native",
        dies_at="model.completed",
        json_schema=schema,
        native_text=raw_json,
        secret_value=secret_val,
    )
    _spawn_until_dead(opts)
    assert env.calls() == 1

    async def verify() -> None:
        store = env.open_store()
        verify_opts = env.base_options(
            kind="structured_native",
            json_schema=schema,
            secret_value=secret_val,
        )
        app = _build_app(store, verify_opts)
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            expected = SessionStatus.COMPLETED if expect_completed else SessionStatus.INTERRUPTED
            assert matching[0].status is expected
            session = await store.load(env.session_id)
            assert session is not None and session.status is expected
            if expect_completed:
                outcome = await run_once(app, _build_request(verify_opts), attempts=3)
                assert outcome.status is SessionStatus.COMPLETED
                assert outcome.structured_output is not None
                assert outcome.structured_output.output == {"code": "[REDACTED_SECRET]"}
                assert env.calls() == 1
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_defect_4_length_truncated_tool_call_keeps_interrupted(
    env: SimpleNamespace,
) -> None:
    opts = env.base_options(
        kind="structured_tool",
        finish_reason="length",
        dies_at="model.completed",
    )
    _spawn_until_dead(opts)

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="structured_tool"))
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_defect_5_attached_task_without_task_store_keeps_interrupted(
    env: SimpleNamespace,
) -> None:
    _spawn_until_dead(
        env.base_options(
            kind="text",
            action="run_attached_task",
            attached_task=True,
            dies_at="model.completed",
        )
    )

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text"), task_store=None)
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_defect_6_custom_environment_factory_fails_closed_keeps_interrupted(
    env: SimpleNamespace,
) -> None:
    opts = env.base_options(
        kind="text",
        dies_at="model.completed",
        with_custom_factory=True,
    )
    _spawn_until_dead(opts)

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text", with_custom_factory=True))
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_post_model_token_limit_keeps_interrupted(
    env: SimpleNamespace,
) -> None:
    opts = env.base_options(
        kind="text",
        dies_at="model.completed",
        max_total_tokens=10,
        usage={"input_tokens": 6, "output_tokens": 5, "total_tokens": 11},
    )
    _spawn_until_dead(opts)
    assert env.calls() == 1

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(store, env.base_options(kind="text"))
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
            assert f"completed:{env.session_id}" not in env.hooks()
            assert f"interrupted:{env.session_id}" in env.hooks()
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


@pytest.mark.parametrize("budget_scope", ["request", "policy"])
def test_post_model_budget_cap_keeps_interrupted(
    budget_scope: str,
    env: SimpleNamespace,
) -> None:
    agent_name = f"budget-worker-{uuid4().hex[:8]}"
    opts = env.base_options(
        kind="text",
        agent_name=agent_name,
        dies_at="model.completed",
        budget_cap_usd="0.001",
        budget_scope=budget_scope,
        usage={"input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000},
    )
    _spawn_until_dead(opts)
    assert env.calls() == 1

    async def verify() -> None:
        store = env.open_store()
        app = _build_app(
            store,
            env.base_options(
                kind="text",
                agent_name=agent_name,
                budget_cap_usd="0.001",
                budget_scope=budget_scope,
            ),
        )
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
            assert f"completed:{env.session_id}" not in env.hooks()
            assert f"interrupted:{env.session_id}" in env.hooks()
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


@pytest.mark.parametrize(
    ("mode", "extra"),
    [
        pytest.param("app-loop-policy", {"policy_scope": "app"}, id="app-loop-policy"),
        pytest.param("sync-binding", {"with_sync_binding": True}, id="sync-binding"),
    ],
)
def test_tool_completion_replay_still_completes_for_orphans(
    mode: str, extra: dict[str, Any], env: SimpleNamespace
) -> None:
    del mode
    opts = env.base_options(
        kind="tool_completion",
        dies_at="tool.call.completed",
        **extra,
    )
    _spawn_until_dead(opts)
    assert env.calls() == 1

    async def verify() -> None:
        store = env.open_store()
        verify_opts = env.base_options(kind="tool_completion", **extra)
        app = _build_app(store, verify_opts)
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.COMPLETED
            outcome = await run_once(app, _build_request(verify_opts), attempts=3)
            assert outcome.status is SessionStatus.COMPLETED
            assert outcome.session_id == env.session_id
            assert outcome.tool_completion is not None
            assert outcome.tool_completion.call.tool_name == "finish"
            assert env.calls() == 1
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


@pytest.mark.parametrize("budget_scope", ["request", "policy"])
def test_notify_budget_already_emitted_completes_without_duplicate(
    budget_scope: str,
    env: SimpleNamespace,
) -> None:
    agent_name = f"notify-done-{uuid4().hex[:8]}"
    opts = env.base_options(
        kind="text",
        agent_name=agent_name,
        dies_at="budget.limit_reached",
        budget_cap_usd="0.001",
        budget_scope=budget_scope,
        budget_action="notify",
        usage={"input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000},
    )
    _spawn_until_dead(opts)
    assert env.calls() == 1

    async def verify() -> None:
        store = env.open_store()
        verify_opts = env.base_options(
            kind="text",
            agent_name=agent_name,
            budget_cap_usd="0.001",
            budget_scope=budget_scope,
            budget_action="notify",
        )
        app = _build_app(store, verify_opts)
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.COMPLETED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.COMPLETED
            assert f"completed:{env.session_id}" in env.hooks()
            assert env.calls() == 1
            notify_events = [
                event
                for event in await store.load_events(env.session_id)
                if event.type is EventType.BUDGET_LIMIT_REACHED
            ]
            assert len(notify_events) == 1
            assert notify_events[0].payload.get("action") == "notify"
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


@pytest.mark.parametrize("budget_scope", ["request", "policy"])
def test_notify_budget_not_yet_emitted_completes_and_publishes_notification(
    budget_scope: str,
    env: SimpleNamespace,
) -> None:
    agent_name = f"notify-pending-{uuid4().hex[:8]}"
    opts = env.base_options(
        kind="text",
        agent_name=agent_name,
        dies_at="model.completed",
        budget_cap_usd="0.001",
        budget_scope=budget_scope,
        budget_action="notify",
        usage={"input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000},
    )
    _spawn_until_dead(opts)
    assert env.calls() == 1

    async def verify() -> None:
        store = env.open_store()
        verify_opts = env.base_options(
            kind="text",
            agent_name=agent_name,
            budget_cap_usd="0.001",
            budget_scope=budget_scope,
            budget_action="notify",
        )
        app = _build_app(store, verify_opts)
        try:
            prior_notify = [
                event
                for event in await store.load_events(env.session_id)
                if event.type is EventType.BUDGET_LIMIT_REACHED
            ]
            assert prior_notify == []
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.COMPLETED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.COMPLETED
            assert f"completed:{env.session_id}" in env.hooks()
            assert env.calls() == 1
            notify_events = [
                event
                for event in await store.load_events(env.session_id)
                if event.type is EventType.BUDGET_LIMIT_REACHED
            ]
            assert len(notify_events) == 1
            assert notify_events[0].payload.get("action") == "notify"
            # Re-running reconcile_orphaned_sessions is a no-op and never duplicates notification.
            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            notify_after = [
                event
                for event in await store.load_events(env.session_id)
                if event.type is EventType.BUDGET_LIMIT_REACHED
            ]
            assert len(notify_after) == 1
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


def test_mixed_notify_and_interrupt_budgets_keep_interrupted(
    env: SimpleNamespace,
) -> None:
    agent_name = f"notify-mixed-{uuid4().hex[:8]}"
    opts = env.base_options(
        kind="text",
        agent_name=agent_name,
        dies_at="model.completed",
        mixed_notify_and_interrupt_budget=True,
        usage={"input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000},
    )
    _spawn_until_dead(opts)
    assert env.calls() == 1

    async def verify() -> None:
        store = env.open_store()
        verify_opts = env.base_options(
            kind="text",
            agent_name=agent_name,
            mixed_notify_and_interrupt_budget=True,
        )
        app = _build_app(store, verify_opts)
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            matching = [r for r in results if r.session_id == env.session_id]
            assert len(matching) == 1
            assert matching[0].status is SessionStatus.INTERRUPTED
            session = await store.load(env.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
            assert f"completed:{env.session_id}" not in env.hooks()
            assert f"interrupted:{env.session_id}" in env.hooks()
            notify_events = [
                event
                for event in await store.load_events(env.session_id)
                if event.type is EventType.BUDGET_LIMIT_REACHED
            ]
            assert notify_events == []
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(verify())


async def _drain(stream: Any) -> None:
    async for _ in stream:
        pass


if __name__ == "__main__":
    print(json.dumps(asyncio.run(_run_worker_action(json.loads(sys.argv[1])))))
