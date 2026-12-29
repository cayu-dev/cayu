"""RestartHarness drives one application across simulated process restarts."""

from __future__ import annotations

import asyncio
import functools
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    ResumeRequest,
    RunRequest,
    SessionStatus,
    Tool,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.events import EventType
from cayu.providers import ModelProviderError, ModelStreamEvent
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime import ExecutionProfileBehaviorIdentity, ExecutionProfileMismatchError
from cayu.sessions import InMemorySessionStore
from cayu.testing import RestartHarness, RestartStep, ScriptedModelProvider
from cayu.tools import (
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
    UserInputTool,
)


class RefundLedger:
    """Stands in for the payment service: it outlives every app generation."""

    def __init__(self) -> None:
        self.refunds: list[dict[str, Any]] = []


class IssueRefund(Tool):
    def __init__(self, ledger: RefundLedger, version: str = "1") -> None:
        self.ledger = ledger
        self.spec = ToolSpec(
            name="issue_refund",
            description="Refund an order.",
            input_schema={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
            effect=ToolEffect.IDEMPOTENT,
            parallel_safe=False,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="issue_refund", behavior_version=version, implementation_version="1"
            ),
        )
        super().__init__()

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.ledger.refunds.append({"session_id": ctx.session_id, **args})
        return ToolResult(content=f"Refunded {args['order_id']}.")


class RefundsNeedApproval(ToolPolicy):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="refunds-need-approval", behavior_version="1", implementation_version="1"
        )

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name == "issue_refund":
            return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL)
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


def build_app(
    *,
    provider,
    session_store,
    task_store,
    ledger: RefundLedger,
    refund_version: str = "1",
) -> CayuApp:
    app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="refunds", model="scripted-model", system_prompt="Handle refunds."),
        tools=[IssueRefund(ledger, refund_version), UserInputTool()],
        tool_policy=RefundsNeedApproval(),
    )
    return app


def call(name: str, arguments: dict[str, Any], call_id: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.tool_call(id=call_id, name=name, arguments=arguments),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def final(text: str) -> list[ModelStreamEvent]:
    return [ModelStreamEvent.text_delta(text), ModelStreamEvent.completed()]


def refund_request(session_id: str = "refund-1") -> RunRequest:
    return RunRequest(
        agent_name="refunds",
        session_id=session_id,
        messages=[Message.text("user", "Order A-1 arrived broken. Please refund it.")],
    )


REFUND_SCRIPT = [
    call("issue_refund", {"order_id": "A-1"}, "refund-call"),
    final("Refunded order A-1."),
]


@pytest.fixture(params=["sqlite", "postgres"])
def store_location(request, tmp_path: Path) -> dict[str, Any]:
    if request.param == "sqlite":
        return {"store_dir": tmp_path}
    return {"database_url": request.getfixturevalue("migrated_postgres_url")}


def _harness(ledger: RefundLedger, script, **location: Any) -> RestartHarness:
    return RestartHarness(
        lambda **parts: build_app(ledger=ledger, **parts),
        model_script=script,
        **location,
    )


def test_approval_after_a_clean_restart_runs_the_tool_once(
    store_location: dict[str, Any],
) -> None:
    ledger = RefundLedger()
    session_id = f"refund-{uuid4().hex}"

    async def scenario() -> None:
        async with _harness(ledger, REFUND_SCRIPT, **store_location) as harness:
            paused = await harness.run(refund_request(session_id))
            assert paused.status is SessionStatus.INTERRUPTED
            [approval] = paused.pending_approvals
            assert approval.tool_name == "issue_refund"
            assert ledger.refunds == []
            first_app = harness.app

            await harness.restart()
            assert harness.app is not first_app
            assert harness.generation == 2
            assert [action.id for action in await harness.pending_actions(session_id)] == [
                approval.id
            ]

            done = await harness.approve(approval, actor="ops@example.test")
            assert done.completed
            assert done.final_text == "Refunded order A-1."
            assert done.pending_actions == ()
            assert harness.remaining_model_turns == 0
            assert len(harness.model_requests) == 2

            completed = await harness.assert_tool_ran_once(session_id, "issue_refund")
            assert completed.payload["tool_call_id"] == "refund-call"
            assert ledger.refunds == [{"session_id": session_id, "order_id": "A-1"}]

            # A further restart neither repeats the call nor loses the history.
            await harness.restart()
            await harness.assert_tool_ran_once(session_id, "issue_refund")
            assert len(ledger.refunds) == 1

    asyncio.run(scenario())


def test_denial_after_restart_never_runs_the_tool(tmp_path: Path) -> None:
    ledger = RefundLedger()
    script = [
        call("issue_refund", {"order_id": "A-1"}, "refund-call"),
        final("I could not refund the order."),
    ]

    async def scenario() -> None:
        async with _harness(ledger, script, store_dir=tmp_path) as harness:
            await harness.run(refund_request())
            await harness.restart()
            done = await harness.deny("refund-1", actor="ops@example.test", reason="Too late.")
            assert done.completed
            assert done.final_text == "I could not refund the order."
            with pytest.raises(AssertionError, match="started 0 times"):
                await harness.assert_tool_ran_once("refund-1", "issue_refund")
        assert ledger.refunds == []

    asyncio.run(scenario())


def test_user_input_answered_by_a_later_process(tmp_path: Path) -> None:
    ledger = RefundLedger()
    script = [
        call("ask_user", {"question": "Which order?"}, "ask-call"),
        call("issue_refund", {"order_id": "A-7"}, "refund-call"),
        final("Refunded order A-7."),
    ]

    async def scenario() -> None:
        async with _harness(ledger, script, store_dir=tmp_path) as harness:
            asked = await harness.run(refund_request())
            [question] = asked.pending_user_inputs
            assert question.question == "Which order?"
            assert asked.pending_approvals == ()

            await harness.restart()
            waiting = await harness.answer_user_input(
                "refund-1", "Order A-7.", actor="customer@example.test"
            )
            assert [action.tool_name for action in waiting.pending_approvals] == ["issue_refund"]

            await harness.restart()
            done = await harness.approve("refund-1", actor="ops@example.test")
            assert done.completed
            await harness.assert_tool_ran_once("refund-1", "issue_refund")
            assert harness.generation == 3
        assert [refund["order_id"] for refund in ledger.refunds] == ["A-7"]

    asyncio.run(scenario())


def test_resume_continues_a_completed_conversation_after_restart(tmp_path: Path) -> None:
    ledger = RefundLedger()
    script = [final("Which order is it?"), final("Thanks, noted.")]

    async def scenario() -> None:
        async with _harness(ledger, script, store_dir=tmp_path) as harness:
            first = await harness.run(refund_request())
            assert first.completed
            await harness.restart()
            second = await harness.resume("refund-1", messages=[Message.text("user", "A-1.")])
            assert second.completed
            assert second.final_text == "Thanks, noted."
            # The second process saw the first process's transcript.
            texts = [str(message.content) for message in harness.model_requests[1].messages]
            assert any("Which order is it?" in text for text in texts)

    asyncio.run(scenario())


def test_changing_a_tool_identity_between_restarts_fails_like_production(
    tmp_path: Path,
) -> None:
    ledger = RefundLedger()
    versions = iter(["1", "2"])

    def factory(**parts: Any) -> CayuApp:
        return build_app(ledger=ledger, refund_version=next(versions), **parts)

    async def scenario() -> None:
        async with RestartHarness(factory, model_script=REFUND_SCRIPT, store_dir=tmp_path) as h:
            await h.run(refund_request())
            await h.restart()
            with pytest.raises(ExecutionProfileMismatchError):
                await h.approve("refund-1", actor="ops@example.test")
        assert ledger.refunds == []

    asyncio.run(scenario())


def test_in_memory_stores_are_refused(tmp_path: Path) -> None:
    ledger = RefundLedger()

    def ignores_stores(*, provider, session_store, task_store) -> CayuApp:
        del session_store, task_store
        return build_app(
            ledger=ledger,
            provider=provider,
            session_store=InMemorySessionStore(),
            task_store=None,
        )

    async def scenario() -> None:
        harness = RestartHarness(ignores_stores, store_dir=tmp_path)
        with pytest.raises(ValueError, match="in-memory stores lose every session"):
            await harness.start()
        await harness.aclose()

    asyncio.run(scenario())
    with pytest.raises(ValueError, match="in-memory stores"):
        RestartHarness(ignores_stores, database_url="sqlite:///:memory:")
    with pytest.raises(ValueError, match="exactly one of store_dir or database_url"):
        RestartHarness(ignores_stores)
    with pytest.raises(ValueError, match="exactly one of store_dir or database_url"):
        RestartHarness(ignores_stores, store_dir=tmp_path, database_url="sqlite:////x.db")


def test_an_exhausted_model_script_fails_the_step_with_its_error(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with _harness(RefundLedger(), [], store_dir=tmp_path) as harness:
            step = await harness.run(refund_request())
            assert step.status is SessionStatus.FAILED
            assert step.error is not None
            assert harness.remaining_model_turns == 0

    asyncio.run(scenario())


class _StoreCloseProbe:
    """Wraps the session store's close to fail or wait once, then close for real."""

    def __init__(self, *, fail_first: bool = False) -> None:
        self.fail_first = fail_first
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.attempts = 0
        self.closed = False
        self.wait_first = not fail_first

    def factory(self, ledger: RefundLedger):
        def build(*, provider, session_store, task_store) -> CayuApp:
            real_close = session_store.close

            async def close() -> None:
                self.attempts += 1
                self.started.set()
                if self.attempts == 1 and self.fail_first:
                    raise OSError("transient close failure")
                if self.attempts == 1 and self.wait_first:
                    await self.release.wait()
                await real_close()
                self.closed = True

            session_store.close = close
            return build_app(
                ledger=ledger,
                provider=provider,
                session_store=session_store,
                task_store=task_store,
            )

        return build


def test_a_failed_store_close_is_retried_by_the_next_aclose(tmp_path: Path) -> None:
    probe = _StoreCloseProbe(fail_first=True)

    async def scenario() -> None:
        harness = RestartHarness(probe.factory(RefundLedger()), store_dir=tmp_path)
        await harness.start()
        with pytest.raises(OSError, match="transient close failure"):
            await harness.aclose()
        assert not probe.closed

        await harness.aclose()
        assert probe.attempts == 2
        assert probe.closed
        with pytest.raises(RuntimeError, match="closed"):
            await harness.start()

    asyncio.run(scenario())


def test_start_after_a_failed_restart_closes_the_kept_stores_first(tmp_path: Path) -> None:
    probe = _StoreCloseProbe(fail_first=True)

    async def scenario() -> None:
        harness = RestartHarness(probe.factory(RefundLedger()), store_dir=tmp_path)
        await harness.start()
        with pytest.raises(OSError, match="transient close failure"):
            await harness.restart()
        assert not probe.closed

        await harness.start()
        assert probe.attempts == 2
        assert probe.closed
        assert harness.generation == 2
        await harness.aclose()

    asyncio.run(scenario())


def _failing_factory(close):
    def build(*, provider, session_store, task_store) -> CayuApp:
        del provider, task_store
        real_close = session_store.close

        async def wrapped() -> None:
            await close(real_close)

        session_store.close = wrapped
        raise ValueError("factory construction failed")

    return build


def test_aclose_retries_a_failed_close_after_a_factory_error(tmp_path: Path) -> None:
    attempts = 0
    closed = False

    async def close(real_close) -> None:
        nonlocal attempts, closed
        attempts += 1
        if attempts == 1:
            raise OSError("transient close failure")
        await real_close()
        closed = True

    async def scenario() -> None:
        harness = RestartHarness(_failing_factory(close), store_dir=tmp_path)
        with pytest.raises(OSError, match="transient close failure"):
            await harness.start()
        await harness.aclose()
        assert attempts == 2
        assert closed

    asyncio.run(scenario())


def test_aclose_waits_for_a_close_cancelled_after_a_factory_error(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    closed = False

    async def close(real_close) -> None:
        nonlocal closed
        started.set()
        await release.wait()
        await real_close()
        closed = True

    async def scenario() -> None:
        harness = RestartHarness(_failing_factory(close), store_dir=tmp_path)
        starter = asyncio.create_task(harness.start())
        await started.wait()
        starter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await starter

        closing = asyncio.create_task(harness.aclose())
        await asyncio.sleep(0.05)
        assert not closing.done(), "aclose returned before the stores closed"
        release.set()
        await closing
        assert closed

    asyncio.run(scenario())


def test_a_cancelled_aclose_is_finished_by_the_next_one(tmp_path: Path) -> None:
    probe = _StoreCloseProbe()

    async def scenario() -> None:
        harness = RestartHarness(probe.factory(RefundLedger()), store_dir=tmp_path)
        await harness.start()
        first = asyncio.create_task(harness.aclose())
        await probe.started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        second = asyncio.create_task(harness.aclose())
        await asyncio.sleep(0.05)
        assert not second.done(), "aclose returned before the stores closed"
        probe.release.set()
        await second
        assert probe.closed
        assert probe.attempts == 1

    asyncio.run(scenario())


def test_restart_step_is_exported_with_the_harness() -> None:
    import cayu.testing as testing
    from cayu.testing import restart

    assert testing.RestartHarness is restart.RestartHarness
    assert testing.RestartStep is restart.RestartStep is RestartStep


def test_the_scripted_model_is_the_one_the_harness_builds() -> None:
    from cayu import evals

    assert ScriptedModelProvider is evals.ScriptedModelProvider


def test_harness_clock_advances_task_series_across_restarts_with_step_store(
    store_location: dict[str, Any],
) -> None:
    from cayu.tasks import TaskCreate, TaskQuery, TaskRecurrence, TaskSeries, task_steps

    now = [datetime(2026, 1, 5, 8, 55, tzinfo=UTC)]
    factory_kwargs: list[set[str]] = []

    def clock() -> datetime:
        return now[0]

    def factory(**parts: Any) -> CayuApp:
        factory_kwargs.append(set(parts))
        app = CayuApp(
            session_store=parts["session_store"],
            task_store=parts["task_store"],
            clock=clock,
            enable_logging=False,
        )
        app.register_provider(parts["provider"], default=True)
        return app

    series_id = f"daily-{uuid4().hex[:8]}"
    series = TaskSeries(
        series_id=series_id,
        recurrence=TaskRecurrence(cron="0 9 * * *", timezone="UTC", start_at=clock()),
        task=TaskCreate(type=series_id),
    )

    async def scenario() -> None:
        async with RestartHarness(factory, clock=clock, **store_location) as harness:
            app = await harness.start()
            assert app.task_store is not None
            await app.task_store.save_task_series(series)
            assert await app.task_store.claim_task("worker-1", TaskQuery(type=series_id)) is None

            now[0] = datetime(2026, 1, 5, 9, 0, 1, tzinfo=UTC)
            restarted = await harness.restart()
            assert harness.generation == 2
            assert restarted.task_store is not None
            assert restarted.task_step_store is not None

            claimed = await restarted.task_store.claim_task("worker-1", TaskQuery(type=series_id))
            assert claimed is not None
            assert claimed.id == f"{series_id}@20260105T090000Z"

            saved = await task_steps(restarted.task_step_store, claimed).run(
                "prepare", lambda: "ready"
            )
            assert saved == "ready"

    asyncio.run(scenario())
    assert factory_kwargs == [
        {"provider", "session_store", "task_store"},
        {"provider", "session_store", "task_store"},
    ]


def test_harness_clock_advances_sqlite_task_leases_across_restarts(tmp_path: Path) -> None:
    from cayu.tasks import TaskCreate, TaskQuery

    now = [datetime(2026, 1, 5, 9, 0, tzinfo=UTC)]

    def clock() -> datetime:
        return now[0]

    def factory(*, provider, session_store, task_store) -> CayuApp:
        app = CayuApp(
            session_store=session_store,
            task_store=task_store,
            clock=clock,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        return app

    async def scenario() -> None:
        async with RestartHarness(factory, store_dir=tmp_path, clock=clock) as harness:
            app = await harness.start()
            assert app.task_store is not None
            await app.task_store.create_task(TaskCreate(type="lease-check"))
            claimed = await app.task_store.claim_task(
                "worker-1", TaskQuery(type="lease-check"), lease_seconds=30
            )
            assert claimed is not None
            assert claimed.lease_expires_at == now[0] + timedelta(seconds=30)

            now[0] = now[0] + timedelta(seconds=31)
            restarted = await harness.restart()
            assert restarted.task_store is not None
            reclaimed = await restarted.task_store.reclaim_expired()
            assert len(reclaimed) == 1
            assert reclaimed[0].id == claimed.id

    asyncio.run(scenario())


def test_open_application_stores_passes_clock_to_sqlite_and_postgres_stores(
    tmp_path: Path,
) -> None:
    from cayu.storage import KnowledgeAccessScope, open_application_stores
    from cayu.storage._diagnostic_inspection import diagnostic_store_inspection

    t0 = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)
    t1 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
    now = [t0]

    def clock() -> datetime:
        return now[0]

    scope_a = KnowledgeAccessScope(allowed_namespaces=["team:alpha"])
    scope_b = KnowledgeAccessScope(allowed_namespaces=["team:beta"])
    unreachable_pg = "postgresql://app@127.0.0.1:1/unreachable"

    async def scenario() -> None:
        async with open_application_stores(
            None,
            sqlite_path=tmp_path / "clock.db",
            knowledge_scope=scope_a,
            product_operations=True,
            clock=clock,
        ) as stores:
            scoped = stores.knowledge_store_for(scope_b)
            assert stores.task_store is not None
            assert stores.knowledge_store is not None
            assert stores.product_store is not None
            assert stores.budget_ledger is not None
            assert stores.event_watcher_store is not None
            assert stores.work_context_store is not None

            assert stores.session_store._ownership_clock() == t0  # type: ignore[attr-defined]
            assert stores.task_store._clock() == t0  # type: ignore[attr-defined]
            assert stores.task_store._ownership_clock() == t0  # type: ignore[attr-defined]
            assert stores.knowledge_store._clock() == t0  # type: ignore[attr-defined]
            assert scoped._clock() == t0  # type: ignore[attr-defined]
            assert stores.product_store._clock() == t0  # type: ignore[attr-defined]
            assert stores.budget_ledger._clock() == t0  # type: ignore[attr-defined]
            assert stores.event_watcher_store._clock() == t0  # type: ignore[attr-defined]
            assert stores.work_context_store._clock() == t0  # type: ignore[attr-defined]

            now[0] = t1
            assert stores.session_store._ownership_clock() == t1  # type: ignore[attr-defined]
            assert stores.task_store._clock() == t1  # type: ignore[attr-defined]
            assert stores.task_store._ownership_clock() == t1  # type: ignore[attr-defined]
            assert stores.knowledge_store._clock() == t1  # type: ignore[attr-defined]
            assert scoped._clock() == t1  # type: ignore[attr-defined]
            assert stores.product_store._clock() == t1  # type: ignore[attr-defined]
            assert stores.budget_ledger._clock() == t1  # type: ignore[attr-defined]
            assert stores.event_watcher_store._clock() == t1  # type: ignore[attr-defined]
            assert stores.work_context_store._clock() == t1  # type: ignore[attr-defined]

        # clock=None preserves the uninjected PostgreSQL default (database clock).
        async with open_application_stores(
            unreachable_pg,
            sqlite_path=tmp_path / "unused.db",
            knowledge_scope=scope_a,
            product_operations=True,
        ) as pg_default:
            assert pg_default.task_store is not None
            assert pg_default.product_store is not None
            assert pg_default.budget_ledger is not None
            assert pg_default.work_context_store is not None
            assert pg_default.task_store._clock_is_injected is False  # type: ignore[attr-defined]
            assert (
                pg_default.product_store._clock_is_injected is False  # type: ignore[attr-defined]
            )
            assert (
                pg_default.budget_ledger._clock_is_injected is False  # type: ignore[attr-defined]
            )
            assert (
                pg_default.work_context_store._clock_is_injected is False  # type: ignore[attr-defined]
            )

        now[0] = t0
        async with open_application_stores(
            unreachable_pg,
            sqlite_path=tmp_path / "unused.db",
            knowledge_scope=scope_a,
            product_operations=True,
            clock=clock,
        ) as pg_clocked:
            pg_scoped = pg_clocked.knowledge_store_for(scope_b)
            assert pg_clocked.task_store is not None
            assert pg_clocked.knowledge_store is not None
            assert pg_clocked.product_store is not None
            assert pg_clocked.budget_ledger is not None
            assert pg_clocked.work_context_store is not None
            assert pg_clocked.session_store._clock() == t0  # type: ignore[attr-defined]
            assert pg_clocked.task_store._clock_is_injected is True  # type: ignore[attr-defined]
            assert pg_clocked.task_store._clock() == t0  # type: ignore[attr-defined]
            assert pg_clocked.knowledge_store._clock() == t0  # type: ignore[attr-defined]
            assert pg_scoped._clock() == t0  # type: ignore[attr-defined]
            assert (
                pg_clocked.product_store._clock_is_injected is True  # type: ignore[attr-defined]
            )
            assert pg_clocked.product_store._clock() == t0  # type: ignore[attr-defined]
            assert (
                pg_clocked.budget_ledger._clock_is_injected is True  # type: ignore[attr-defined]
            )
            assert pg_clocked.budget_ledger._clock() == t0  # type: ignore[attr-defined]
            assert (
                pg_clocked.work_context_store._clock_is_injected is True  # type: ignore[attr-defined]
            )
            assert pg_clocked.work_context_store._clock() == t0  # type: ignore[attr-defined]

            now[0] = t1
            assert pg_clocked.session_store._clock() == t1  # type: ignore[attr-defined]
            assert pg_clocked.task_store._clock() == t1  # type: ignore[attr-defined]
            assert pg_clocked.knowledge_store._clock() == t1  # type: ignore[attr-defined]
            assert pg_scoped._clock() == t1  # type: ignore[attr-defined]
            assert pg_clocked.product_store._clock() == t1  # type: ignore[attr-defined]
            assert pg_clocked.budget_ledger._clock() == t1  # type: ignore[attr-defined]
            assert pg_clocked.work_context_store._clock() == t1  # type: ignore[attr-defined]

        now[0] = t0
        with diagnostic_store_inspection():
            pg_diag = open_application_stores(
                unreachable_pg,
                sqlite_path=tmp_path / "unused.db",
                knowledge_scope=scope_a,
                product_operations=True,
                clock=clock,
            )
        async with pg_diag:
            pg_diag_scoped = pg_diag.knowledge_store_for(scope_b)
            assert pg_diag.task_store is not None
            assert pg_diag.knowledge_store is not None
            assert pg_diag.product_store is not None
            assert pg_diag.session_store._clock() == t0  # type: ignore[attr-defined]
            assert pg_diag.task_store._clock_is_injected is True  # type: ignore[attr-defined]
            assert pg_diag.task_store._clock() == t0  # type: ignore[attr-defined]
            assert pg_diag.knowledge_store._clock() == t0  # type: ignore[attr-defined]
            assert pg_diag_scoped._clock() == t0  # type: ignore[attr-defined]
            assert pg_diag.product_store._clock_is_injected is True  # type: ignore[attr-defined]
            assert pg_diag.product_store._clock() == t0  # type: ignore[attr-defined]

    asyncio.run(scenario())


def test_invalid_clock_is_refused_before_opening_stores(tmp_path: Path) -> None:
    from cayu.storage import open_application_stores

    db_path = tmp_path / "never-created" / "cayu.db"
    with pytest.raises(TypeError, match="clock must be callable"):
        open_application_stores(
            None,
            sqlite_path=db_path,
            clock="not-a-clock",  # type: ignore[arg-type]
        )
    assert not db_path.parent.exists()

    with pytest.raises(TypeError, match="clock must be callable"):
        RestartHarness(
            lambda **parts: build_app(ledger=RefundLedger(), **parts),
            store_dir=tmp_path,
            clock="not-a-clock",  # type: ignore[arg-type]
        )


class _RecordNote(Tool):
    def __init__(self, log_path: Path | None) -> None:
        self._log_path = log_path
        self.spec = ToolSpec(
            name="record_note",
            description="Record one note in an external log.",
            input_schema={
                "type": "object",
                "properties": {"note": {"type": "string", "maxLength": 128}},
                "required": ["note"],
                "additionalProperties": False,
            },
            effect=ToolEffect.IDEMPOTENT,
            max_terminal_payload_bytes=4096,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="record_note", behavior_version="1", implementation_version="1"
            ),
        )
        super().__init__()

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        del ctx
        if self._log_path is not None:
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{args['note']}\n")
        return ToolResult(content=f"Recorded {args['note']}.")


def _build_kill_test_app(
    *,
    provider,
    session_store,
    task_store,
    log_path: Path | None = None,
    require_approval: bool = False,
) -> CayuApp:
    app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="worker", model="scripted-model", system_prompt="Handle requests."),
        tools=[_RecordNote(log_path)],
        tool_policy=RefundsNeedApproval() if require_approval else None,
    )
    return app


def _fixed_clock(moment: datetime) -> datetime:
    return moment


def _build_clock_recording_kill_app(
    *,
    provider,
    session_store,
    task_store,
    clock_log: Path,
    clock: Any,
) -> CayuApp:
    recorded = f"{session_store._ownership_clock().isoformat()}|{task_store._clock().isoformat()}\n"
    with clock_log.open("a", encoding="utf-8") as handle:
        handle.write(recorded)
    app = CayuApp(
        session_store=session_store,
        task_store=task_store,
        clock=clock,
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="worker", model="scripted-model", system_prompt="Handle requests."),
    )
    return app


def _raising_kill_factory(*, provider, session_store, task_store) -> CayuApp:
    del provider, session_store, task_store
    raise ValueError("boom inside spawned child factory")


def _exiting_kill_factory(*, provider, session_store, task_store) -> CayuApp:
    del provider, session_store, task_store
    os._exit(9)


def _worker_request(session_id: str, text: str = "Run the step.") -> RunRequest:
    return RunRequest(
        agent_name="worker",
        session_id=session_id,
        messages=[Message.text("user", text)],
    )


def test_kill_during_model_call_leaves_open_stage_and_resumes(
    store_location: dict[str, Any],
) -> None:
    session_id = f"kill-model-{uuid4().hex}"
    script = [final("Recovered after kill.")]

    async def scenario() -> None:
        async with RestartHarness(
            _build_kill_test_app,
            model_script=script,
            **store_location,
        ) as harness:
            app = await harness.kill_during_model_call(_worker_request(session_id), turn=1)
            assert app is harness.app
            assert harness.generation == 2
            assert harness.remaining_model_turns == 1
            assert harness.model_requests == ()

            stage = await app.session_store.load_active_model_completion_stage(session_id)
            assert stage is not None

            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            step = await harness.resume(session_id, messages=[Message.text("user", "Still there?")])
            assert step.completed
            assert step.final_text == "Recovered after kill."
            assert harness.remaining_model_turns == 0
            assert len(harness.model_requests) == 1

    asyncio.run(scenario())


def test_kill_during_second_model_call_consumes_first_turn_only(tmp_path: Path) -> None:
    log_path = tmp_path / "notes.log"
    session_id = f"kill-turn-2-{uuid4().hex}"
    script = [
        call("record_note", {"note": "first-turn"}, "note-1"),
        final("Completed on resumed second turn."),
    ]
    factory = functools.partial(_build_kill_test_app, log_path=log_path)

    async def scenario() -> None:
        async with RestartHarness(factory, model_script=script, store_dir=tmp_path) as harness:
            await harness.kill_during_model_call(_worker_request(session_id), turn=2)
            assert log_path.read_text(encoding="utf-8").splitlines() == ["first-turn"]
            assert harness.remaining_model_turns == 1
            assert harness.model_requests == ()

            stage = await harness.app.session_store.load_active_model_completion_stage(session_id)
            assert stage is not None

            await harness.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            step = await harness.resume(
                session_id, messages=[Message.text("user", "Finish after turn 2 kill.")]
            )
            assert step.completed
            assert step.final_text == "Completed on resumed second turn."
            assert harness.remaining_model_turns == 0
            assert len(harness.model_requests) == 1
            await harness.assert_tool_ran_once(session_id, "record_note")
            assert log_path.read_text(encoding="utf-8").splitlines() == ["first-turn"]

    asyncio.run(scenario())


def test_kill_at_event_tool_call_started_persists_event_and_recovers(
    store_location: dict[str, Any],
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "notes.log"
    session_id = f"kill-event-{uuid4().hex}"
    script = [
        call("record_note", {"note": "after-start"}, "note-1"),
        final("Done after event kill."),
    ]
    factory = functools.partial(_build_kill_test_app, log_path=log_path)

    async def scenario() -> None:
        async with RestartHarness(factory, model_script=script, **store_location) as harness:
            await harness.kill_at_event(
                _worker_request(session_id),
                EventType.TOOL_CALL_STARTED,
            )
            history = await harness.events(session_id)
            assert any(event.type == EventType.TOOL_CALL_STARTED for event in history)
            assert not any(event.type == EventType.TOOL_CALL_COMPLETED for event in history)
            assert not log_path.exists()
            assert harness.remaining_model_turns == 1

            await harness.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            step = await harness.resume(
                session_id, messages=[Message.text("user", "Continue after crash.")]
            )
            assert step.completed
            assert step.final_text == "Done after event kill."
            assert harness.remaining_model_turns == 0

    asyncio.run(scenario())


def test_kill_at_second_model_text_delta_keeps_open_stage_and_preserves_turn(
    tmp_path: Path,
) -> None:
    session_id = f"kill-delta-{uuid4().hex}"
    script = [
        [
            ModelStreamEvent.text_delta("Part one. "),
            ModelStreamEvent.text_delta("Part two."),
            ModelStreamEvent.completed(),
        ]
    ]

    async def scenario() -> None:
        async with RestartHarness(
            _build_kill_test_app,
            model_script=script,
            store_dir=tmp_path,
        ) as harness:
            await harness.kill_at_event(
                _worker_request(session_id),
                EventType.MODEL_TEXT_DELTA,
                occurrence=2,
            )
            stage = await harness.app.session_store.load_active_model_completion_stage(session_id)
            assert stage is not None
            assert harness.remaining_model_turns == 1

            await harness.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            step = await harness.resume(
                session_id, messages=[Message.text("user", "Retry after delta crash.")]
            )
            assert step.completed
            assert step.final_text == "Part one. Part two."
            assert harness.remaining_model_turns == 0

    asyncio.run(scenario())


def test_kill_at_event_after_retried_model_error_counts_error_batch(tmp_path: Path) -> None:
    log_path = tmp_path / "notes.log"
    session_id = f"kill-retry-error-{uuid4().hex}"
    retryable_503 = ModelProviderError(
        "Service unavailable",
        provider="scripted",
        status_code=503,
        retryable=True,
    )
    script = [
        [
            ModelStreamEvent.error("Service unavailable", cause=retryable_503),
            ModelStreamEvent.completed(),
        ],
        call("record_note", {"note": "after-retry"}, "note-retry"),
        final("Final answer after retry and kill."),
    ]
    factory = functools.partial(_build_kill_test_app, log_path=log_path)
    request = RunRequest(
        agent_name="worker",
        session_id=session_id,
        messages=[Message.text("user", "Run the step.")],
        retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0, jitter_s=0.0),
    )

    async def scenario() -> None:
        async with RestartHarness(factory, model_script=script, store_dir=tmp_path) as harness:
            await harness.kill_at_event(
                request,
                EventType.TOOL_CALL_STARTED,
            )
            history = await harness.events(session_id)
            assert any(event.type == EventType.MODEL_ERROR for event in history)
            assert any(event.type == EventType.TOOL_CALL_STARTED for event in history)
            assert not log_path.exists()
            assert harness.remaining_model_turns == 1

            await harness.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            step = await harness.resume(
                session_id, messages=[Message.text("user", "Continue after retry crash.")]
            )
            assert step.completed
            assert step.final_text == "Final answer after retry and kill."
            assert harness.remaining_model_turns == 0
            assert not log_path.exists()

    asyncio.run(scenario())


def test_kill_supports_resume_request_and_ignores_prior_event_deliveries(tmp_path: Path) -> None:
    log_path = tmp_path / "notes.log"
    session_a = f"kill-a-{uuid4().hex}"
    session_b = f"kill-b-{uuid4().hex}"
    script = [
        call("record_note", {"note": "a-1"}, "note-a"),
        final("First step."),
        final("Resumed step."),
    ]
    factory = functools.partial(_build_kill_test_app, log_path=log_path)

    async def scenario() -> None:
        async with RestartHarness(factory, model_script=script, store_dir=tmp_path) as harness:
            # First kill leaves a persisted TOOL_CALL_STARTED side-effect claim leased in the DB.
            await harness.kill_at_event(
                _worker_request(session_a),
                EventType.TOOL_CALL_STARTED,
            )
            # Run session_b to completion in parent, then kill a ResumeRequest during its model call.
            first = await harness.run(_worker_request(session_b))
            assert first.completed
            assert first.final_text == "First step."

            await harness.kill_during_model_call(
                ResumeRequest(session_id=session_b, messages=[Message.text("user", "More.")]),
                turn=1,
            )
            stage = await harness.app.session_store.load_active_model_completion_stage(session_b)
            assert stage is not None
            await harness.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            resumed = await harness.resume(session_b, messages=[Message.text("user", "Again.")])
            assert resumed.completed
            assert resumed.final_text == "Resumed step."

            # A second kill_at_event on a run without tools must fail loudly rather than
            # matching session_a's earlier TOOL_CALL_STARTED event.
            with pytest.raises(RuntimeError, match="event tool.call.started.*was not reached"):
                await harness.kill_at_event(
                    ResumeRequest(
                        session_id=session_b, messages=[Message.text("user", "No tool.")]
                    ),
                    EventType.TOOL_CALL_STARTED,
                )

    asyncio.run(scenario())


def test_kill_fails_loudly_when_point_is_never_reached(tmp_path: Path) -> None:
    async def scenario() -> None:
        # 1. Run completes before target model turn.
        async with RestartHarness(
            _build_kill_test_app,
            model_script=[final("Only one turn.")],
            store_dir=tmp_path / "turn-missed",
        ) as harness:
            with pytest.raises(
                RuntimeError,
                match=r"Kill point 'model call turn 5' was not reached:.*completed.*1 model call",
            ):
                await harness.kill_during_model_call(_worker_request("s-turn"), turn=5)

        # 2. Run completes without emitting the target event.
        async with RestartHarness(
            _build_kill_test_app,
            model_script=[final("No tool calls.")],
            store_dir=tmp_path / "event-missed",
        ) as harness:
            with pytest.raises(
                RuntimeError,
                match=r"Kill point 'event tool\.call\.started' was not reached:.*completed",
            ):
                await harness.kill_at_event(
                    _worker_request("s-event"),
                    EventType.TOOL_CALL_STARTED,
                )

        # 3. Child raises an exception: error includes point, exception, and traceback.
        async with RestartHarness(
            _raising_kill_factory,
            model_script=[final("Unreached.")],
            store_dir=tmp_path / "child-raises",
        ) as harness:
            with pytest.raises(RuntimeError) as exc_info:
                await harness.kill_during_model_call(_worker_request("s-raise"), turn=1)
            message = str(exc_info.value)
            assert "model call turn 1" in message
            assert "ValueError: boom inside spawned child factory" in message
            assert "Traceback (most recent call last):" in message
            assert "_raising_kill_factory" in message

        # 4. Child dies in another way without reaching the kill point.
        async with RestartHarness(
            _exiting_kill_factory,
            model_script=[final("Unreached.")],
            store_dir=tmp_path / "child-exits",
        ) as harness:
            with pytest.raises(
                RuntimeError,
                match=r"Kill point 'model call turn 1' was not reached:.*exit code 9",
            ):
                await harness.kill_during_model_call(_worker_request("s-exit"), turn=1)

    asyncio.run(scenario())


def test_kill_refuses_closure_factory_before_anything_runs(tmp_path: Path) -> None:
    ledger = RefundLedger()
    calls = 0

    def closure_factory(**parts: Any) -> CayuApp:
        nonlocal calls
        calls += 1
        return build_app(ledger=ledger, **parts)

    async def scenario() -> None:
        async with RestartHarness(
            closure_factory,
            model_script=[final("Hello.")],
            store_dir=tmp_path,
        ) as harness:
            initial_app = await harness.start()
            assert calls == 1
            assert harness.generation == 1

            with pytest.raises(TypeError, match="importable.*functools\\.partial.*not a closure"):
                await harness.kill_during_model_call(refund_request("s-closure"), turn=1)
            with pytest.raises(TypeError, match="importable.*functools\\.partial.*not a closure"):
                await harness.kill_at_event(
                    refund_request("s-closure"),
                    EventType.TOOL_CALL_STARTED,
                )

            # Parent generation was never closed and closure was never invoked again.
            assert calls == 1
            assert harness.generation == 1
            assert harness.app is initial_app
            assert await initial_app.session_store.load("s-closure") is None

    asyncio.run(scenario())


def test_kill_forwards_picklable_clock_to_child_stores(tmp_path: Path) -> None:
    moment = datetime(2026, 6, 15, 10, 30, 0, tzinfo=UTC)
    clock = functools.partial(_fixed_clock, moment)
    clock_log = tmp_path / "child-clocks.log"
    factory = functools.partial(
        _build_clock_recording_kill_app,
        clock_log=clock_log,
        clock=clock,
    )
    session_id = f"kill-clock-{uuid4().hex}"

    async def scenario() -> None:
        async with RestartHarness(
            factory,
            model_script=[final("Recovered on clock.")],
            store_dir=tmp_path,
            clock=clock,
        ) as harness:
            await harness.kill_during_model_call(_worker_request(session_id), turn=1)
            lines = clock_log.read_text(encoding="utf-8").splitlines()
            expected = f"{moment.isoformat()}|{moment.isoformat()}"
            # First line is from the killed child; second is from the rebuilt parent generation.
            assert lines == [expected, expected]

            await harness.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            step = await harness.resume(session_id, messages=[Message.text("user", "Continue.")])
            assert step.completed
            assert step.final_text == "Recovered on clock."

    asyncio.run(scenario())


def test_kill_refuses_unpicklable_clock_before_anything_runs(tmp_path: Path) -> None:
    moment = datetime(2026, 6, 15, 10, 30, 0, tzinfo=UTC)

    def closure_clock() -> datetime:
        return moment

    async def scenario() -> None:
        async with RestartHarness(
            _build_kill_test_app,
            model_script=[final("Hello.")],
            store_dir=tmp_path,
            clock=closure_clock,
        ) as harness:
            initial_app = await harness.start()
            assert harness.generation == 1

            with pytest.raises(
                TypeError, match="clock must be importable.*functools\\.partial.*not a closure"
            ):
                await harness.kill_during_model_call(_worker_request("s-clock"), turn=1)
            with pytest.raises(
                TypeError, match="clock must be importable.*functools\\.partial.*not a closure"
            ):
                await harness.kill_at_event(
                    _worker_request("s-clock"),
                    EventType.TOOL_CALL_STARTED,
                )

            assert harness.generation == 1
            assert harness.app is initial_app
            assert await initial_app.session_store.load("s-clock") is None

    asyncio.run(scenario())
