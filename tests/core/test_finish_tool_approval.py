"""``CayuApp.finish_tool_approval``: a stored decision survives the process that took it."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing
import os
import sqlite3
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from tests.core.session_store_conformance.support import (
    _new_postgres_store,
    _open_peer_store,
    _open_store,
    _public_authority_alias_codec,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_foreground_subagent_recovery import _identity, _Provider
from tests.core.test_human_review import CONTEXT, ReviewPolicy, decision, make_app, pause, resolve
from tests.runtime.authorization_grant_support import GatedPolicy

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals import (
    AllowedActorsGrantAuthority,
    InMemoryToolAuthorizationGrantStore,
    ResolutionActor,
    ToolApprovalDecision,
    ToolApprovalFinishRefusal,
    ToolApprovalFinishRefused,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
    ToolAuthorizationGrantPolicy,
    ToolAuthorizationGrantRequest,
    ToolAuthorizationGrantScopeKind,
    ToolAuthorizationGrantService,
)
from cayu.approvals.user_input import UserInputResponse
from cayu.environments import (
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    EnvironmentSpec,
)
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._abandoned_session_recovery import _abandoned_execution
from cayu.runtime._approval_support import RESOLUTION_DIGEST_FIELDS
from cayu.runtime._foreground_gate_continuation import _key
from cayu.runtime._stored_approval import (
    FIELDS_FOUND_ELSEWHERE,
    FIELDS_IN_THE_INTENT,
    KEPT_FIELDS,
    LATEST_FIELDS,
    PUBLISHED_FIELDS,
    resolution_digest,
)
from cayu.runtime.loop_policies import LoopPolicy
from cayu.sessions import (
    IncompleteSessionRecoveryRequest,
    InterruptSessionRequest,
    PendingActionQuery,
    SessionStatus,
    run_once,
    run_once_attempt_id,
)
from cayu.sessions._pending_approval_reader import (
    APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY as DECISION,
)
from cayu.sessions._pending_approval_reader import (
    APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY as REQUEST,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.execution import SessionExecutionConfig
from cayu.sessions.pending_actions import pending_action_checkpoint_metrics
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionClosedConflict, SessionStatusConflict
from cayu.sessions.recovery import SessionExecutionInProgress
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import InMemoryTaskStore, TaskCreate
from cayu.tasks.handoff import TaskInterruptedHandoffRequest
from cayu.tasks.records import TaskClaimLost, TaskStatus
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.tools.user_input import UserInputTool
from cayu.vaults.redaction import SecretRedactor

__all__ = ["conformance_postgres_dsn", "session_store_case"]

Refusal = ToolApprovalFinishRefusal
SESSION = "pays"
ADA = ResolutionActor(subject="ada", claims={"role": "treasurer"})
NOW = datetime(2026, 3, 2, 12, tzinfo=UTC)
SAVED = ("claimed", EventType.SESSION_RESUMED, EventType.TOOL_CALL_APPROVED)


class _Died(Exception):
    pass


def _tool(effect: ToolEffect, paid: list[dict], tool_name: str = "pay", seen=None) -> Tool:
    class Pay(Tool):
        spec = ToolSpec(
            name=tool_name,
            description="Pay one invoice.",
            input_schema={"type": "object", "properties": {"amount": {"type": "integer"}}},
            effect=effect,
            max_terminal_payload_bytes=4096,
            execution_profile_identity=_identity(tool_name),
        )

        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            paid.append(dict(args))
            if seen is not None:
                deadline = str(ctx.execution_deadline.expires_at).split("+")[0]
                seen.append((tool_name, dict(args), ctx.metadata, deadline))
            return ToolResult(content="Paid.")

    return Pay()


class _Factory(EnvironmentFactory):
    def __init__(self, scope: str) -> None:
        self.scope = scope

    @property
    def secret_resolution_scope(self):
        return self.scope

    @property
    def execution_profile_identity(self):
        return _identity(f"{self.scope}-factory")

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        return EnvironmentFactoryResult(Environment(EnvironmentSpec(name=request.environment_name)))


class _Host:
    """One process: an application on the case's durable store."""

    def __init__(self, store, *, effect=ToolEffect.IDEMPOTENT, calls=1, now=NOW, **options):
        self.store, self.paid, self.now, self.dead = store, [], now, False
        self.seen, factory = [], options.pop("factory", None)
        done = [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]
        asks = [
            ModelStreamEvent.tool_call(id=f"call-{n}", name="pay", arguments={"amount": n})
            for n in range(1, calls + 1)
        ]
        self.provider = _Provider([[*asks, ModelStreamEvent.completed()], done])
        self.done, self.asks = done, [*asks, ModelStreamEvent.completed()]
        expires = options.pop("expires", None)
        policy = options.pop("policy", None) or AlwaysRequireApprovalToolPolicy(
            tools=["pay"], expires_in_seconds=expires
        )
        self.app = CayuApp(
            session_store=store, enable_logging=False, clock=lambda: self.now, **options
        )
        self.app.register_provider(self.provider, default=True)
        self.app.register_agent(
            AgentSpec(name="payer", model="test"),
            tools=[
                _tool(effect, self.paid, seen=self.seen),
                _tool(ToolEffect.NONE, [], "look", self.seen),
            ],
            tool_policy=policy,
        )
        if factory is not None:
            self.app.register_environment_factory(
                EnvironmentSpec(name=factory, execution_profile_identity=_identity(factory)),
                _Factory(factory),
                default=True,
            )

    async def ask(self, **fields) -> None:
        run = RunRequest(
            agent_name="payer", session_id=SESSION, messages=[Message.text("user", "pay")], **fields
        )
        async for _ in self.app.run(run):
            pass

    async def request(self, decision="approve", **fields) -> ToolApprovalRequest:
        page = await self.app.session_store.query_pending_actions(
            PendingActionQuery(session_id=SESSION)
        )
        action = page.actions[0]
        return ToolApprovalRequest(
            session_id=SESSION,
            approval_id=action.approval_id,
            tool_round_id=action.round_id,
            tool_call_id=action.tool_call_id,
            decision=ToolApprovalDecision(decision),
            **{"resolved_by": ADA, "reason": "Due today.", **fields},
        )

    async def resolve_and_die(self, request, point, count: int = 1, *, hard=False) -> None:
        """Send the decision; nothing reaches the store once it holds ``point``."""

        async def die() -> None:
            if hard:
                os._exit(9)
            self.dead = True
            await self.store.close()

        epoch = (await self.store.load(SESSION)).run_epoch
        deadline = request.execution_deadline

        async def reached() -> bool:
            if point == "claimed":
                claimed = (await self.store.load(SESSION)).run_epoch > epoch
                return claimed and DECISION in await self.store.load_checkpoint(SESSION)
            if point == "timed":  # The session has the request's deadline from here on.
                now = (await self.store.load(SESSION)).execution_deadline
                return deadline is not None and now.expires_at == deadline.expires_at
            if point == "bound":  # A round that starts child sessions keeps its request.
                key = _key("approval", request.approval_id, resolution_digest(request))
                return await self.store.load_session_operation(SESSION, key) is not None
            if point == "staged":
                waiting = (await self.store.load_checkpoint(SESSION)).get("pending_tool_round")
                return bool((waiting or {}).get("staged_terminals"))
            # An external call is recorded as started before anything may send it.
            return point == "prepared" and bool(await self.events(EventType.TOOL_CALL_STARTED))

        def cut_after(write):
            async def cut(*args, **kwargs):
                result = await write(*args, **kwargs)
                if await reached():
                    await die()
                    raise _Died
                return result

            return cut

        store = self.app._runtime_session_store
        writes = ("apply_invocation_lifecycle_command", "publish_session_operation")
        for name in (*writes, "transform_checkpoint"):
            setattr(store, name, cut_after(getattr(store, name)))
        deadlines = self.app.session_store  # Written through the application's own store.
        deadlines.replace_execution_deadline = cut_after(deadlines.replace_execution_deadline)
        stream = self.app.resolve_tool_approval(request)
        try:
            async for event in stream:
                closed = event.payload.get("cleared") is True
                count -= closed if point == "closed" else event.type is point
                if count == 0:
                    await die()
                    await stream.aclose()
        except Exception:
            if not self.dead:
                raise
        assert self.dead

    async def resolve_and_close(self, request, point) -> None:
        """Send the decision and close its stream at ``point``; the process lives on."""

        async with contextlib.aclosing(self.app.resolve_tool_approval(request)) as stream:
            async for event in stream:
                if event.type is point:
                    return
        raise AssertionError(point)

    async def recover(self) -> None:
        await self.app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=SESSION)
        )

    async def finish(self, request, **fields) -> list:
        stream = self.app.finish_tool_approval(SESSION, approval_id=request.approval_id, **fields)
        return [event async for event in stream]

    async def refusal(self, request, **fields) -> ToolApprovalFinishRefusal:
        before = await self.store.load_checkpoint(SESSION)
        with pytest.raises(ToolApprovalFinishRefused) as refused:
            await self.finish(request, **fields)
        assert self.paid == [] and await self.store.load_checkpoint(SESSION) == before
        return refused.value.refusal

    async def events(self, kind) -> list:
        return [event for event in await self.store.load_events(SESSION) if event.type is kind]


def _another(case, **options) -> _Host:
    """The application after a restart; its model has only the last answer left to give."""

    kind, folder, dsn = case
    codec = _public_authority_alias_codec()
    store = (
        SQLiteSessionStore(folder / "sessions.sqlite", public_authority_alias_codec=codec)
        if kind == "sqlite"
        else _new_postgres_store(dsn, public_authority_alias_codec=codec)
    )
    host = _Host(store, **options)
    host.provider._responses = [host.done]
    return host


async def _decided_then_died(case, point, decision="approve", *, fields=None, **options):
    host = _Host(await _open_store(case), **options)
    await host.ask()
    request = await host.request(decision, **(fields or {}))
    await host.resolve_and_die(request, point)
    return request


durable = pytest.mark.parametrize("session_store_case", ["sqlite", "postgres"], indirect=True)


@pytest.fixture
def sqlite_case(tmp_path):
    return "sqlite", tmp_path, None


@durable
@pytest.mark.parametrize("effect", [ToolEffect.IDEMPOTENT, ToolEffect.EXTERNAL])
@pytest.mark.parametrize("point", SAVED)
def test_a_decided_call_that_never_started_runs_once(session_store_case, point, effect) -> None:
    async def scenario():
        fields = {"arguments": {"amount": 5}, "metadata": {"invoice": "7"}}
        request = await _decided_then_died(session_store_case, point, effect=effect, fields=fields)
        host = _another(session_store_case, effect=effect)
        stored = await host.store.load_checkpoint(SESSION)
        assert "treasurer" not in str(stored) and stored[REQUEST]["approval_id"]
        await host.recover()
        events = await host.finish(request)
        assert host.paid == [{"amount": 5}]
        assert (await host.store.load(SESSION)).status is SessionStatus.COMPLETED
        resumed = next(event for event in events if event.type is EventType.SESSION_RESUMED)
        assert resumed.payload["resolved_by"]["subject"] == "ada"
        assert resumed.payload["finished_by"]["subject"] == "cayu:approval-recovery"
        (approved,) = await host.events(EventType.TOOL_CALL_APPROVED)
        assert approved.payload["resolved_by"]["subject"] == "ada"
        assert not {DECISION, REQUEST} & set(await host.store.load_checkpoint(SESSION))
        # Everything after that only reads.
        assert await host.finish(request) == []
        async for _ in host.app.resolve_tool_approval(request):
            pass
        assert host.paid == [{"amount": 5}]
        await host.app.aclose()

    asyncio.run(scenario())


@durable
def test_a_denial_is_finished_and_runs_nothing(session_store_case) -> None:
    async def scenario():
        request = await _decided_then_died(session_store_case, SAVED[1], "deny", expires=60)
        # Expired by now: a denial given in time stays the person's.
        host = _another(session_store_case, expires=60, now=NOW + timedelta(minutes=2))
        await host.recover()
        await host.finish(request)
        (denied,) = await host.events(EventType.TOOL_CALL_APPROVAL_DENIED)
        assert denied.payload["resolved_by"]["subject"] == "ada" and not denied.payload["expired"]
        assert host.paid == [] and not await host.events(EventType.TOOL_CALL_APPROVAL_EXPIRED)
        assert (await host.store.load(SESSION)).status is SessionStatus.COMPLETED
        await host.app.aclose()

    asyncio.run(scenario())


@durable
@pytest.mark.parametrize("effect", [ToolEffect.IDEMPOTENT, ToolEffect.EXTERNAL])
def test_a_call_that_may_have_run_is_left_to_a_person(session_store_case, effect) -> None:
    async def scenario():
        started = EventType.TOOL_CALL_STARTED
        request = await _decided_then_died(session_store_case, started, effect=effect)
        host = _another(session_store_case, effect=effect)
        await host.recover()
        assert await host.refusal(request) is Refusal.ALREADY_STARTED
        if effect is ToolEffect.EXTERNAL:  # Only its receipt settles this one.
            await host.app.aclose()
            return
        by_hand = ToolApprovalRecoveryRequest(
            session_id=SESSION,
            approval_id=request.approval_id,
            tool_round_id=request.tool_round_id,
            tool_call_id=request.tool_call_id,
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="Paid.",
        )
        async for _ in host.app.recover_tool_approval(by_hand):
            pass
        assert host.paid == [] and await host.finish(request) == []
        assert (await host.store.load(SESSION)).status is SessionStatus.COMPLETED
        await host.app.aclose()

    asyncio.run(scenario())


@durable
@pytest.mark.parametrize(
    ("point", "effect"),
    [
        # Recovery records an external call that was never sent as failed.
        ("prepared", ToolEffect.EXTERNAL),
        (EventType.TOOL_CALL_COMPLETED, ToolEffect.EXTERNAL),
        (EventType.TOOL_CALL_COMPLETED, ToolEffect.IDEMPOTENT),
        ("closed", ToolEffect.IDEMPOTENT),
    ],
)
def test_a_recorded_outcome_is_used_and_not_repeated(session_store_case, point, effect) -> None:
    async def scenario():
        request = await _decided_then_died(session_store_case, point, effect=effect)
        host = _another(session_store_case, effect=effect)
        await host.recover()
        events = await host.finish(request)
        assert host.paid == [] and bool(events) is (point != "closed")
        assert REQUEST not in await host.store.load_checkpoint(SESSION)
        await host.app.aclose()

    asyncio.run(scenario())


@durable
@pytest.mark.parametrize("point", ["claimed", EventType.TOOL_CALL_APPROVED])
def test_an_approval_that_expired_since_does_not_run(session_store_case, point) -> None:
    async def scenario():
        request = await _decided_then_died(session_store_case, point, expires=60)
        host = _another(session_store_case, expires=60, now=NOW + timedelta(minutes=2))
        await host.recover()
        assert await host.refusal(request) is Refusal.EXPIRED
        await host.app.aclose()

    asyncio.run(scenario())


@durable
def test_a_persons_stop_is_not_undone(session_store_case) -> None:
    async def scenario():
        request = await _decided_then_died(session_store_case, "claimed")
        host = _another(session_store_case)
        stop = InterruptSessionRequest(session_id=SESSION, reason="Wrong supplier.")
        with pytest.raises(TimeoutError):  # Nobody is left to confirm it; recovery does.
            async for _ in host.app.interrupt_session(stop):
                pass
        await host.recover()
        assert await host.refusal(request) is Refusal.NOT_STOPPED_BY_RECOVERY
        await host.app.aclose()

    asyncio.run(scenario())


def _decides_and_dies(case) -> None:
    async def scenario():
        lease = SessionExecutionConfig(heartbeat_interval_seconds=0.2, lease_seconds=1)
        host = _Host(await _open_store(case), session_execution=lease)
        await host.ask()
        await host.resolve_and_die(await host.request(), EventType.SESSION_RESUMED, hard=True)

    asyncio.run(scenario())


@durable
def test_a_lost_process_needs_no_recovery_first(session_store_case) -> None:
    decider = multiprocessing.get_context("spawn").Process(
        target=_decides_and_dies, args=(session_store_case,)
    )
    decider.start()
    decider.join()
    assert decider.exitcode == 9

    async def scenario():
        await asyncio.sleep(1.1)  # The dead process held the session under this lease.
        host = _another(session_store_case)
        waiting = (await host.store.load_checkpoint(SESSION))["pending_tool_approval"]
        async for _ in host.app.finish_tool_approval(SESSION, approval_id=waiting["approval_id"]):
            pass
        assert host.paid == [{"amount": 1}]
        assert (await host.store.load(SESSION)).status is SessionStatus.COMPLETED
        await host.app.aclose()

    asyncio.run(scenario())


@durable
def test_two_processes_finishing_at_once_run_the_call_once(session_store_case) -> None:
    async def scenario():
        request = await _decided_then_died(session_store_case, "claimed")
        one, two = _another(session_store_case), _another(session_store_case)
        await one.recover()
        results = await asyncio.gather(
            one.finish(request), two.finish(request), return_exceptions=True
        )
        assert one.paid + two.paid == [{"amount": 1}]
        lost = [result for result in results if isinstance(result, Exception)]
        expected = (SessionStatusConflict, SessionExecutionInProgress)
        assert all(isinstance(error, expected) for error in lost), lost
        assert (await one.store.load(SESSION)).status is SessionStatus.COMPLETED
        await one.app.aclose()
        await two.app.aclose()

    asyncio.run(scenario())


@durable
def test_a_round_of_several_calls_runs_only_what_is_left(session_store_case) -> None:
    async def scenario():
        # One approval released both calls; the first one's result was stored.
        completed = EventType.TOOL_CALL_COMPLETED
        request = await _decided_then_died(session_store_case, completed, calls=2)
        host = _another(session_store_case, calls=2)
        await host.recover()
        await host.finish(request)
        assert host.paid == [{"amount": 2}]
        assert (await host.store.load(SESSION)).status is SessionStatus.COMPLETED
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("decision", "point"),
    [
        ("deny", "claimed"),
        *(("approve", point) for point in (*SAVED, EventType.TOOL_CALL_COMPLETED)),
    ],
)
def test_an_attempt_that_got_its_decision_is_not_replaced(sqlite_case, decision, point) -> None:
    """``run_once(attempts=2)`` starts work again only if a person's answer didn't reach it."""

    async def scenario():
        request = await _decided_then_died(sqlite_case, point, decision)
        host = _another(sqlite_case)
        # Its worker is gone, and it is settled as ``run_once`` settles such an attempt.
        with _abandoned_execution(await host.store.load(SESSION), reconciles_orphan=True):
            await host.recover()
        work = RunRequest(
            agent_name="payer", session_id=SESSION, messages=[Message.text("user", "pay")]
        )
        kept = await run_once(host.app, work, attempts=2)
        assert (kept.session_id, kept.status) == (SESSION, SessionStatus.INTERRUPTED)
        await host.finish(request)
        done = await run_once(host.app, work, attempts=2)
        assert (done.session_id, done.status) == (SESSION, SessionStatus.COMPLETED)
        assert await host.store.load(run_once_attempt_id(SESSION, 2)) is None
        assert len(host.paid) == int(decision == "approve" and point in SAVED)
        await host.app.aclose()

    asyncio.run(scenario())


def test_an_attempt_that_failed_after_its_approval_is_not_replaced(sqlite_case) -> None:
    async def scenario():
        host = _Host(await _open_store(sqlite_case))
        host.provider._responses = [host.asks]  # The model has no answer to the result.
        await host.ask()
        request = await host.request()
        for _ in range(2):
            async for _ in host.app.resolve_tool_approval(request):
                pass
            work = RunRequest(
                agent_name="payer", session_id=SESSION, messages=[Message.text("user", "pay")]
            )
            kept = await run_once(host.app, work, attempts=2)
            assert (kept.session_id, kept.status) == (SESSION, SessionStatus.FAILED)
        assert host.paid == [{"amount": 1}]
        assert await host.store.load(run_once_attempt_id(SESSION, 2)) is None
        await host.app.aclose()

    asyncio.run(scenario())


def test_a_round_with_a_started_sibling_is_refused(sqlite_case) -> None:
    async def scenario():
        host = _Host(await _open_store(sqlite_case), calls=2)
        await host.ask()
        request = await host.request()
        await host.resolve_and_die(request, EventType.TOOL_CALL_STARTED, count=2)
        host = _another(sqlite_case, calls=2)
        await host.recover()
        assert await host.refusal(request) is Refusal.ALREADY_STARTED
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("decision", ["approve", "deny"])
@pytest.mark.parametrize(
    "metadata",
    [{"note": "obviously-fake-secret"}, {"obviously-fake-secret": "note"}, {"pin-zq47xw": True}],
)
def test_metadata_with_a_secret_needs_the_request_itself(sqlite_case, metadata, decision) -> None:
    async def scenario():
        # The short one hides inside a key, which only the strictest check finds.
        options = {"secret_redactor": SecretRedactor(["obviously-fake-secret", "zq47xw"])}
        actor = ResolutionActor(subject="ada", tenant="obviously-fake-secret")
        fields = {"metadata": metadata, "resolved_by": actor}
        request = await _decided_then_died(
            sqlite_case, "claimed", decision, fields=fields, **options
        )
        host = _another(sqlite_case, **options)
        stored = str(await host.store.load_checkpoint(SESSION))
        assert "obviously-fake-secret" not in stored and "zq47xw" not in stored
        await host.recover()
        assert await host.refusal(request) is Refusal.REQUEST_HELD_SECRET
        async for _ in host.app.resolve_tool_approval(request):
            pass
        assert host.paid == ([{"amount": 1}] if decision == "approve" else [])
        await host.app.aclose()

    asyncio.run(scenario())


def test_every_field_of_a_request_has_its_place() -> None:
    """A new field must be kept, published or found elsewhere: decide before adding it."""

    fields = {*ToolApprovalRequest.model_fields, *ToolApprovalRequest.__private_attributes__}
    places = [*KEPT_FIELDS, *PUBLISHED_FIELDS, *FIELDS_IN_THE_INTENT, *FIELDS_FOUND_ELSEWHERE]
    assert sorted(places) == sorted(fields)


def test_what_an_equal_request_may_change_has_its_rule() -> None:
    """A field that leaves the digest may differ in a retry: say what becomes of it."""

    fields = {*ToolApprovalRequest.model_fields, *ToolApprovalRequest.__private_attributes__}
    may_differ = [*LATEST_FIELDS, *FIELDS_FOUND_ELSEWHERE]
    assert sorted(may_differ) == sorted(fields - RESOLUTION_DIGEST_FIELDS)
    # And what can't differ: a copy of it is as good as the first.
    fixed = {"metadata", *PUBLISHED_FIELDS, *FIELDS_IN_THE_INTENT}
    assert fixed == RESOLUTION_DIGEST_FIELDS


def test_live_loop_policies_have_to_be_passed_again(sqlite_case) -> None:
    class Watch(LoopPolicy):
        execution_profile_identity = _identity("watch")

    async def scenario():
        policies = (Watch(),)
        host = _Host(await _open_store(sqlite_case))
        await host.ask(loop_policies=policies)
        request = await host.request(loop_policies=policies)
        await host.resolve_and_die(request, "claimed")
        host = _another(sqlite_case)
        await host.recover()
        assert await host.refusal(request) is Refusal.LOOP_POLICIES_REQUIRED
        await host.finish(request, loop_policies=policies)
        assert host.paid == [{"amount": 1}]
        await host.app.aclose()

    asyncio.run(scenario())


def test_a_decision_stored_by_an_older_release_is_refused(sqlite_case) -> None:
    async def scenario():
        request = await _decided_then_died(sqlite_case, "claimed")
        host = _another(sqlite_case)
        await host.recover()

        def older(_session, checkpoint, _now):
            return {key: value for key, value in checkpoint.items() if key != REQUEST}

        await host.store.transform_checkpoint_with_store_time(SESSION, older)
        assert await host.refusal(request) is Refusal.REQUEST_NOT_STORED
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("point", ["claimed", "closed"])
def test_a_closed_session_is_not_continued(sqlite_case, point) -> None:
    async def scenario():
        request = await _decided_then_died(sqlite_case, point)
        host = _another(sqlite_case)
        await host.recover()
        await host.app.close_session(SESSION, reason="Not needed any more.")
        if point == "closed":  # The approval had closed before the session did.
            assert await host.finish(request) == []
        else:
            with pytest.raises(SessionClosedConflict, match="closed for good"):
                await host.finish(request)
        assert host.paid == []
        await host.app.aclose()

    asyncio.run(scenario())


def test_an_undecided_approval_yields_nothing_and_still_waits(sqlite_case) -> None:
    async def scenario():
        host = _Host(await _open_store(sqlite_case))
        await host.ask()
        request = await host.request()
        assert await host.finish(request) == [] and host.paid == []
        assert (await host.request()).approval_id == request.approval_id
        with pytest.raises(KeyError):
            stream = host.app.finish_tool_approval("nobody", approval_id=request.approval_id)
            [event async for event in stream]
        await host.app.aclose()

    asyncio.run(scenario())


class _Delegating(_Host):
    """The approved call runs a child session, which asks a person something of its own."""

    def __init__(self, store, turns, *, now=NOW, expires=None, gated=("subagent",)) -> None:
        self.store, self.paid, self.now, self.dead = store, [], now, False
        self.app = CayuApp(session_store=store, enable_logging=False, clock=lambda: self.now)
        self.app.register_provider(_Provider(turns), default=True)
        child = SubagentTool(
            self.app,
            agents={"child": SubagentSpec(agent_name="child")},
            execution_profile_identity=_identity("delegate"),
        )
        self.app.register_agent(
            AgentSpec(name="payer", model="test"),
            tools=[child, _tool(ToolEffect.IDEMPOTENT, self.paid)],
            tool_policy=AlwaysRequireApprovalToolPolicy(
                tools=list(gated), expires_in_seconds=expires
            ),
        )
        self.app.register_agent(AgentSpec(name="child", model="test"), tools=[UserInputTool()])


def _says(text: str) -> list:
    return [ModelStreamEvent.text_delta(text), ModelStreamEvent.completed()]


def test_a_finished_call_may_wait_for_its_child_session(sqlite_case) -> None:
    delegate = {"agent": "child", "task": "work"}

    def call(name, arguments):
        asked = ModelStreamEvent.tool_call(id=f"call-{name}", name=name, arguments=arguments)
        return [asked, ModelStreamEvent.completed()]

    async def scenario():
        host = _Delegating(await _open_store(sqlite_case), [call("subagent", delegate)])
        await host.ask()
        request = await host.request(metadata={"invoice": "7"})
        await host.resolve_and_die(request, "claimed")
        store = SQLiteSessionStore(
            sqlite_case[1] / "sessions.sqlite",
            public_authority_alias_codec=_public_authority_alias_codec(),
        )
        asks = call("ask_user", {"question": "Which account?"})
        host = _Delegating(store, [asks, _says("Child done."), _says("Done.")])
        await host.recover()
        await host.finish(request)
        [child] = (await store.list_sessions(SessionQuery(parent_session_id=SESSION))).sessions
        waiting = (await store.load_checkpoint(child.id))["pending_user_input"]["input_id"]
        answer = UserInputResponse(session_id=child.id, input_id=waiting, answer="The first.")
        async for _ in host.app.resolve_user_input(answer):
            pass
        # Delivering the child's result continues the parent under the same decision.
        assert (await store.load(SESSION)).status is SessionStatus.COMPLETED
        assert REQUEST not in await store.load_checkpoint(SESSION)
        await host.app.aclose()

    asyncio.run(scenario())


def test_a_delegated_round_refuses_changed_settings_before_it_keeps_them(sqlite_case) -> None:
    async def scenario():
        delegate = ModelStreamEvent.tool_call(
            id="call-1", name="subagent", arguments={"agent": "child", "task": "work"}
        )
        store = await _open_store(sqlite_case)
        host = _Delegating(store, [[delegate, ModelStreamEvent.completed()]])
        await host.ask(max_steps=9)
        request = await host.request()
        await host.resolve_and_die(request, "bound")
        store = SQLiteSessionStore(
            sqlite_case[1] / "sessions.sqlite",
            public_authority_alias_codec=_public_authority_alias_codec(),
        )
        host = _Delegating(store, [_says("Child done."), _says("Done.")])
        await host.recover()
        before = await store.load(SESSION), await store.load_checkpoint(SESSION)
        with pytest.raises(SessionRunFenced):
            async for _ in host.app.resolve_tool_approval(
                request.model_copy(update={"max_steps": 9})
            ):
                pass
        assert (await store.load(SESSION), await store.load_checkpoint(SESSION)) == before
        await host.finish(request)
        assert (await store.load(SESSION)).status is SessionStatus.COMPLETED
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("session_store_case", ["memory", "sqlite", "postgres"], indirect=True)
def test_a_stored_decision_is_marked_beside_its_checkpoint(session_store_case) -> None:
    async def scenario():
        store = await _open_store(session_store_case)
        host = _Host(store)
        await host.ask()
        waiting = await store.load_checkpoint(SESSION)
        assert pending_action_checkpoint_metrics(waiting)[2] == 5
        await host.resolve_and_close(await host.request(), EventType.SESSION_RESUMED)
        decided = await store.load_checkpoint(SESSION)
        assert pending_action_checkpoint_metrics(decided)[2] == 5 | 32
        kind, folder, dsn = session_store_case
        read = "SELECT pending_action_flags FROM cayu_checkpoints"
        if kind != "memory":
            connect = sqlite3.connect if kind == "sqlite" else psycopg.connect
            target = folder / "sessions.sqlite" if kind == "sqlite" else dsn
            with contextlib.closing(connect(target)) as connection:
                assert connection.execute(read).fetchall() == [(5 | 32,)]
        await host.app.aclose()

    asyncio.run(scenario())


@durable
def test_a_reviewed_decision_is_finished_without_a_new_review(session_store_case) -> None:
    async def scenario():
        store = await _open_store(session_store_case)
        app, _, _ = make_app(store, ReviewPolicy(), approval=True)
        await pause(app)
        view = await app.inspect_human_review("review-session", context=CONTEXT)
        request = decision(view, approval=True)
        apply = app._runtime_session_store.apply_invocation_lifecycle_command

        async def claiming(command):
            result = await apply(command)
            if DECISION in await store.load_checkpoint("review-session"):
                await store.close()
                raise _Died
            return result

        app._runtime_session_store.apply_invocation_lifecycle_command = claiming
        with pytest.raises(Exception):
            await resolve(app, request)
        store = await _open_peer_store(session_store_case, store)
        app, _, tool = make_app(store, ReviewPolicy(), approval=True, resumed=True)
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="review-session")
        )
        async for _ in app.finish_tool_approval("review-session", approval_id=view.interaction_id):
            pass
        assert tool.calls == [{"value": "morning"}]
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("leased", [True, False])
def test_a_tasks_call_is_finished_under_its_worker(sqlite_case, leased) -> None:
    async def scenario():
        now = datetime.now(UTC)
        tasks = InMemoryTaskStore(ownership_clock=lambda: now)
        await tasks.create_task(TaskCreate(task_id="pay-7", type="pay"))
        held = await tasks.claim_task("worker-1", lease_seconds=60)
        host = _Host(await _open_store(sqlite_case), task_store=tasks)
        await host.ask(
            task_id="pay-7",
            task_worker_id="worker-1",
            task_lease_expires_at=held.lease_expires_at,
        )
        request = await host.request(task_worker_id="worker-1")
        await host.resolve_and_die(request, "claimed")
        host = _another(sqlite_case, task_store=tasks)
        worker = {"task_worker_id": "worker-1"}
        if not leased:
            now += timedelta(minutes=2)
        await host.recover()
        for wrong in ({}, {"task_worker_id": "worker-2"}, *(() if leased else (worker,))):
            with pytest.raises(TaskClaimLost):
                await host.finish(request, **wrong)
        if not leased:
            task, session = await tasks.load_task("pay-7"), await host.store.load(SESSION)
            await tasks.recover_interrupted_task_worker(
                TaskInterruptedHandoffRequest(
                    task_id=task.id,
                    worker_id="worker-1",
                    claim_generation=task.claim_generation,
                    session_id=SESSION,
                    session_instance_id=session.instance_id,
                    session_run_epoch=session.run_epoch,
                    handoff_id="handoff-1",
                )
            )
            handoff = await tasks.claim_interrupted_task_continuation(
                "worker-2", handoff_id="handoff-2", task_id="pay-7"
            )
            assert handoff.task is not None
            worker = {"task_worker_id": "worker-2", "task_handoff_id": "handoff-2"}
        await host.finish(request, **worker)
        assert host.paid == [{"amount": 1}]
        assert (await tasks.load_task("pay-7")).status is TaskStatus.COMPLETED
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("grant", ["kept", "lost"])
@pytest.mark.parametrize("minutes", [1, 10])
def test_an_approval_that_came_with_a_grant_is_finished_without_a_new_one(
    tmp_path, grant, minutes
) -> None:
    grants, now = InMemoryToolAuthorizationGrantStore(), [NOW]

    def process():
        policy = ToolAuthorizationGrantPolicy(
            policy_id="payments",
            store=grants,
            grantable={"pay": "tool_call"},
            then=GatedPolicy(),
            clock=lambda: now[0],
        )
        host = _another(("sqlite", tmp_path, None), now=now[0], policy=policy)
        service = ToolAuthorizationGrantService(
            host.app,
            store=grants,
            authority=AllowedActorsGrantAuthority(creators=[ADA.subject]),
            clock=lambda: now[0],
        )
        return host, service

    async def scenario():
        lost, service = process()
        lost.provider._responses.insert(0, lost.asks)
        await lost.ask()
        request = await lost.request()
        claim = lost.app._runtime_session_store.apply_invocation_lifecycle_command

        async def claim_and_die(command):
            await claim(command)
            await lost.store.close()
            raise ConnectionError("the process stopped after it stored the decision")

        lost.app._runtime_session_store.apply_invocation_lifecycle_command = claim_and_die
        terms = ToolAuthorizationGrantRequest(
            scope=ToolAuthorizationGrantScopeKind.SESSION, expires_in_seconds=180
        )
        with contextlib.suppress(Exception):
            async for _ in service.approve_and_grant(request, terms):
                pass
        (staged,) = await service.list_grants()
        if grant == "lost":
            grants._grants.clear()

        now[0] += timedelta(minutes=minutes)
        host, service = process()
        await host.recover()
        await host.finish(request)
        assert lost.paid == [] and host.paid == [{"amount": 1}]
        assert await service.list_grants() == ((staged,) if grant == "kept" else ())
        # A grant that its store still has becomes active as after any lost process, until
        # the end it was given.
        for settled in await service.reconcile_staged():
            assert settled.expires_at == staged.expires_at
        usable = await service.list_applicable(session_id=SESSION)
        assert bool(usable) is (grant == "kept" and minutes == 1)

    asyncio.run(scenario())


async def _run_failing_external_call(host: _Host) -> tuple[ToolApprovalRequest, list[dict]]:
    ran: list[dict] = []
    tool = host.app._agent_registry.registrations["payer"].tools["pay"].tool

    async def fail(_self, _ctx, args):
        ran.append(dict(args))
        raise ConnectionError("the bank closed the connection")

    tool.run = fail.__get__(tool)
    await host.ask()
    request = await host.request()
    async for _ in host.app.resolve_tool_approval(request):
        pass
    return request, ran


def test_an_external_call_that_raised_in_a_live_process_refuses_as_already_started(
    sqlite_case,
) -> None:
    async def scenario():
        host = _Host(await _open_store(sqlite_case), effect=ToolEffect.EXTERNAL)
        request, ran = await _run_failing_external_call(host)
        assert ran == [{"amount": 1}]
        assert (await host.store.load(SESSION)).status is SessionStatus.INTERRUPTED
        before = await host.store.load_checkpoint(SESSION)
        with pytest.raises(ToolApprovalFinishRefused) as refused:
            await host.finish(request)
        assert refused.value.refusal is Refusal.ALREADY_STARTED
        assert "reconcile_tool_effect" in str(refused.value)
        assert "recover_tool_approval" not in str(refused.value)
        assert ran == [{"amount": 1}] and await host.store.load_checkpoint(SESSION) == before
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("effect", [ToolEffect.IDEMPOTENT, ToolEffect.EXTERNAL])
def test_a_started_call_past_expiry_refuses_as_already_started(sqlite_case, effect) -> None:
    async def scenario():
        if effect is ToolEffect.EXTERNAL:
            host = _Host(await _open_store(sqlite_case), effect=effect, expires=60)
            request, ran = await _run_failing_external_call(host)
            assert ran == [{"amount": 1}]
            host.now = NOW + timedelta(minutes=2)
        else:
            request = await _decided_then_died(
                sqlite_case, EventType.TOOL_CALL_STARTED, effect=effect, expires=60
            )
            host = _another(sqlite_case, effect=effect, expires=60, now=NOW + timedelta(minutes=2))
            await host.recover()
        before = await host.store.load_checkpoint(SESSION)
        with pytest.raises(ToolApprovalFinishRefused) as refused:
            await host.finish(request)
        assert refused.value.refusal is Refusal.ALREADY_STARTED
        expected = (
            "reconcile_tool_effect" if effect is ToolEffect.EXTERNAL else "recover_tool_approval"
        )
        other = (
            "recover_tool_approval" if effect is ToolEffect.EXTERNAL else "reconcile_tool_effect"
        )
        assert expected in str(refused.value) and other not in str(refused.value)
        assert host.paid == [] and await host.store.load_checkpoint(SESSION) == before
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["stopped_by_person", "external_raised", "expired"])
def test_automatic_finishing_keeps_stop_and_expiry_checks_before_history(
    sqlite_case, reason, caplog
) -> None:
    caplog.set_level(logging.INFO, logger="cayu.runtime._stored_approval_finisher")

    async def scenario():
        if reason == "stopped_by_person":
            await _decided_then_died(sqlite_case, "claimed")
            host = _another(sqlite_case)
            stop = InterruptSessionRequest(session_id=SESSION, reason="Wrong supplier.")
            with pytest.raises(TimeoutError):
                async for _ in host.app.interrupt_session(stop):
                    pass
            await host.recover()
        elif reason == "external_raised":
            host = _Host(await _open_store(sqlite_case), effect=ToolEffect.EXTERNAL)
            await _run_failing_external_call(host)
        else:
            await _decided_then_died(
                sqlite_case,
                EventType.TOOL_CALL_STARTED,
                effect=ToolEffect.IDEMPOTENT,
                expires=60,
            )
            host = _another(
                sqlite_case,
                effect=ToolEffect.IDEMPOTENT,
                expires=60,
                now=NOW + timedelta(minutes=2),
            )
            await host.recover()

        before = await host.store.load_checkpoint(SESSION)
        event_reads: list[str] = []
        load_events = host.app._runtime_session_store.load_events

        async def record_load_events(session_id: str, *args, **kwargs):
            event_reads.append(session_id)
            return await load_events(session_id, *args, **kwargs)

        host.app._runtime_session_store.load_events = record_load_events
        await host.app.finish_stored_approvals()
        expected = (
            "expired before its call was finished"
            if reason == "expired"
            else "not stopped because its process was lost or shut down"
        )
        assert expected in caplog.text
        assert event_reads == []
        assert host.paid == [] and await host.store.load_checkpoint(SESSION) == before
        await host.app.aclose()

    asyncio.run(scenario())
