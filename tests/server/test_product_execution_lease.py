"""Every store call of a product operation against every way it can go.

Three look on: the work itself, the application's shutdown, and a successor that takes the
claim over once the stored lease has run out. The clock is moved by the test. The lease is
120 s, and the work may rely on it for 80 s.
"""

from __future__ import annotations

import asyncio
import contextlib
from time import monotonic

import httpx
import pytest
from tests.server.test_public_service import (
    MemoryProductStore,
    _ignore_cancellation_until,
    _product_request_fingerprint,
)

from cayu import AgentSpec, CayuApp, EventType, Tool, ToolContext, ToolResult, ToolSpec
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.server import (
    AuthenticatedAccess,
    AuthenticatedProductAccess,
    BasicAuth,
    ProductPrincipal,
    ServiceMode,
    create_agent_service,
)
from cayu.sessions import EventQuery, InMemorySessionStore
from cayu.tasks import InMemoryTaskStore
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy

CALLS = ("claim", "continuation", "check", "renewal", "settlement")
IN_TIME = ("in time", "answer lost", "fails, then succeeds")
HELD = ("slow store", "ignores cancellation")
WORK = "work_lease"


class _Store(MemoryProductStore):
    """One call takes its course; the store knows who uses it and which lease is confirmed."""

    def __init__(self, call: str, course: str) -> None:
        super().__init__()
        self.call, self.course = call, course
        self.armed = self.hit = self.closed = False
        self.reached, self.gate = asyncio.Event(), asyncio.Event()
        self.in_use = 0
        self.passed = 0.0  # What the test has moved the clock by.
        self.confirmed_until: dict[str, float] = {}  # By claim, from answers taken in time.
        self.writers: list[str] = []

    async def close(self) -> None:
        assert self.in_use == 0, "closed while a call still used it"
        self.closed = True

    def _kind(self, name: str) -> str:
        if name == "claim_execution":
            return "claim" if self.call != "continuation" else "continuation"
        if name == "finish":
            return "settlement"
        task = asyncio.current_task()
        assert task is not None
        return "renewal" if task.get_name() == "cayu-public-operation-renewal" else "check"

    async def _use(self, name: str, kwargs: dict):
        assert not self.closed, "used after it was closed"
        write = getattr(super(), name)
        now = asyncio.get_running_loop().time
        claim_id = kwargs["claim_id"]
        self.in_use += 1
        try:
            if claim_id == "successor":
                return await write(**kwargs)
            started = now()
            until = self.confirmed_until.get(claim_id, started + 80)
            answer = await self._take_course(name, write, kwargs)
            if name == "claim_execution" and self.call == "check":
                self.passed = 30.0  # A check that succeeds late would move the deadline.
            confirmed = answer.acquired if name == "claim_execution" else name != "finish"
            if confirmed and answer and now() < until:
                self.confirmed_until[claim_id] = max(until, started + 80)
            if name == "finish":
                self.writers.append(claim_id)
            return answer
        finally:
            self.in_use -= 1

    async def _take_course(self, name: str, write, kwargs: dict):
        if not self.armed or self.hit or self._kind(name) != self.call:
            return await write(**kwargs)
        self.hit = True
        try:
            if self.course == "answer lost":
                await write(**kwargs)
            if self.course in ("answer lost", "fails, then succeeds"):
                self.passed += 40
                raise ConnectionError("lost connection")
            if self.course == "in time":
                self.passed += 10
            elif self.course == "busy loop":
                self.passed = 81
            else:
                self.reached.set()
                if self.course == "slow store":
                    await self.gate.wait()
                else:
                    await _ignore_cancellation_until(self.gate)
            return await write(**kwargs)
        finally:
            self.reached.set()

    async def claim_execution(self, **kwargs):
        return await self._use("claim_execution", kwargs)

    async def heartbeat_execution(self, **kwargs) -> bool:
        return await self._use("heartbeat_execution", kwargs)

    async def finish(self, **kwargs):
        return await self._use("finish", kwargs)


class _Provider(ModelProvider):
    """The work. It runs for as long as the test lets it, and notes when it did."""

    name = "work"

    def __init__(self, store: _Store) -> None:
        self.store = store
        self.started_at: list[float] = []
        self.stopped_at: list[float] = []

    async def stream(self, request):
        store = self.store
        now = asyncio.get_running_loop().time
        if store.call == "continuation" and not store.armed:
            yield ModelStreamEvent.tool_call(id="approval", name="approved", arguments={})
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        self.started_at.append(store.passed)
        claim_id = store.execution_claims.get(WORK, ("", 0.0))[0]
        if store.call != "continuation":
            assert now() < store.confirmed_until[claim_id], "started after its deadline"
        try:
            if store.call == "renewal":
                # The first renewal is due, and one that succeeds late would move the deadline.
                store.armed, store.passed = True, 30.0
                while not store.reached.is_set():
                    await asyncio.sleep(0.001)
                # A renewal that came in time leaves the work running; any other stops it.
                if store.course not in IN_TIME:
                    await asyncio.Event().wait()
            yield ModelStreamEvent.text_delta("answer")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})
        finally:
            self.stopped_at.append(store.passed)


class _Approved(Tool):
    spec = ToolSpec(
        name="approved", description="Work.", input_schema={"type": "object", "properties": {}}
    )

    async def run(self, _ctx: ToolContext, _args: dict) -> ToolResult:
        return ToolResult(content="done")


def _service(store: _Store, provider: _Provider):
    app = CayuApp(
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        enable_logging=False,
        owned_resources=[store],
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="test"),
        tools=[_Approved()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["approved"]),
    )

    async def product_auth() -> ProductPrincipal:
        return ProductPrincipal(tenant_id="tenant", subject_id="subject")

    return create_agent_service(
        app,
        agent_name="assistant",
        mode=ServiceMode.PRODUCTION,
        product_access=AuthenticatedProductAccess(dependency=product_auth),
        operator_access=AuthenticatedAccess(
            dependency=BasicAuth(username="operator", password="operator-secret")
        ),
        product_store=store,
    )


async def _approve(service) -> None:
    app = service.cayu_app
    (asked,) = await app.session_store.query_events(
        EventQuery(session_id="session_lease", event_type=EventType.TOOL_CALL_APPROVAL_REQUESTED)
    )
    event = app.project_event_record_for_exposure(asked).event
    names = ("approval_id", "tool_round_id", "tool_call_id")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=service.asgi_app),
        base_url="http://testserver",
        auth=("operator", "operator-secret"),
    ) as client:
        response = await client.post(
            "/cayu/api/tool-approvals/resolve",
            json={
                "session_id": event.session_id,
                "decision": "approve",
                **{name: event.payload[name] for name in names},
            },
        )
        assert response.status_code == 200


async def _within(seconds: float, task: asyncio.Task) -> None:
    done, _pending = await asyncio.wait({task}, timeout=seconds)
    assert done, "it still runs"


@pytest.mark.parametrize("course", ["in time", *HELD, "busy loop", *IN_TIME[1:]])
@pytest.mark.parametrize("call", CALLS)
def test_a_store_call_against_each_course_it_can_take(monkeypatch, call, course) -> None:
    async def scenario() -> None:
        store = _Store(call, course)
        provider = _Provider(store)
        service = _service(store, provider)
        app = service.cayu_app
        loop = asyncio.get_running_loop()
        clock = loop.time
        monkeypatch.setattr(loop, "time", lambda: clock() + store.passed)
        await store.reserve(
            tenant_id="tenant",
            subject_id="subject",
            idempotency_key="lease",
            request_fingerprint=_product_request_fingerprint("work"),
            public_id="op_lease",
            work_id=WORK,
            session_id="session_lease",
            task_id="task_lease",
            request_text="work",
        )
        if call == "continuation":
            await service.execute_work(WORK)
            assert store.by_work_id[WORK].recovery_status == "waiting_for_approval"
        # A renewal takes its course only once the work runs.
        store.armed = call != "renewal"
        running = asyncio.create_task(
            _approve(service) if call == "continuation" else service.execute_work(WORK)
        )
        try:
            give_up = monotonic() + 20  # The loop's clock moves meanwhile.
            while not store.reached.is_set():
                assert monotonic() < give_up, "the call was never made"
                await asyncio.sleep(0.001)
            if course in HELD:
                await asyncio.sleep(0.02)
                store.passed = 81.0
                if call in ("check", "renewal"):
                    # The work ends at its deadline, whatever the store still does.
                    await _within(20, running)
                    assert store.by_work_id[WORK].status == "failed"
                    assert provider.stopped_at == ([81.0] if call == "renewal" else [])
                else:
                    await asyncio.sleep(0.05)
                    assert not running.done()
                # The shutdown sees the call that is still under way, and leaves the store open.
                if store.in_use:
                    outcome = await app.aclose(timeout_s=2)
                    assert outcome.owned_resources == "retained", outcome.summary()
                else:
                    assert course == "slow store" and call in ("check", "renewal")
                # Another worker takes the claim over once the stored lease has run out.
                store.passed = 210.0
                taken = await store.claim_execution(
                    work_id=WORK, claim_id="successor", lease_seconds=120
                )
                assert taken.acquired is (call not in ("check", "renewal"))
                before = store.by_work_id[WORK], store.execution_claims[WORK]
                store.gate.set()
                await _within(20, running)
                while store.in_use:
                    await asyncio.sleep(0.001)
                await asyncio.sleep(0.02)
                assert (store.by_work_id[WORK], store.execution_claims[WORK]) == before
                if call == "settlement":
                    assert isinstance(running.exception(), Exception)
            else:
                await _within(20, running)
        finally:
            store.gate.set()
            running.cancel()
            with contextlib.suppress(BaseException):
                await running

        operation = store.by_work_id[WORK]
        ran = len(provider.started_at)
        if course in IN_TIME:
            assert ran == 1
            if call == "continuation":
                assert operation.result_receipt is not None
                operation = await service.execute_work(WORK)
            assert operation is not None and operation.status == "completed"
            assert operation.result == "answer"
        elif call in ("claim", "continuation"):
            # Too late to use: given back, and nothing of it is settled.
            assert operation.status == "pending" and operation.result_receipt is None
            assert ran == (1 if call == "continuation" else 0)
            assert course in HELD or WORK not in store.execution_claims
        elif call == "settlement":
            # The outcome counts as long as the claim is still the writer's own.
            assert operation.status == ("pending" if course in HELD else "completed")
        else:
            assert operation.status == "failed"
            assert ran == (1 if call == "renewal" else 0)
        assert len(set(store.writers)) <= 1 and "successor" not in store.writers

        assert (await app.aclose(timeout_s=20)).settled
        assert store.closed and store.in_use == 0

    asyncio.run(scenario())


def test_a_shutdown_refuses_new_work_and_leaves_it_pending() -> None:
    async def scenario() -> None:
        store = _Store("claim", "in time")
        service = _service(store, _Provider(store))
        await store.reserve(
            tenant_id="tenant",
            subject_id="subject",
            idempotency_key="lease",
            request_fingerprint=_product_request_fingerprint("work"),
            public_id="op_lease",
            work_id=WORK,
            session_id="session_lease",
            task_id="task_lease",
            request_text="work",
        )
        assert (await service.cayu_app.aclose()).settled
        with pytest.raises(RuntimeError, match="closed"):
            await service.execute_work(WORK)
        assert store.claimed_work_ids == []
        assert store.by_work_id[WORK].status == "pending"

    asyncio.run(scenario())
