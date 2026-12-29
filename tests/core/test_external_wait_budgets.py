"""Recovering an external wait whose turn was ended by a budget."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from tests.core.test_external_wait_hosting import WORKER, _reserve
from tests.core.test_external_wait_turn_steps import _ANSWERS, _SESSION, _TASK, _run_until
from tests.core.test_external_waits_in_tasks_recovery import _Lookup, hosted
from tests.runtime.test_live_budget_amount import Channel, Cloud

from cayu import AgentSpec, CayuApp, Message, RunRequest, external_wait_host
from cayu.budgets import (
    BudgetBinding,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetWindow,
    PendingRequestCharge,
    RequestCharge,
)
from cayu.budgets.base import InMemoryBudgetLedger
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.budgets.run_limits import RunLimits
from cayu.context import StructuredOutputSpec
from cayu.environments import Environment, EnvironmentSpec, SyncBinding
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.managed_settings import ManagedSettings
from cayu.providers import ModelProviderError, ModelStreamEvent, OpenAIWebSearch
from cayu.runtime import _budget_preview
from cayu.runtime._checkpoint_store import _RuntimeCheckpointSessionStore
from cayu.runtime._external_execution_to_wait import TurnWithoutBudget
from cayu.sessions._invocation_lifecycle import (
    ReleaseInvocationCommand,
    SettleInvocationCommand,
)
from cayu.sessions._model_failover import ModelFailoverPolicy, ModelTarget
from cayu.sessions.external_waits import ExternalWaitRegistration, ExternalWaitUnavailable
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.storage import PostgresBudgetLedger, SQLiteBudgetLedger
from cayu.storage.migrations import SchemaMode
from cayu.workspaces import LocalWorkspace

_BACKENDS = ["memory", "sqlite", "postgres"]
_PRICES = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="scripted", model="model", input_per_million=1, output_per_million=1
        ),
    )
)
#: What a call costs, and the most that the budgets with a reservation hold for one.
_CALL = Decimal("0.002")
_HELD = BudgetReservation(max_input_tokens=1000, max_output_tokens=1000)
_SPEC = StructuredOutputSpec(
    json_schema={"type": "object", "required": ["answer"]}, strategy="native"
)
#: Its first step is its last one, because of the limit on steps.
_FINISHES = {"structured_output": _SPEC, "limits": RunLimits(on_limit="finish"), "max_steps": 1}


def _budget(amount=_CALL, **options):
    return BudgetLimit(max_estimated_cost=amount, pricing=_PRICES, **options)


def _says(answer, **more):
    text, completed = _ANSWERS[answer]
    usage = {"input_tokens": 1000, "output_tokens": 1000}
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({**completed, "usage": usage, **more}),
    ]


class _ChargesLater(ScriptedModelProvider):
    """Says what its first call was charged only once ``charge`` is set."""

    reports_request_charge = True
    charge = PendingRequestCharge("call-1")
    asked = 0

    async def read_request_charge(self, request_id):
        assert request_id == "call-1"
        self.asked += 1
        return self.charge


class _Searches(ScriptedModelProvider):
    """Takes the tools that the provider runs itself."""

    def preflight_hosted_tools(self, **_options):
        pass


class _Turn:
    """A turn that an external wait is registered for, and what recovering it does."""

    def __init__(self, app, clock, hosting, provider, registration):
        self.app, self.clock, self.hosting = app, clock, hosting
        self.provider, self.registration = provider, registration

    def request(self, **options):
        return RunRequest(
            agent_name="root",
            session_id=_SESSION,
            **{"messages": [Message.text("user", "Answer.")], **options},
        )

    async def is_ended(self, **options):
        with pytest.raises(ExternalWaitUnavailable):
            await self.hosting.run_to_wait(
                self.request(**options), self.registration, context=WORKER
            )

    async def totals(self):
        ledger = self.app.budget_ledger
        [total] = (await ledger.total_reservations(scope="app", key=None)).limits
        return total.reserved, total.settled

    async def is_stopped_while_it_settles(self, monkeypatch, **options):
        """Its last call was answered, and stays held in full."""
        settling = asyncio.Event()

        async def stopped(*_args, **_options):
            settling.set()
            await asyncio.Event().wait()

        with monkeypatch.context() as patched:
            patched.setattr(InMemoryBudgetLedger, "reconcile", stopped)
            run = asyncio.ensure_future(self.is_ended(**options))
            await settling.wait()
            run.cancel()
            await asyncio.wait([run])
        assert await self.totals() == (Decimal("0.004"), 0)

    async def events(self):
        return await self.app.session_store.load_events(_SESSION)

    async def stored(self):
        ledger = self.app.budget_ledger
        return (
            await self.app.session_store.load(_SESSION),
            await self.app.session_store.load_checkpoint(_SESSION),
            len(await self.events()),
            await ledger.total_reservations(scope="app", key=None),
            len(self.provider.requests),
        )

    async def recover(self):
        await self.hosting.adapter.recover_to_wait(
            self.registration, context=WORKER, inactive_for_seconds=0
        )

    async def is_left(self, match, polls=3):
        before = await self.stored()
        for _ in range(polls):
            self.clock.advance(60)
            with pytest.raises(ExternalWaitUnavailable, match=match):
                await self.recover()
            assert await self.stored() == before

    async def is_parked(self, calls):
        """Recovering it brings it to its wait, after ``calls`` model calls in all."""
        await self.recover()
        assert len(self.provider.requests) == calls
        assert (await self.events())[-1].payload.get("limit") is None


@pytest.fixture
def postgres_dsn(postgres_test_dsn):
    """A database for each test: an application's budget counts every session in it."""
    return postgres_test_dsn


def _ledger(backend, tmp_path, request):
    if backend == "memory":
        return InMemoryBudgetLedger()
    if backend == "sqlite":
        return SQLiteBudgetLedger(tmp_path / "budgets.sqlite")
    return PostgresBudgetLedger(
        request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
    )


@asynccontextmanager
async def _turn(
    backend,
    tmp_path,
    request,
    answers=(),
    *,
    provider=None,
    wait=None,
    registration=None,
    **options,
):
    provider = provider or ScriptedModelProvider(
        [_says(answer) for answer in answers], supports_native_structured_output=True
    )
    ledger = _ledger(backend, tmp_path, request)
    options |= {"provider": provider, "budget_ledger": ledger}
    async with hosted(backend, tmp_path, request, **options) as (clock, app, hosting, scope, _):
        # The first use of a new database makes its tables, which can outlast a wait's own time.
        await app.session_store.load(_SESSION)
        if registration is None:
            days = 30 if wait is None else 0.01
            _, registration = await _reserve(
                hosting, scope, key=_TASK, deadline=clock() + timedelta(days=days)
            )
            registration = registration.model_copy(update=wait or {})
            await hosting.register(registration, context=WORKER)
        yield _Turn(app, clock, hosting, provider, registration)
    if backend != "memory":
        await ledger.close()


async def _another_session(app):
    session_id = "other-" + uuid4().hex
    async for _ in app.run(
        RunRequest(
            agent_name="root", session_id=session_id, messages=[Message.text("user", "Answer.")]
        )
    ):
        pass
    return session_id


class _Host:
    """The polls of a host's own loop, one second apart, for as long as it is told."""

    def __init__(self, turn, monkeypatch):
        self.turn, self.now, self.tries, self.failed = turn, 0.0, [], {}
        monkeypatch.setattr(
            external_wait_host, "time", SimpleNamespace(monotonic=lambda: self.now, time=time.time)
        )
        recover = turn.hosting.adapter.recover_to_wait

        async def counted(*args, **options):
            self.tries.append(self.now)
            return await recover(*args, **options)

        monkeypatch.setattr(turn.hosting.adapter, "recover_to_wait", counted)

    async def polls(self, seconds):
        """The moments at which it tried the turn, and the last poll's failures."""
        self.tries.clear()
        request = self.turn.registration.correlation.request
        for _ in range(seconds):
            self.now += 1
            self.turn.clock.advance(1)
            page = await self.turn.hosting.host.service_once(
                scope=request.scope, source=request.source, _failed=self.failed
            )
        return list(self.tries), [failure.kind for failure in page.failures]


def _run(scenario):
    asyncio.run(asyncio.wait_for(scenario, 120))


@pytest.mark.parametrize("answer", ["final", "paused"])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_new_calendar_day_makes_room(backend, answer, tmp_path, request):
    async def scenario():
        limit = _budget(scope="app", window=BudgetWindow.calendar(period="day"))
        async with _turn(
            backend,
            tmp_path,
            request,
            [answer, "final"],
            budget_policy=BudgetPolicy(limits=[limit]),
        ) as turn:
            await turn.is_ended()
            await turn.is_left("no budget to go on")
            turn.clock.advance(86_400)
            await turn.is_parked(calls=1 if answer == "final" else 2)

    _run(scenario())


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_raised_managed_amount_makes_room(backend, tmp_path, request):
    async def scenario():
        cloud = Cloud()
        # The first call fits, and the next one doesn't fit beside what it cost.
        limit = _budget(Decimal("0.003"), scope="app", reservation=_HELD)
        async with _turn(
            backend,
            tmp_path,
            request,
            ["paused", "final"],
            budget_policy=BudgetPolicy(limits=[limit]),
            managed_settings=ManagedSettings(Channel(cloud)),
        ) as turn:
            await turn.is_ended()
            await turn.is_left("0.002 of 0.003 USD is used or held, and a step can cost 0.002")
            cloud.set(0.005)
            await turn.app.managed_settings_controller.poll_once()
            await turn.is_parked(calls=2)

    _run(scenario())


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_corrected_charge_makes_room(backend, tmp_path, request):
    async def scenario():
        provider = _ChargesLater(
            [
                _says("paused", request_charge=_ChargesLater.charge.payload()),
                _says("final", request_charge=RequestCharge(Decimal("0.0005")).payload()),
            ]
        )
        # What the first call reserved counts in full until its charge is known.
        limit = _budget(
            Decimal("0.003"),
            scope="app",
            reservation=_HELD.model_copy(update={"settle": "reported"}),
        )
        async with _turn(
            backend,
            tmp_path,
            request,
            provider=provider,
            budget_policy=BudgetPolicy(limits=[limit]),
        ) as turn:
            await turn.is_ended()
            asked = provider.asked
            await turn.is_left("0.002 of 0.003 USD is used or held")
            assert provider.asked == asked + 3  # Once for each try.
            provider.charge = RequestCharge(Decimal("0.0005"))
            await turn.is_parked(calls=2)

    _run(scenario())


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_deleted_session_makes_room(backend, tmp_path, request):
    async def scenario():
        async with _turn(
            backend,
            tmp_path,
            request,
            ["final", "final"],
            budget_policy=BudgetPolicy(limits=[_budget(Decimal("0.003"), scope="app")]),
        ) as turn:
            other = await _another_session(turn.app)
            await turn.is_ended()
            await turn.is_left("no budget to go on")
            await turn.app.delete_session(other)
            await turn.is_parked(calls=2)

    _run(scenario())


def test_a_host_asks_a_spent_budget_less_and_less_often(tmp_path, request, monkeypatch):
    async def scenario():
        cloud = Cloud()
        limit = _budget(Decimal("0.003"), scope="app", reservation=_HELD)
        async with _turn(
            "memory",
            tmp_path,
            request,
            ["paused", "final"],
            budget_policy=BudgetPolicy(limits=[limit]),
            managed_settings=ManagedSettings(Channel(cloud)),
        ) as turn:
            await turn.is_ended()
            turn.clock.advance(60)
            host, before = _Host(turn, monkeypatch), await turn.stored()
            assert await host.polls(220) == ([1, 31, 91, 211], ["budget"])
            assert await turn.stored() == before
            # The same answer again changes nothing, and a new amount is tried at once.
            await turn.app.managed_settings_controller.poll_once()
            assert await host.polls(1) == ([], ["budget"])
            cloud.set(0.005)
            await turn.app.managed_settings_controller.poll_once()
            assert await host.polls(1) == ([222], [])
            assert len(turn.provider.requests) == 2

    _run(scenario())


def _under_a_ceiling(tmp_path, request, cloud, provider=None, **options):
    """The longest answer alone can cost 0.064 there, and a call costs 0.0006."""

    provider = provider or _Searches(
        [_says("paused"), _says("valid")], name="openai", supports_native_structured_output=True
    )
    return _turn(
        "memory",
        tmp_path,
        request,
        provider=provider,
        model="gpt-6-luna",
        managed_settings=ManagedSettings(Channel(cloud)),
        **options,
    )


def test_a_raised_ceiling_makes_room(tmp_path, request, monkeypatch):
    async def scenario():
        cloud = Cloud({"budget.ceiling.app-month": 0.0643})
        async with _under_a_ceiling(tmp_path, request, cloud) as turn:
            await turn.is_ended()
            turn.clock.advance(60)
            host, before = _Host(turn, monkeypatch), await turn.stored()
            assert await host.polls(40) == ([1, 31], ["budget"])
            assert await turn.stored() == before
            cloud.values["budget.ceiling.app-month"] = 1
            cloud.revision += 1
            await turn.app.managed_settings_controller.poll_once()
            assert await host.polls(1) == ([41], [])
            assert len(turn.provider.requests) == 2

    _run(scenario())


def test_a_ceiling_holds_only_the_output_that_the_turn_reserves(tmp_path, request):
    async def scenario():
        cloud = Cloud({"budget.ceiling.app-month": 0.0643})
        price = ModelPrice.fixed(
            provider_name="openai", model="gpt-6-luna", input_per_million=1, output_per_million=1
        )
        limit = BudgetLimit(
            max_estimated_cost=Decimal("1"),
            pricing=PriceBook(prices=(price,)),
            scope="app",
            reservation=_HELD.model_copy(update={"max_input_tokens": 100_000}),
        )
        policy = BudgetPolicy(limits=[limit])
        async with _under_a_ceiling(tmp_path, request, cloud, budget_policy=policy) as turn:
            calls = await _run_until(
                "published",
                "cancelled",
                turn.app,
                turn.hosting,
                turn.registration,
                turn.provider,
                turn.request(),
            )
            await turn.recover()
            assert len(calls) == 3  # The second was cancelled before it was answered.

    _run(scenario())


def _capped(tokens):
    [section, option] = _Searches([], name="openai").output_token_option_path()
    return {"provider_options": {section: {option: tokens}}}


def _policy(**held):
    price = ModelPrice.fixed(
        provider_name="openai", model="gpt-6-luna", input_per_million=1, output_per_million=1
    )
    limit = BudgetLimit(
        max_estimated_cost=Decimal("100"),
        pricing=PriceBook(prices=(price,)),
        scope="app",
        reservation=_HELD.model_copy(update=held),
    )
    return {"budget_policy": BudgetPolicy(limits=[limit])}


_MAY_FINISH = {"structured_output": _SPEC, "limits": RunLimits(on_limit="finish")}
_SEARCHES = {"hosted_tools": [OpenAIWebSearch(max_uses=3)]}
_STEPS = {
    # The app's options, the request's, and whether a poll can tell what the step holds.
    "ordinary": ({}, {}, None),
    "output its budget holds": (_policy(max_input_tokens=100_000), {}, None),
    "output its request's budget holds": (
        {},
        {"budget_limits": _policy(max_input_tokens=100_000)["budget_policy"].limits},
        None,
    ),
    "searches": (_SEARCHES, {}, True),
    "searches, with capped output": (_SEARCHES | _capped(2000), {}, True),
    "a tool": ({"tools": [_Lookup()], **_capped(2000)}, {}, False),
    "a long conversation": (
        _capped(2000),
        {"messages": [Message.text("user", "Answer this. " * 20_000)]},
        False,
    ),
    "searches, or finishes up": (_SEARCHES, _MAY_FINISH, False),
}


@pytest.mark.parametrize("step", _STEPS)
def test_a_ceiling_refuses_before_a_recovery_what_it_refuses_in_it(
    step, tmp_path, request, monkeypatch
):
    """What only the turn knows of its next call, such as its conversation, is left to it."""

    ask, asks = _budget_preview.recovered_turn_refusal, True

    async def asked(*args, **options):
        return await ask(*args, **options) if asks else None

    monkeypatch.setattr(_budget_preview, "recovered_turn_refusal", asked)

    async def scenario():
        app_options, asked_with, known = _STEPS[step]
        cloud = Cloud({"budget.ceiling.app-month": 1000})
        async with _under_a_ceiling(tmp_path, request, cloud, **app_options) as turn:

            async def ceiling_is(amount):
                cloud.values["budget.ceiling.app-month"] = float(amount)
                cloud.revision += 1
                await turn.app.managed_settings_controller.poll_once()

            async def writes():
                """Whether a poll that the ceiling refuses wrote something."""
                turn.clock.advance(60)
                before = await turn.stored()
                with pytest.raises(TurnWithoutBudget):
                    await turn.recover()
                after = await turn.stored()
                assert after[-1] == before[-1]  # The model isn't called.
                return after != before

            async def polls():
                nonlocal asks
                wrote = await writes()
                asks = False
                assert await writes()  # The recovery itself is refused as well.
                asks = True
                return wrote

            await _run_until(
                "published",
                "cancelled",
                turn.app,
                turn.hosting,
                turn.registration,
                turn.provider,
                turn.request(**asked_with),
            )
            # The second call was cancelled, so what it held is counted. The next one is the same.
            total = await turn.app.budget_ledger.total_reservations(scope="app", key=None)
            used = max(one.counted for one in total.limits if one.window.kind == "calendar")
            needed = used + used - Decimal("0.0006")
            calls = len(turn.provider.requests)
            await ceiling_is(needed * Decimal("0.9999"))
            wrote = await polls()
            assert known is None or wrote is not known
            await ceiling_is(needed * Decimal("1.0001"))
            await turn.recover()
            assert len(turn.provider.requests) == calls + 1

    _run(scenario())


def test_a_turn_near_its_ceiling_makes_the_smaller_call_that_fits(tmp_path, request):
    """It finishes up there without the searches, whatever the call was that was refused."""

    async def scenario():
        usage = {"input_tokens": 10_000, "output_tokens": 10_000}  # It costs 0.006.
        provider = _Searches(
            [_says("paused", usage=usage), _says("valid")],
            name="openai",
            supports_native_structured_output=True,
        )
        # A call with searches can cost 0.2926, and one without them less than 0.0006.
        cloud = Cloud({"budget.ceiling.app-month": 0.297})
        options = _SEARCHES | _capped(100) | {"provider": provider}
        async with _under_a_ceiling(tmp_path, request, cloud, **options) as turn:
            await turn.is_ended(**_MAY_FINISH)
            turn.clock.advance(60)
            with pytest.raises(TurnWithoutBudget, match="This call may cost 0.2925"):
                await turn.recover()
            cloud.values["budget.ceiling.app-month"] = 0.0066
            cloud.revision += 1
            await turn.app.managed_settings_controller.poll_once()
            with pytest.raises(TurnWithoutBudget, match="Budget reached"):
                await turn.recover()
            assert len(turn.provider.requests) == 2
            assert not turn.provider.requests[-1].hosted_tools
            await turn.is_left("finished up for a limit")

    _run(scenario())


@pytest.mark.parametrize("lowered", ["budget", "ceiling"])
@pytest.mark.parametrize("own", [False, True], ids=["", "its own budget is spent too"])
def test_a_refused_turn_tells_the_other_workers_a_lowered_amount(lowered, own, tmp_path, request):
    """Only the worker that recovers it knows the amount, and it makes no reservation."""

    async def scenario():
        setting, model, name = "budget.app.max_estimated_cost", "model", "scripted"
        if lowered == "ceiling":
            setting, model, name = "budget.ceiling.app-month", "gpt-6-luna", "openai"
        cloud = Cloud({setting: 1})
        channel = Channel(cloud)
        policy = BudgetPolicy(limits=[_budget(Decimal("1"), scope="app", reservation=_HELD)])
        policy = policy if lowered == "budget" else None
        provider = ScriptedModelProvider([_says("paused"), _says("final")], name=name)
        asked_with, why = {}, "Budget reached"
        if own:
            why = "Estimated cost budget reached"
            price = ModelPrice.fixed(
                provider_name=name, model=model, input_per_million=1, output_per_million=1
            )
            spent = BudgetLimit(max_estimated_cost=_CALL, pricing=PriceBook(prices=(price,)))
            asked_with = {"budget_limits": (spent,)}
        async with _turn(
            "sqlite",
            tmp_path,
            request,
            provider=provider,
            model=model,
            budget_policy=policy,
            managed_settings=ManagedSettings(Channel(cloud)),
        ) as turn:
            ledger = SQLiteBudgetLedger(tmp_path / "budgets.sqlite")
            other = CayuApp(
                budget_ledger=ledger,
                budget_policy=policy,
                managed_settings=ManagedSettings(channel),
                enable_logging=False,
            )
            others = ScriptedModelProvider([_says("final")], name=name)
            other.register_provider(others, default=True)
            other.register_agent(AgentSpec(name="root", model=model))
            await _run_until(
                "published",
                "cancelled",
                turn.app,
                turn.hosting,
                turn.registration,
                turn.provider,
                turn.request(**asked_with),
            )
            channel.cut_off = True
            cloud.values, cloud.revision = {setting: 0.0001}, 2

            def told():
                connection = turn.app.budget_ledger._connection
                return connection.execute("SELECT * FROM cayu_budget_managed_amounts").fetchall()

            known = []
            for _ in range(2):
                await turn.app.managed_settings_controller.poll_once()
                await turn.is_left(f"no budget to go on: {why}", polls=1)
                known.append(told())
            assert known[0] == known[1]  # The same amount, read again, is no news.
            session_id = await _another_session(other)
            refused = [
                Decimal(event.payload["maximum"])
                for event in await other.session_store.load_events(session_id)
                if event.type is EventType.BUDGET_RESERVATION_FAILED
            ]
            assert refused == [Decimal("0.0001")] and not others.requests
            await other.aclose()
            await ledger.close()

    _run(scenario())


class _Binding:
    """Holds every call of the application to a limit of its own."""

    def __init__(self, limit):
        self.limit = limit

    async def resolve_budget_binding(self, *, request):
        return BudgetBinding(
            binding_id="binding-1",
            application_scope="app",
            initiator="principal-1",
            sponsor="sponsor-1",
            purpose="model-step",
            root_budget_id="root",
            limits=(self.limit,),
            ledger_owner="ledger-1",
            receiver_id="receiver-1",
            receiver_generation=1,
            allowance=16,
            retention_policy="conservative",
            settlement_policy="exact-or-conservative",
        )


@pytest.mark.parametrize("known_by", ["its searches", "its model", "its binding"])
def test_a_turn_that_its_budget_ends_again_is_tried_less_often(
    known_by, tmp_path, request, monkeypatch
):
    """What its call holds isn't known before the turn is claimed, so each try finds out."""

    async def scenario():
        price = ModelPrice.fixed(
            provider_name="scripted",
            model="model",
            input_per_million=1,
            output_per_million=1,
            web_search_per_thousand=10,
        )
        searches = known_by == "its searches"
        bound = known_by == "its binding"
        limit = BudgetLimit(
            max_estimated_cost=Decimal("0.0335" if searches else "0.0035"),
            pricing=PriceBook(prices=(price,)),
            scope="causal" if bound else "app",
            key="root" if bound else None,
            reservation=_HELD,
        )
        provider = _Searches(
            [_says("paused"), _says("valid")], supports_native_structured_output=True
        )
        asked_with, options = {}, {"budget_policy": BudgetPolicy(limits=[limit])}
        cloud = Cloud()
        options["managed_settings"] = ManagedSettings(Channel(cloud))
        if searches:
            asked_with, options = _MAY_FINISH, options | _SEARCHES
        elif known_by == "its model":
            fallback = ModelTarget(provider_name="scripted", model="other")
            asked_with = {"failover": ModelFailoverPolicy(fallbacks=(fallback,))}
        else:
            options = {
                "budget_binding_receiver": _Binding(limit),
                "enable_common_root_budget_binding": True,
            }
        async with _turn("memory", tmp_path, request, provider=provider, **options) as turn:
            await turn.is_ended(**asked_with)
            assert len(turn.provider.requests) == 1
            turn.clock.advance(60)
            host = _Host(turn, monkeypatch)
            # A session isn't recovered within a minute of its last run: the poll at 31 runs nothing.
            assert await host.polls(130) == ([1, 31, 61, 121], ["budget"])
            tried = [e for e in await turn.events() if e.type is EventType.SESSION_RESUMED]
            assert len(tried) == 3
            assert len(turn.provider.requests) == 1
            if not bound:
                cloud.set(0.1)
                await turn.app.managed_settings_controller.poll_once()
                assert await host.polls(51) == ([131, 181], [])
                assert len(turn.provider.requests) == 2

    _run(scenario())


def test_a_host_does_not_wait_past_the_end_of_a_calendar_window(tmp_path, request, monkeypatch):
    async def scenario():
        limit = _budget(scope="app", window=BudgetWindow.calendar(period="day"))
        async with _turn(
            "memory", tmp_path, request, ["final"], budget_policy=BudgetPolicy(limits=[limit])
        ) as turn:
            await turn.is_ended()
            left = limit.window.until(turn.clock()) - turn.clock()
            turn.clock.advance(left.total_seconds() - 100)
            host = _Host(turn, monkeypatch)
            # The third pause would last until 151, and the day ends at 100.
            assert await host.polls(100) == ([1, 31, 91, 100], [])
            assert len(turn.provider.requests) == 1

    _run(scenario())


def test_a_budget_read_that_outlasts_its_window_is_tried_again_at_once(
    tmp_path, request, monkeypatch
):
    async def scenario():
        limit = _budget(scope="app", window=BudgetWindow.calendar(period="day"))
        async with _turn(
            "memory", tmp_path, request, ["final"], budget_policy=BudgetPolicy(limits=[limit])
        ) as turn:
            await turn.is_ended()
            left = limit.window.until(turn.clock()) - turn.clock()
            turn.clock.advance(left.total_seconds() - 2)
            host, controller = _Host(turn, monkeypatch), turn.app._run_limit_controller
            check = controller.check_policy_limit

            async def slow(*args, **options):
                checked = await check(*args, **options)
                turn.clock.advance(5)
                return checked

            with monkeypatch.context() as patched:
                patched.setattr(controller, "check_policy_limit", slow)
                assert await host.polls(1) == ([1], ["budget"])
            assert await host.polls(1) == ([2], [])

    _run(scenario())


def test_a_timeout_is_not_held_up_by_a_spent_budget(tmp_path, request, monkeypatch):
    """Leaving the wait at its deadline needs neither the turn nor room for it."""

    async def scenario():
        async with _turn(
            "memory",
            tmp_path,
            request,
            ["paused"],
            wait={"on_timeout": "leave"},
            budget_policy=BudgetPolicy(limits=[_budget(scope="app")]),
        ) as turn:
            await turn.is_ended()
            deadline = turn.registration.correlation.request.deadline
            turn.clock.advance((deadline - turn.clock()).total_seconds() - 40)
            host = _Host(turn, monkeypatch)
            # It would be tried at 91, and its deadline is at 40.
            assert await host.polls(39) == ([1, 31], ["budget"])
            assert (await host.polls(1))[1] == []
            wait = await turn.hosting.waits.inspect(turn.registration.correlation, context=WORKER)
            assert wait.outcome.kind == "timeout" and not wait.pending_handoff
            assert len(turn.provider.requests) == 1

    _run(scenario())


@pytest.mark.parametrize("scope", ["session", "app"])
def test_a_spent_budget_needs_no_billing_identity(scope, tmp_path, request, monkeypatch):
    """What the next call would cost can be unknown without its messages."""

    async def unknown(*_args, **_options):
        raise ModelProviderError("a request needs messages", provider="scripted")

    async def scenario():
        async with _turn("memory", tmp_path, request, ["paused"]) as turn:
            await turn.is_ended(budget_limits=(_budget(scope=scope),))
            monkeypatch.setattr(_budget_preview, "resolve_request_billing_identity", unknown)
            await turn.is_left("no budget to go on")

    _run(scenario())


@pytest.mark.parametrize("answer", ["final", "paused"])
@pytest.mark.parametrize("scope", ["session", "run", "causal", "agent", "app"])
def test_a_spent_budget_of_the_request_is_left_alone(scope, answer, tmp_path, request):
    async def scenario():
        key = {"causal": _SESSION, "agent": "root"}.get(scope)
        async with _turn("memory", tmp_path, request, [answer]) as turn:
            await turn.is_ended(budget_limits=(_budget(scope=scope, key=key),))
            await turn.is_left("no budget to go on")

    _run(scenario())


def test_a_budget_that_only_notifies_ends_nothing(tmp_path, request):
    async def scenario():
        async with _turn(
            "memory",
            tmp_path,
            request,
            ["paused", "final"],
            budget_policy=BudgetPolicy(limits=[_budget(scope="app", action="notify")]),
        ) as turn:
            calls = await _run_until(
                "published",
                "cancelled",
                turn.app,
                turn.hosting,
                turn.registration,
                turn.provider,
                turn.request(budget_limits=(_budget(action="notify"),)),
            )
            await turn.recover()
            assert len(calls) == 3  # The second was cancelled before it was answered.

    _run(scenario())


def test_what_the_turn_itself_still_holds_is_settled_first(tmp_path, request, monkeypatch):
    """Its last call is held in full when the process ended before it was settled."""

    async def scenario():
        # Room for one call beside what a call cost, and none beside what it held.
        held = BudgetReservation(max_input_tokens=2000, max_output_tokens=2000)
        limit = _budget(Decimal("0.007"), scope="app", reservation=held)
        async with _turn(
            "memory",
            tmp_path,
            request,
            ["paused", "final"],
            budget_policy=BudgetPolicy(limits=[limit]),
        ) as turn:
            await turn.is_stopped_while_it_settles(monkeypatch)
            await turn.is_parked(calls=2)

    _run(scenario())


def test_a_turn_that_finished_up_settles_its_last_call(tmp_path, request, monkeypatch):
    """What it held would count against every other session for as long as it stayed held."""

    async def scenario():
        # A second call fits beside what the first one cost, and not beside what it held.
        held = BudgetReservation(max_input_tokens=2000, max_output_tokens=2000)
        limit = _budget(Decimal("0.007"), scope="app", reservation=held)
        async with _turn(
            "memory",
            tmp_path,
            request,
            ["valid", "final"],
            budget_policy=BudgetPolicy(limits=[limit]),
        ) as turn:
            await turn.is_stopped_while_it_settles(monkeypatch, **_FINISHES)
            with pytest.raises(ExternalWaitUnavailable, match="finished up for a limit"):
                await turn.recover()
            assert await turn.totals() == (0, _CALL)
            await _another_session(turn.app)
            assert len(turn.provider.requests) == 2
            await turn.is_left("finished up for a limit")

    _run(scenario())


@pytest.mark.parametrize("finishes", [False, True], ids=["budget", "finish"])
@pytest.mark.parametrize("lost", ["end", "release"])
def test_a_turn_that_did_not_get_to_its_end_is_ended_once(
    lost, finishes, tmp_path, request, monkeypatch
):
    """Its budget is spent, and its process was gone before it had ended the turn."""

    lost_command = SettleInvocationCommand if lost == "end" else ReleaseInvocationCommand
    apply = _RuntimeCheckpointSessionStore.apply_invocation_lifecycle_command

    async def loses(self, command):
        if isinstance(command, lost_command):
            raise ConnectionError("the store is away")
        return await apply(self, command)

    async def scenario():
        async with _turn(
            "memory",
            tmp_path,
            request,
            ["valid" if finishes else "paused"],
            budget_policy=BudgetPolicy(limits=[_budget(scope="app")]),
        ) as turn:
            with monkeypatch.context() as patched:
                patched.setattr(
                    _RuntimeCheckpointSessionStore, "apply_invocation_lifecycle_command", loses
                )
                with pytest.raises((ConnectionError, ExceptionGroup)):
                    await turn.hosting.run_to_wait(
                        turn.request(**(_FINISHES if finishes else {})),
                        turn.registration,
                        context=WORKER,
                    )
            before = await turn.stored()
            turn.clock.advance(60)
            with pytest.raises(ExternalWaitUnavailable):
                await turn.recover()
            assert await turn.stored() != before
            assert len(turn.provider.requests) == 1
            await turn.is_left("finished up for a limit" if finishes else "no budget to go on")

    _run(scenario())


@pytest.mark.parametrize("lost", ["answer", "tool round"])
def test_what_a_turn_had_not_stored_yet_is_stored_once(lost, tmp_path, request, monkeypatch):
    """Its last answer, or the results of its tools, came just before its process was gone."""

    name = "promote_model_completion_stage" if lost == "answer" else "publish_runtime_publication"
    store = getattr(_RuntimeCheckpointSessionStore, name)

    async def scenario():
        stopping, stopped = asyncio.Event(), asyncio.Event()

        async def loses(self, *args, **options):
            if lost == "tool round" and options["request"].kind != "tool-round":
                return await store(self, *args, **options)
            # This write isn't cancelled half way, so it fails once the turn was told to stop.
            stopping.set()
            await stopped.wait()
            raise ConnectionError("the store is away")

        usage = {"input_tokens": 1000, "output_tokens": 1000}
        calls_tool = [
            ModelStreamEvent.tool_call(name="lookup", arguments={}, id="call-1"),
            ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": usage}),
        ]
        provider = ScriptedModelProvider([_says("paused") if lost == "answer" else calls_tool])
        async with _turn(
            "memory",
            tmp_path,
            request,
            provider=provider,
            tools=[_Lookup()],
            budget_policy=BudgetPolicy(limits=[_budget(scope="app")]),
        ) as turn:
            with monkeypatch.context() as patched:
                patched.setattr(_RuntimeCheckpointSessionStore, name, loses)
                run = asyncio.ensure_future(
                    turn.hosting.run_to_wait(turn.request(), turn.registration, context=WORKER)
                )
                await stopping.wait()
                run.cancel()
                stopped.set()
                await asyncio.wait([run])
            before = await turn.stored()
            turn.clock.advance(60)
            with pytest.raises(ExternalWaitUnavailable):
                await turn.recover()
            assert await turn.stored() != before
            assert len(provider.requests) == 1
            # A person is asked about the tool call that the budget kept from running.
            await turn.is_left("no budget to go on" if lost == "answer" else "approval")

    _run(scenario())


def _studio(folder):
    """An environment whose files are saved at the end of a turn."""

    for name in ("source", "target"):
        (folder / name).mkdir(exist_ok=True)
    return Environment(
        EnvironmentSpec(name="studio"),
        workspace=LocalWorkspace(folder / "source", workspace_id="source"),
        binding=SyncBinding(
            target_workspace=LocalWorkspace(folder / "target", workspace_id="target")
        ),
    )


def _spent(folder):
    return {"budget_policy": BudgetPolicy(limits=[_budget(scope="app")])}


async def _dies_while_it_saves(folder):
    """A process of its own: a budget ends its turn, and it is gone before the files are saved."""

    async def dies(*_args, **_options):
        os._exit(7)

    async with _turn("sqlite", folder, None, ["paused"], **_spent(folder)) as turn:
        turn.app.register_environment(_studio(folder), default=True)
        (folder / "registration.json").write_text(turn.registration.model_dump_json())
        stream = turn.provider.stream

        async def writes(request):
            (folder / "target" / "answer.txt").write_text("saved")
            async for event in stream(request):
                yield event

        turn.provider.stream = writes
        LocalWorkspace.write_bytes = dies
        await turn.is_ended()


def test_files_that_a_dead_process_did_not_save_are_saved_first(tmp_path):
    died = subprocess.run(
        [sys.executable, "-m", "tests.core.test_external_wait_budgets", str(tmp_path)],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert died.returncode == 7, died.stderr
    registration = ExternalWaitRegistration.model_validate_json(
        (tmp_path / "registration.json").read_text()
    )

    async def scenario():
        saved = tmp_path / "source" / "answer.txt"
        async with _turn(
            "sqlite", tmp_path, None, registration=registration, **_spent(tmp_path)
        ) as turn:
            turn.app.register_environment(_studio(tmp_path), default=True)
            assert not saved.exists()
            turn.clock.advance(3600)
            await turn.is_left("did not reach its whole-turn wait")
            await turn.app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=_SESSION, inactive_for_seconds=0)
            )
            assert saved.read_text() == "saved"
            await turn.is_left("no budget to go on")
            assert not turn.provider.requests

    _run(scenario())


@pytest.mark.parametrize("where", ["policy", "request"])
def test_a_turn_that_finished_up_for_its_budget_is_left_alone(where, tmp_path, request):
    """Its last step was its last because of the budget, whatever room there is later."""

    async def scenario():
        limit = _budget(Decimal("0.0021"), scope="app")
        policy = BudgetPolicy(limits=[limit]) if where == "policy" else None
        async with _turn(
            "memory", tmp_path, request, ["paused", "valid"], budget_policy=policy
        ) as turn:
            await turn.is_ended(
                structured_output=_SPEC,
                limits=RunLimits(on_limit="finish"),
                budget_limits=(limit,) if where == "request" else (),
            )
            events = await turn.events()
            assert events[-1].type is EventType.SESSION_INTERRUPTED
            assert events[-1].payload["finish_up"] is True
            await turn.is_left("finished up for a limit")

    _run(scenario())


if __name__ == "__main__":
    asyncio.run(_dies_while_it_saves(Path(sys.argv[1])))
