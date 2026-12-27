"""The amount of a limit that reserves is read at each reservation, on every worker."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import product
from typing import Any
from uuid import uuid4

import pytest

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    ResumeRequest,
    RunRequest,
    Tool,
    ToolResult,
    ToolSpec,
)
from cayu.budgets import (
    BudgetLedger,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetReservationRecord,
    InMemoryBudgetLedger,
    ModelPrice,
    PriceBook,
)
from cayu.budgets._batch import BudgetBatchMember
from cayu.budgets._managed_amounts import ManagedAmount, ManagedAmountAnswer
from cayu.budgets.base import _effective_budget_limits, _with_managed_amount
from cayu.evals import ScriptedModelProvider
from cayu.execution_units import ModelAttemptIdentity
from cayu.managed_settings import (
    ManagedSettings,
    ManagedSettingsChannel,
    ManagedSettingsConflict,
    ManagedSettingsSnapshot,
    ManagedSettingsUnavailable,
)
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.records import SessionStatus
from cayu.storage import (
    PostgresBudgetLedger,
    PostgresSessionStore,
    SQLiteBudgetLedger,
    SQLiteSessionStore,
)
from cayu.storage.migrations import SchemaMode

KEY = "budget.app.max_estimated_cost"
BACKENDS = ["memory", "sqlite", "postgres"]
USAGE = {"input_tokens": 100, "output_tokens": 100}  # 0.0002
PRICES = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="scripted", model="model", input_per_million=1, output_per_million=1
        ),
    )
)


def limit(cap: str = "1", **options: Any) -> BudgetLimit:
    options.setdefault(
        "reservation", BudgetReservation(max_input_tokens=1000, max_output_tokens=1000)
    )
    return BudgetLimit(scope="app", max_estimated_cost=Decimal(cap), pricing=PRICES, **options)


@dataclass
class Cloud:
    """The settings Cloud holds, and how each worker reads them."""

    values: dict[str, Any] = field(default_factory=dict)
    revision: int = 1
    application_id: str = "acme-agent"
    conflicts: tuple[ManagedSettingsConflict, ...] = ()
    good_for: timedelta = timedelta(minutes=5)

    def set(self, amount: float | None) -> None:
        self.values = {} if amount is None else {KEY: amount}
        self.revision += 1


class Channel(ManagedSettingsChannel):
    release_id = "rel-1"

    def __init__(self, cloud: Cloud) -> None:
        self.cloud = cloud
        self.cut_off = False

    async def read(self) -> ManagedSettingsSnapshot:
        return self.read_at_build()

    async def report(self, report: Any) -> None:
        return None

    def read_at_build(self) -> ManagedSettingsSnapshot:
        if self.cut_off:
            raise ManagedSettingsUnavailable
        return ManagedSettingsSnapshot(
            contract="cayu.managed-settings-values/v1",
            application_id=self.cloud.application_id,
            release_id=self.release_id,
            schema_digest="sha256:" + "0" * 64,
            revision=self.cloud.revision,
            valid_until=datetime.now(UTC) + self.cloud.good_for,
            values=dict(self.cloud.values),
            conflicts=self.cloud.conflicts,
        )


class Pause(Tool):
    """Runs what the test gives it between two model calls."""

    spec = ToolSpec(
        name="pause",
        description="Pause.",
        input_schema={"type": "object"},
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests.pause", behavior_version="1", implementation_version="1"
        ),
    )

    def __init__(self, during: Any) -> None:
        self.during = during

    async def run(self, ctx, args) -> ToolResult:
        await self.during()
        return ToolResult(content="done")


def completed(reason: str) -> ModelStreamEvent:
    return ModelStreamEvent.completed({"finish_reason": reason, "usage": USAGE})


def two_calls() -> ScriptedModelProvider:
    call = ModelStreamEvent.tool_call(id="call-1", name="pause", arguments={})
    return ScriptedModelProvider(
        [
            [call, completed("tool_calls")],
            *([[ModelStreamEvent.text_delta("ok"), completed("stop")]] * 3),
        ]
    )


class Worker:
    """One process on its own connections to a shared database."""

    def __init__(self, database: Any, cloud: Cloud, during: Any = None, **options: Any) -> None:
        if str(database).startswith("sqlite:"):
            path = str(database).removeprefix("sqlite:")
            self.store: Any = SQLiteSessionStore(path)
            self.ledger: BudgetLedger = SQLiteBudgetLedger(path)
        else:
            self.store = PostgresSessionStore(database, schema_mode=SchemaMode.CREATE)
            self.ledger = PostgresBudgetLedger(database, schema_mode=SchemaMode.CREATE)
        self.channel = Channel(cloud)
        self.provider = two_calls()
        self.app = CayuApp(
            session_store=self.store,
            budget_ledger=self.ledger,
            enable_logging=False,
            managed_settings=ManagedSettings(self.channel),
            budget_policy=BudgetPolicy(limits=options.pop("limits", (limit("1"),))),
        )
        self.app.register_provider(self.provider, default=True)

        async def nothing() -> None:
            return None

        self.app.register_agent(
            AgentSpec(name="assistant", model="model"), tools=[Pause(during or nothing)]
        )

    async def poll(self) -> None:
        assert self.app.managed_settings_controller is not None
        await self.app.managed_settings_controller.poll_once()

    async def run(self, session_id: str) -> list[Any]:
        request = RunRequest(
            agent_name="assistant", session_id=session_id, messages=[Message.text("user", "go")]
        )
        return [event async for event in self.app.run(request)]

    async def close(self) -> None:
        await self.app.aclose()
        await self.ledger.close()
        await self.store.close()


def refusals(events: list[Any]) -> list[Decimal]:
    return [
        Decimal(event.payload["maximum"])
        for event in events
        if event.type is EventType.BUDGET_RESERVATION_FAILED
    ]


def at(ledger: Any, moment: datetime) -> None:
    """Set the clock a ledger admits by."""

    async def database_now(cur: Any) -> datetime:
        return moment

    ledger._clock = lambda: moment
    if isinstance(ledger, PostgresBudgetLedger):
        ledger._budget_database_now = database_now  # type: ignore[method-assign]


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path) -> str:
    if request.param == "sqlite":
        return f"sqlite:{tmp_path / 'state.sqlite'}"
    return request.getfixturevalue("postgres_test_dsn")


@pytest.mark.parametrize("cut_off", [False, True], ids=["same-worker", "worker-cut-off-from-cloud"])
def test_a_cap_lowered_mid_run_refuses_the_next_call(database, cut_off) -> None:
    async def main() -> None:
        cloud = Cloud()

        async def lower() -> None:
            # 0.0002 is spent, so the check still passes; the next reservation needs 0.002.
            cloud.set(0.001)
            if not cut_off:
                await running.poll()
                return
            running.channel.cut_off = True
            await running.poll()
            other = Worker(database, cloud)
            try:
                assert refusals(await other.run("other")) == [Decimal("0.001")]
                assert not other.provider.requests
            finally:
                await other.close()

        running = Worker(database, cloud, lower)
        try:
            events = await running.run("running")
            assert refusals(events) == [Decimal("0.001")]
            # The call before it was made and settled.
            assert len(running.provider.requests) == 1
            assert [e.type for e in events].count(EventType.BUDGET_RECONCILED) == 1
        finally:
            await running.close()

    asyncio.run(main())


def test_a_worker_that_the_new_cap_stops_still_tells_the_others(database) -> None:
    async def main() -> None:
        cloud = Cloud()
        told_of_it, cut_off = Worker(database, cloud), Worker(database, cloud)
        try:
            await told_of_it.run("first")
            # Less than what is spent already, so the check stops this worker and it
            # makes no reservation.
            cloud.set(0.0001)
            await told_of_it.poll()
            cut_off.channel.cut_off = True
            await cut_off.poll()
            stopped = await told_of_it.run("second")
            assert EventType.BUDGET_LIMIT_REACHED in [event.type for event in stopped]
            assert not refusals(stopped)
            assert refusals(await cut_off.run("third")) == [Decimal("0.0001")]
            assert not cut_off.provider.requests
            # Raised again: the worker cut off follows as soon as one that knows is at work.
            cloud.set(0.5)
            await told_of_it.poll()
            assert not refusals(await told_of_it.run("fourth"))
            assert not refusals(await cut_off.run("fifth"))
        finally:
            await told_of_it.close()
            await cut_off.close()

    asyncio.run(main())


def test_a_restored_cap_holds_once_the_old_answer_expired(database) -> None:
    async def main() -> None:
        cloud = Cloud(values={KEY: 5}, revision=9, good_for=timedelta(hours=1))
        restored, cut_off = Worker(database, cloud), Worker(database, cloud)
        try:
            await restored.run("first")
            # Cloud's database goes back to an earlier revision with a cap below the spending.
            cloud.values, cloud.revision, cloud.good_for = {KEY: 0.0001}, 3, timedelta(hours=9)
            await restored.poll()
            cut_off.channel.cut_off = True
            await cut_off.poll()
            stopped = await restored.run("second")
            assert EventType.BUDGET_LIMIT_REACHED in [event.type for event in stopped]
            # Both answers are good, so the higher revision holds.
            assert not refusals(await cut_off.run("third"))
            # It expires, and nobody tells the ledger anything more.
            at(cut_off.ledger, datetime.now(UTC) + timedelta(hours=2))
            assert refusals(await cut_off.run("fourth")) == [Decimal("0.0001")]
        finally:
            await restored.close()
            await cut_off.close()

    asyncio.run(main())


def test_the_ledger_learns_only_what_is_new(tmp_path) -> None:
    async def main() -> None:
        cloud = Cloud()
        worker = Worker(f"sqlite:{tmp_path / 'state.sqlite'}", cloud)
        learned: list[int] = []
        real = SQLiteBudgetLedger._learn_managed_amounts

        class Counts(SQLiteBudgetLedger):
            _reads_managed_amounts = True
            reserve = SQLiteBudgetLedger.reserve
            reserve_batch = SQLiteBudgetLedger.reserve_batch

            async def _learn_managed_amounts(self, limits):
                learned.append(len(limits))
                await real(self, limits)

        await worker.ledger.close()
        worker.ledger = worker.app._run_limit_controller._budget_ledger = Counts(
            tmp_path / "state.sqlite"
        )
        try:
            # Two model calls each, with a check and a reservation for either.
            await worker.run("first")
            await worker.run("second")
            assert learned == [1]
            await worker.poll()
            await worker.run("third")
            assert learned == [1, 1]
        finally:
            await worker.close()

    asyncio.run(main())


def test_a_ledger_of_the_applications_own_is_held_to_the_amount_it_was_given(tmp_path) -> None:
    class Remembers(SQLiteBudgetLedger):
        """Answers with the first maximum it was asked for."""

        first: Decimal | None = None

        async def reserve(self, *, limit, **options):
            assert limit.managed_amount is None
            self.first = self.first or limit.max_estimated_cost
            result = await super().reserve(limit=limit, **options)
            return result.model_copy(update={"maximum": self.first})

    async def main() -> None:
        cloud = Cloud()
        worker = Worker(f"sqlite:{tmp_path / 'state.sqlite'}", cloud)
        await worker.ledger.close()
        worker.ledger = Remembers(tmp_path / "state.sqlite")
        worker.app._run_limit_controller._budget_ledger = worker.ledger
        try:
            assert not refusals(await worker.run("first"))
            cloud.set(0.5)
            await worker.poll()
            asked = len(worker.provider.requests)
            events = await worker.run("second")
            assert events[-1].type is EventType.SESSION_FAILED
            assert "changed its requested identity" in str(events[-1].payload)
            assert len(worker.provider.requests) == asked
        finally:
            await worker.close()

    asyncio.run(main())


def test_a_paused_session_resumes_under_the_amount_of_now(database) -> None:
    async def main() -> None:
        cloud = Cloud({KEY: 0.001})
        first = Worker(database, cloud)
        try:
            assert refusals(await first.run("s")) == [Decimal("0.001")]
            session = await first.store.load("s")
            assert session.status is SessionStatus.INTERRUPTED
        finally:
            await first.close()
        # A new process, a new amount in Cloud and another one in the code: no adoption.
        cloud.set(0.01)
        second = Worker(database, cloud, limits=(limit("3"),))
        try:
            events = [
                event
                async for event in second.app.resume(
                    ResumeRequest(session_id="s", messages=[Message.text("user", "on")])
                )
            ]
            assert not refusals(events)
            session = await second.store.load("s")
            assert session.status is SessionStatus.COMPLETED
        finally:
            await second.close()

    asyncio.run(main())


def test_the_setting_is_live_only_for_a_limit_that_reserves(tmp_path) -> None:
    async def main() -> None:
        check_only = limit("2", reservation=None).model_copy(
            update={"scope": "agent", "key": "assistant"}
        )
        other = "budget.agent-assistant.max_estimated_cost"
        cloud = Cloud()
        worker = Worker(
            f"sqlite:{tmp_path / 'state.sqlite'}", cloud, limits=(limit("1"), check_only)
        )
        try:
            applies = {item.key: item.applies for item in worker.app.managed_settings()}
            assert (applies[KEY], applies[other]) == ("live", "restart")
            cloud.set(0.5)
            cloud.values[other] = 0.5
            await worker.poll()
            policy = worker.app.budget_policy
            assert policy is not None
            assert [item.max_estimated_cost for item in policy.limits] == [Decimal("0.5"), 2]
            assert worker.app.managed_setting_value(KEY) == 0.5
            outcomes = {item["key"]: item["outcome"] for item in worker.app._managed_outcomes()}
            assert (outcomes[KEY], outcomes[other]) == ("adopted", "refused")
        finally:
            await worker.close()

    asyncio.run(main())


def test_a_channel_may_keep_its_application_id_as_a_plain_attribute() -> None:
    class Named(Channel):
        def __init__(self, cloud: Cloud) -> None:
            super().__init__(cloud)
            self.application_id = "acme-agent"

    assert (Channel(Cloud()).application_id, Named(Cloud()).application_id) == (None, "acme-agent")


@pytest.mark.parametrize("value", [-1, "much", None], ids=["negative", "text", "conflict"])
def test_a_value_this_release_cannot_use_says_nothing_about_the_amount(tmp_path, value) -> None:
    async def main() -> None:
        cloud = Cloud({} if value is None else {KEY: value})
        if value is None:
            cloud.conflicts = (ManagedSettingsConflict(key=KEY, reason="type"),)
        worker = Worker(f"sqlite:{tmp_path / 'state.sqlite'}", cloud)
        try:
            policy = worker.app.budget_policy
            assert policy is not None
            [app_limit] = _effective_budget_limits(policy.limits, identity_namespace="app_policy")
            managed = worker.app._managed_budget_amount(app_limit)
            assert managed == ManagedAmount(application_id="acme-agent", code_amount=Decimal(1))
        finally:
            await worker.close()

    asyncio.run(main())


NOW = datetime.now(UTC)
A_DAY = 24 * 60


def told(
    amount: str | None, revision: int, *, minutes: float = A_DAY, application_id: str = "acme-agent"
) -> ManagedAmount:
    """A process whose answer is good for ``minutes`` more, or expired that long ago.

    A day by default: a slow run must not outlive the answers it compares.
    """

    return ManagedAmount(
        application_id=application_id,
        code_amount=Decimal(1),
        answer=ManagedAmountAnswer(
            amount=None if amount is None else Decimal(amount),
            revision=revision,
            valid_until=NOW + timedelta(minutes=minutes),
        ),
    )


ONE = Decimal(1)
UNTOLD = ManagedAmount(application_id="acme-agent", code_amount=Decimal(1))


@pytest.mark.parametrize("batch", [False, True], ids=["reserve", "reserve-batch"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        pytest.param([told("5", 1), told("0.001", 2), UNTOLD], "0.001", id="lowered"),
        pytest.param([told("0.001", 1), told("5", 2), UNTOLD], "5", id="raised"),
        pytest.param([told("5", 1), told(None, 2), UNTOLD], "1", id="cleared"),
        pytest.param([told("5", 2), told("9", 1)], "5", id="late-older-answer"),
        # Two servers whose clocks differ: the change counts, not the clock.
        pytest.param([told("5", 1), told("7", 2, minutes=A_DAY - 1)], "7", id="clocks-apart"),
        # Cloud's database went back: its later answer holds once the old one expired.
        pytest.param([told("5", 9, minutes=-1), told("7", 3)], "7", id="revision-went-back"),
        pytest.param([told("7", 3), told("5", 9, minutes=-1)], "7", id="answer-from-before"),
        # Read again, the lowered cap holds against an answer from before the change.
        pytest.param(
            [told("0.001", 2, minutes=-1), told("0.001", 2), told("5", 1, minutes=9)],
            "0.001",
            id="confirmed-then-stale",
        ),
        pytest.param(
            [told("0.001", 2, minutes=-2), told("5", 1, minutes=-1)], "0.001", id="cut-off-for-long"
        ),
        pytest.param(
            [told("0.001", 2), told("5", 3), told("0.001", 2), UNTOLD], "5", id="raised-again"
        ),
        pytest.param([UNTOLD], "1", id="never-told"),
        pytest.param(
            [told("5", 1), told("7", 2, application_id="other"), UNTOLD], "5", id="two-apps"
        ),
    ],
)
def test_the_latest_answer_any_process_gave_holds(
    tmp_path, request, backend, batch, answers, expected
) -> None:
    postgres = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def main() -> None:
        ledger: BudgetLedger
        if backend == "memory":
            ledger = InMemoryBudgetLedger()
        elif backend == "sqlite":
            ledger = SQLiteBudgetLedger(tmp_path / "ledger.sqlite")
        else:
            ledger = PostgresBudgetLedger(postgres, schema_mode=SchemaMode.CREATE)
        # A budget of its own, since the PostgreSQL database is the module's.
        budget = limit().model_copy(update={"scope": "causal", "key": uuid4().hex})
        [app_limit] = _effective_budget_limits((budget,), identity_namespace="app_policy")

        async def refused_at(managed: ManagedAmount) -> Decimal:
            attempt = ModelAttemptIdentity(
                model_step_id=f"mstep_{uuid4().hex}", model_attempt_id=f"matt_{uuid4().hex}"
            )
            own = _with_managed_amount(app_limit, managed, managed.amount(managed.answer))
            await ledger._learn_managed_amounts((own,))
            who = {
                "session_id": "s",
                "agent_name": "assistant",
                "provider_name": "scripted",
                "model": "model",
            }
            if not batch:
                result = await ledger.reserve(
                    limit=own,
                    model_attempt_identity=attempt,
                    requested_amount=Decimal(100),
                    **who,
                )
                assert not result.accepted
                return result.maximum
            record = BudgetReservationRecord(
                budget_limit_id=own.budget_limit_id,
                model_step_id=attempt.model_step_id,
                model_attempt_id=attempt.model_attempt_id,
                scope=own.scope,
                key=own.key,
                window=own.window,
                currency=own.currency,
                reserved_amount=Decimal(100),
                **who,
            )
            reserved = await ledger.reserve_batch(members=(BudgetBatchMember(own, record),))
            assert reserved.failure is not None
            return reserved.failure.maximum

        try:
            seen = [await refused_at(answer) for answer in answers]
            assert seen[-1] == Decimal(expected)
        finally:
            if not isinstance(ledger, InMemoryBudgetLedger):
                await ledger.close()

    asyncio.run(main())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_refused_batch_keeps_the_amounts_of_its_later_limits(tmp_path, request, backend) -> None:
    postgres = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def main() -> None:
        ledger: Any
        if backend == "memory":
            ledger = InMemoryBudgetLedger()
        elif backend == "sqlite":
            ledger = SQLiteBudgetLedger(tmp_path / "ledger.sqlite")
        else:
            ledger = PostgresBudgetLedger(postgres, schema_mode=SchemaMode.CREATE)
        budgets = [
            limit().model_copy(update={"scope": "causal", "key": uuid4().hex}) for _ in range(2)
        ]
        own = _effective_budget_limits(budgets, identity_namespace="app_policy")

        def member(which: int, managed: ManagedAmount, amount: str) -> BudgetBatchMember:
            at = _with_managed_amount(own[which], managed, managed.amount(managed.answer))
            record = BudgetReservationRecord(
                budget_limit_id=at.budget_limit_id,
                model_step_id="mstep_" + "a" * 32,
                model_attempt_id="matt_" + "b" * 32,
                scope=at.scope,
                key=at.key,
                window=at.window,
                currency=at.currency,
                reserved_amount=Decimal(amount),
                session_id="s",
                agent_name="assistant",
                provider_name="scripted",
                model="model",
            )
            return BudgetBatchMember(at, record)

        try:
            both = (member(0, told("0.1", 2), "0.5"), member(1, told("0.2", 2), "0.5"))
            await ledger._learn_managed_amounts(tuple(item.limit for item in both))
            refused = await ledger.reserve_batch(members=both)
            assert refused.failure.budget_limit_id == own[0].budget_limit_id
            later = await ledger.reserve_batch(members=(member(1, UNTOLD, "0.5"),))
            assert later.failure is not None and later.failure.maximum == Decimal("0.2")
        finally:
            if backend != "memory":
                await ledger.close()

    asyncio.run(main())


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_answers_hold_in_turn_whenever_each_is_told(tmp_path, request, backend) -> None:
    """Each answer is told once. The ledger still admits as if both were told at every step."""

    postgres = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    def by_the_rule(held, answer, now):
        """What holds after ``answer`` meets ``held``, with nothing kept but the winner."""

        if held is None:
            return answer
        if min(held.valid_until, answer.valid_until) > now:
            return max(held, answer, key=lambda each: each.revision)
        if answer.revision < held.revision and answer.valid_until <= now:
            return held
        return max(held, answer, key=lambda each: (each.valid_until, each.revision))

    async def main() -> None:
        ledger: Any
        if backend == "memory":
            ledger = InMemoryBudgetLedger()
        elif backend == "sqlite":
            ledger = SQLiteBudgetLedger(tmp_path / "ledger.sqlite")
        else:
            ledger = PostgresBudgetLedger(postgres, schema_mode=SchemaMode.CREATE)
        try:
            for first, second, good, longer, later in product(
                (3, 9), (3, 9), (1, 2, 3), (1, 2, 3), range(4)
            ):
                if first == second:
                    continue
                # Expiries lie between the steps, so every state is met.
                one = told(str(first), first, minutes=good - 0.5)
                two = told(str(second), second, minutes=longer - 0.5)
                budget = limit().model_copy(update={"scope": "causal", "key": uuid4().hex})
                [own] = _effective_budget_limits((budget,), identity_namespace="app_policy")
                held = None
                for step in range(4):
                    now = NOW + timedelta(minutes=step)
                    at(ledger, now)
                    known = [one] if step < later else [one, two]
                    for managed in known:
                        held = by_the_rule(held, managed.answer, now)
                    if step == 0:
                        await ledger._learn_managed_amounts((_with_managed_amount(own, one, ONE),))
                    if step == later:
                        await ledger._learn_managed_amounts((_with_managed_amount(own, two, ONE),))
                    for managed in (*known, UNTOLD):
                        result = await ledger.reserve(
                            limit=_with_managed_amount(own, managed, ONE),
                            model_attempt_identity=ModelAttemptIdentity(
                                model_step_id=f"mstep_{uuid4().hex}",
                                model_attempt_id=f"matt_{uuid4().hex}",
                            ),
                            requested_amount=Decimal(100),
                            session_id="s",
                            agent_name="assistant",
                            provider_name="scripted",
                            model="model",
                        )
                        case = (first, second, good, longer, later, step)
                        assert result.maximum == held.amount, case
        finally:
            if backend != "memory":
                await ledger.close()

    asyncio.run(main())


def test_reservations_above_a_lowered_cap_stay_and_count(tmp_path) -> None:
    async def main() -> None:
        ledger = SQLiteBudgetLedger(tmp_path / "ledger.sqlite")
        [app_limit] = _effective_budget_limits((limit(),), identity_namespace="app_policy")

        async def reserve(managed: ManagedAmount):
            own = _with_managed_amount(app_limit, managed, managed.amount(managed.answer))
            await ledger._learn_managed_amounts((own,))
            return await ledger.reserve(
                limit=own,
                session_id="s",
                agent_name="assistant",
                provider_name="scripted",
                model="model",
                model_attempt_identity=ModelAttemptIdentity(
                    model_step_id=f"mstep_{uuid4().hex}", model_attempt_id=f"matt_{uuid4().hex}"
                ),
                requested_amount=Decimal("0.4"),
            )

        try:
            held = await reserve(told("1", 1))
            assert held.accepted and held.record is not None
            refused = await reserve(told("0.3", 2))
            assert (refused.accepted, refused.actual) == (False, Decimal("0.8"))
            # The call in flight settles at what it cost, and then the next one fits.
            await ledger.reconcile(
                reservation_id=held.record.reservation_id, actual_amount=Decimal("0.1")
            )
            assert (await reserve(told("0.5", 3))).accepted
        finally:
            await ledger.close()

    asyncio.run(main())
