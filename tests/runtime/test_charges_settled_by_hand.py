"""A person says what a call was charged when its provider can't, and the first amount stays."""

from __future__ import annotations

import asyncio
import logging
from decimal import Decimal
from typing import Any

import pytest
from tests.runtime.test_pending_request_charges import (
    RESERVED,
    USAGE,
    Provider,
    Worker,
    on,
)
from tests.runtime.test_pending_request_charges import database as database

from cayu.budgets import LateRequestCharge, PendingRequestCharge, RequestCharge
from cayu.providers import ModelStreamEvent

SHARED = pytest.mark.parametrize("database", ["sqlite", "postgres"], indirect=True)


async def late(worker: Worker, **options: Any) -> list[LateRequestCharge]:
    """The app budget's calls, read one to a page."""

    calls, after = [], None
    while True:
        page = await worker.ledger.list_late_request_charges(
            scope="app", key=None, after=after, limit=1, **options
        )
        calls += page.entries
        after = page.next_cursor
        if after is None:
            return calls


async def settle(worker: Worker, amount: str | None, *, by: str = "local:ana", call: Any = None):
    call = call or (await late(worker))[0]
    return await worker.ledger.settle_request_charge(
        reservation_id=call.record.reservation_id,
        request_id=call.request_id,
        amount=None if amount is None else Decimal(amount),
        settled_by=by,
        reason="read on the invoice",
    )


def test_calls_that_count_in_full_are_listed_and_settled(database) -> None:
    provider = Provider(charges={"r1": "0.0001"})

    async def scenario(worker: Worker) -> None:
        for number in range(2):
            await worker.run(f"s{number}")
        calls = await late(worker)
        assert [(c.request_id, c.record.session_id) for c in calls] == [("r0", "s0"), ("r1", "s1")]
        assert all(c.open and c.held == c.counted == RESERVED for c in calls)
        assert all(c.outcome is None and c.charged is None for c in calls)
        assert [c.request_id for c in await late(worker, request_id="r1")] == ["r1"]
        assert not await late(worker, provider_name="example")

        settled = await settle(worker, "0.0005")
        assert settled.changed and settled.amount == Decimal("0.0005")
        assert await worker.used() == Decimal("0.0005") + RESERVED
        # That alone makes room, so the provider isn't asked, and never about this call.
        assert await worker.run("s2") is None and provider.asked == []
        assert await worker.run("s3") is None and provider.asked == ["r1"]
        assert [c.request_id for c in await late(worker)] == ["r2", "r3"]
        first, second, *_ = await late(worker, include_settled=True)
        assert (first.outcome, first.counted, first.settled_by, first.reason) == (
            "by_hand",
            Decimal("0.0005"),
            "local:ana",
            "read on the invoice",
        )
        assert (second.outcome, second.charged, second.settled_by) == (
            "reported",
            Decimal("0.0001"),
            None,
        )

    on(Worker(database, provider), scenario)


def test_the_first_amount_stays(database) -> None:
    async def scenario(worker: Worker) -> None:
        for number in range(3):
            await worker.run(f"s{number}")
        reported, other, *_ = await late(worker, include_settled=True)
        # The provider gave the first one's amount to make room for the third call.
        again = await settle(worker, "0.0001", call=reported)
        assert (again.changed, again.amount, again.outcome) == (
            False,
            Decimal("0.0005"),
            "reported",
        )
        # A person can leave a call in full for good, and nobody changes that either.
        assert (await settle(worker, None, call=other)).amount == RESERVED
        [full] = await late(worker, request_id=other.request_id, include_settled=True)
        assert (full.outcome, full.charged, full.counted) == ("by_hand", RESERVED, RESERVED)
        again = await settle(worker, "0.0001", by="local:ben", call=other)
        assert (again.changed, again.amount, again.settled_by) == (False, RESERVED, "local:ana")
        assert await worker.used() == Decimal("0.0005") + 2 * RESERVED
        with pytest.raises(KeyError):
            await worker.ledger.settle_request_charge(
                reservation_id=other.record.reservation_id,
                request_id="unknown",
                amount=None,
                settled_by="local:ana",
                reason="none",
            )

    on(Worker(database, Provider(charges={"r0": "0.0005"})), scenario)


@pytest.mark.parametrize("answer", [None, RequestCharge(Decimal("0.0001"), "EUR")])
def test_an_answer_without_an_amount_leaves_the_call_open(database, answer) -> None:
    async def scenario(worker: Worker) -> None:
        await worker.run("s0")
        await worker.run("s1")
        assert await worker.run("s2") is not None
        [call] = await late(worker, request_id="r0")
        assert call.outcome == ("unavailable" if answer is None else "other_currency")
        # Nobody gave an amount, so none is shown, and the call still counts in full.
        assert call.open and call.charged is None and call.counted == RESERVED
        assert (await settle(worker, "0.0002", call=call)).changed
        assert await worker.used() == Decimal("0.0002") + RESERVED
        assert await worker.run("s3") is None

    on(Worker(database, Provider(charges={"r0": answer})), scenario)


@SHARED
@pytest.mark.parametrize("by_hand", ["0.0001", "0.0030", "0.0005"])
def test_an_amount_read_after_a_person_settled_changes_nothing(database, by_hand, caplog) -> None:
    provider = Provider(charges={"r0": "0.0005"})

    async def scenario(worker: Worker) -> None:
        person = Worker(database, Provider())
        ask = provider.read_request_charge

        async def meanwhile(request_id: str) -> Any:
            charge = await ask(request_id)
            if request_id == "r0":
                assert (await settle(person, by_hand)).changed
            return charge

        provider.read_request_charge = meanwhile  # type: ignore[method-assign]
        try:
            await worker.run("s0")
            await worker.run("s1")
            refused = await worker.run("s2")
            assert (refused is None) == (by_hand != "0.0030")
            [call] = await late(worker, request_id="r0", include_settled=True)
            assert (call.outcome, call.charged) == ("by_hand", Decimal(by_hand))
            calls = RESERVED if refused else 2 * RESERVED
            assert await worker.used() == Decimal(by_hand) + calls
        finally:
            await person.close()

    with caplog.at_level(logging.WARNING, logger="cayu.budgets"):
        on(Worker(database, provider), scenario)
    logged = [m for m in caplog.messages if "a person had settled it" in m]
    if by_hand == "0.0005":
        assert not logged
    else:
        [message] = logged
        assert "0.0005" in message and by_hand in message and "r0" in message


@SHARED
def test_two_people_at_once_leave_one_amount(database) -> None:
    async def scenario(worker: Worker) -> None:
        other = Worker(database, Provider())
        try:
            await worker.run("s0")
            [call] = await late(worker)
            answers = await asyncio.gather(
                settle(worker, "0.0001", by="local:ana", call=call),
                settle(other, "0.0003", by="local:ben", call=call),
            )
            assert sorted(answer.changed for answer in answers) == [False, True]
            assert len({(answer.amount, answer.settled_by) for answer in answers}) == 1
            assert await worker.used() == answers[0].amount
        finally:
            await other.close()

    on(Worker(database, Provider()), scenario)


def test_a_request_id_is_used_as_the_provider_wrote_it(database) -> None:
    def answer(request_id: str) -> list[ModelStreamEvent]:
        charge = PendingRequestCharge(request_id).payload()
        payload = {"finish_reason": "stop", "usage": USAGE, "request_charge": charge}
        return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed(payload)]

    async def scenario(worker: Worker) -> None:
        await worker.run("s0")
        await worker.run("s1")
        assert [call.request_id for call in await late(worker)] == ["r0 ", "r1"]
        [call] = await late(worker, request_id="r0 ")
        assert (await settle(worker, "0.0001", call=call)).changed

    on(Worker(database, Provider(answer("r0 "), answer("r1"))), scenario)
