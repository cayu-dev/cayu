from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Literal

import pytest
from pydantic import ValidationError
from tests.core._execution_unit_fixtures import model_attempt_identity

from cayu.budgets.base import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    InMemoryBudgetLedger,
    _copy_effective_budget_limit,
    _operation_budget_limits_for_session,
    app_budget_execution_profile_ids,
    budget_limits_for_session,
    request_budget_limits_for_session,
)
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.storage import SQLiteBudgetLedger


def _price_book(*, rate: str = "1000000") -> PriceBook:
    return PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="fake",
                model="fake-model",
                input_per_million=Decimal(rate),
                output_per_million=Decimal(rate),
            ),
        )
    )


def _limit(
    *,
    maximum: str = "1.5",
    rate: str = "1000000",
    action: Literal["interrupt", "notify"] = "interrupt",
) -> BudgetLimit:
    return BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal(maximum),
        pricing=_price_book(rate=rate),
        action=action,
        reservation=BudgetReservation(max_input_tokens=1, max_output_tokens=0),
    )


def _resolve_policy(policy: BudgetPolicy):
    return budget_limits_for_session(
        policy=policy,
        agent_name="assistant",
        causal_budget_id="job_1",
    )


def test_effective_limit_ids_are_stable_distinct_and_semantic() -> None:
    duplicate_policy = BudgetPolicy(limits=(_limit(), _limit()))

    first = _resolve_policy(duplicate_policy)
    reconstructed = _resolve_policy(
        BudgetPolicy.model_validate(duplicate_policy.model_dump(mode="json"))
    )
    with_unrelated_entry = _resolve_policy(
        BudgetPolicy(limits=(_limit(rate="9000000"), *duplicate_policy.limits))
    )
    changed = _resolve_policy(BudgetPolicy(limits=(_limit(rate="2000000"),)))

    assert first[0].budget_limit_id != first[1].budget_limit_id
    assert [limit.budget_limit_id for limit in reconstructed] == [
        limit.budget_limit_id for limit in first
    ]
    assert [limit.budget_limit_id for limit in with_unrelated_entry[1:]] == [
        limit.budget_limit_id for limit in first
    ]
    assert changed[0].budget_limit_id != first[0].budget_limit_id
    assert all(limit.budget_limit_id.startswith("blim_") for limit in first)
    assert all("fake-model" not in limit.budget_limit_id for limit in first)


def test_request_duplicate_membership_change_does_not_reuse_a_sibling_identity() -> None:
    def resolve(*limits: BudgetLimit) -> list[str]:
        return [
            limit.budget_limit_id
            for limit in request_budget_limits_for_session(
                limits=limits, agent_name="assistant", causal_budget_id="job_1"
            )
        ]

    assert resolve(_limit())[0] not in resolve(_limit(), _limit())


def test_the_lowest_of_a_policys_amounts_keeps_the_budgets_history() -> None:
    def ids(*amounts: str) -> dict[str, str]:
        policy = BudgetPolicy(limits=tuple(_limit(maximum=amount) for amount in amounts))
        return {
            str(limit.max_estimated_cost): limit.budget_limit_id
            for limit in _resolve_policy(policy)
        }

    alone = ids("5")["5"]
    assert ids("3")["3"] == alone
    assert ids("5", "9")["5"] == ids("9", "5")["5"] == alone
    assert ids("5", "3")["3"] == ids("3", "5")["3"] == alone
    assert ids("5", "3")["5"] != alone


def test_a_request_with_the_same_limit_does_not_decide_the_policys_identity() -> None:
    from cayu.budgets import base

    def policy_id(*, resolve_request_first: bool) -> str:
        base._DEFINITION_DIGESTS.clear()
        if resolve_request_first:
            request_budget_limits_for_session(
                limits=(_limit(),), agent_name="assistant", causal_budget_id="job_1"
            )
        return _resolve_policy(BudgetPolicy(limits=(_limit(),)))[0].budget_limit_id

    alone = policy_id(resolve_request_first=False)
    assert policy_id(resolve_request_first=True) == alone


def test_a_changed_policy_amount_changes_the_definition_and_not_the_ledger() -> None:
    def definitions(*limits: BudgetLimit) -> list[str]:
        return [limit.definition_id for limit in _resolve_policy(BudgetPolicy(limits=limits))]

    assert definitions(_limit(maximum="2")) != definitions(_limit())
    assert len(set(definitions(_limit(), _limit()))) == 2
    assert definitions(_limit()) != definitions(_limit(), _limit())[:1]
    other_agent = _limit().model_copy(update={"scope": "agent", "key": "other"})
    assert definitions(other_agent, _limit()) == definitions(_limit())


def test_an_execution_profile_leaves_out_the_amount_of_a_policy_limit_that_reserves() -> None:
    def recorded(*limits: BudgetLimit) -> tuple[str, ...]:
        return app_budget_execution_profile_ids(
            policy=BudgetPolicy(limits=limits), agent_name="assistant", causal_budget_id="job_1"
        )

    def check_only(maximum: str) -> BudgetLimit:
        return _limit(maximum=maximum).model_copy(update={"reservation": None})

    assert recorded(_limit(maximum="5")) == recorded(_limit(maximum="10"))
    assert recorded(_limit(rate="2")) != recorded(_limit(rate="3"))
    assert recorded(check_only("5")) != recorded(check_only("10"))
    # The ledger orders limits that differ in amount alone by amount; the profile doesn't.
    pair = recorded(_limit(maximum="5"), _limit(maximum="9"))
    assert len(set(pair)) == 2 and pair == recorded(_limit(maximum="10"), _limit(maximum="9"))
    assert pair != recorded(_limit(maximum="5"))


@pytest.mark.parametrize("action", ["interrupt", "notify"])
def test_a_limit_that_reserves_nothing_keeps_its_amount_in_its_identity(action) -> None:
    # An alert already sent for one amount must not silence the next one.
    def resolve(maximum: str):
        limit = _limit(maximum=maximum).model_copy(update={"reservation": None, "action": action})
        return _resolve_policy(BudgetPolicy(limits=(limit,)))[0]

    assert resolve("5").budget_limit_id != resolve("10").budget_limit_id
    assert resolve("5").budget_limit_id == resolve("5").definition_id


@pytest.mark.parametrize("store_kind", ["memory", "sqlite", "postgres"])
def test_a_lowered_cap_counts_what_the_budget_already_holds(
    tmp_path, request, store_kind: str
) -> None:
    async def scenario() -> None:
        if store_kind == "memory":
            ledger = InMemoryBudgetLedger()
        elif store_kind == "sqlite":
            ledger = SQLiteBudgetLedger(tmp_path / "lowered.sqlite")
        else:
            from cayu.storage import PostgresBudgetLedger
            from cayu.storage.migrations import SchemaMode

            ledger = PostgresBudgetLedger(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            )

        async def reserve(maximum: str, session_id: str):
            return await ledger.reserve(
                limit=_resolve_policy(BudgetPolicy(limits=(_limit(maximum=maximum),)))[0],
                session_id=session_id,
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
                model_attempt_identity=model_attempt_identity(),
            )

        try:
            for state in ("settled", "in-flight"):
                held = await reserve("3", state)
                assert held.accepted and held.record is not None
                if state == "settled":
                    await ledger.reconcile(
                        reservation_id=held.record.reservation_id,
                        actual_amount=Decimal("1"),
                        reason="model completed",
                    )
            lowered = await reserve("2.5", "lowered")
            assert not lowered.accepted
            assert lowered.actual == Decimal("3")
            assert (await reserve("3", "raised")).accepted
        finally:
            if not isinstance(ledger, InMemoryBudgetLedger):
                await ledger.close()

    asyncio.run(scenario())


def test_app_and_request_limit_namespaces_do_not_alias() -> None:
    configured = _limit()

    app_limit = _resolve_policy(BudgetPolicy(limits=(configured,)))[0]
    request_limit = request_budget_limits_for_session(
        limits=(configured,),
        agent_name="assistant",
        causal_budget_id="job_1",
    )[0]
    request_from_resolved_app_limit = request_budget_limits_for_session(
        limits=(app_limit,),
        agent_name="assistant",
        causal_budget_id="job_1",
    )[0]

    assert app_limit.budget_limit_id != request_limit.budget_limit_id
    assert request_from_resolved_app_limit.budget_limit_id == request_limit.budget_limit_id


def test_effective_limit_identity_uses_decimal_value_not_input_spelling() -> None:
    maximum_from_short_spelling = _resolve_policy(BudgetPolicy(limits=(_limit(maximum="1.0"),)))[0]
    maximum_from_long_spelling = _resolve_policy(BudgetPolicy(limits=(_limit(maximum="1.00"),)))[0]
    rate_from_integer_spelling = _resolve_policy(BudgetPolicy(limits=(_limit(rate="1000000"),)))[0]
    rate_from_exponent_spelling = _resolve_policy(BudgetPolicy(limits=(_limit(rate="1E+6"),)))[0]
    changed_rate = _resolve_policy(BudgetPolicy(limits=(_limit(rate="1000001"),)))[0]

    assert maximum_from_short_spelling.budget_limit_id == maximum_from_long_spelling.budget_limit_id
    assert rate_from_integer_spelling.budget_limit_id == rate_from_exponent_spelling.budget_limit_id
    assert changed_rate.budget_limit_id != rate_from_integer_spelling.budget_limit_id


def test_effective_limit_is_frozen_and_rejects_tampered_identity_material() -> None:
    effective = _resolve_policy(BudgetPolicy(limits=(_limit(),)))[0]

    with pytest.raises(ValidationError, match="frozen"):
        effective.max_estimated_cost = Decimal("9")

    tampered = effective.model_copy(update={"max_estimated_cost": Decimal("9")})
    with pytest.raises(ValidationError, match="configured definition"):
        _copy_effective_budget_limit(tampered)


def test_internal_operation_preserves_verified_effective_identity() -> None:
    configured = _limit()
    app_limit = _resolve_policy(BudgetPolicy(limits=(configured,)))[0]

    preserved = _operation_budget_limits_for_session(
        limits=(app_limit,),
        agent_name="assistant",
        causal_budget_id="job_1",
    )[0]
    assigned = _operation_budget_limits_for_session(
        limits=(configured,),
        agent_name="assistant",
        causal_budget_id="job_1",
    )[0]

    assert preserved.budget_limit_id == app_limit.budget_limit_id
    assert assigned.budget_limit_id != app_limit.budget_limit_id


def test_in_memory_ledger_partitions_identical_limits_by_exact_id() -> None:
    async def scenario() -> None:
        limits = _resolve_policy(BudgetPolicy(limits=(_limit(), _limit())))
        ledger = InMemoryBudgetLedger()
        shared_attempt = model_attempt_identity()

        first = await ledger.reserve(
            limit=limits[0],
            session_id="session_1",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
            model_attempt_identity=shared_attempt,
        )
        second = await ledger.reserve(
            limit=limits[1],
            session_id="session_1",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
            model_attempt_identity=shared_attempt,
        )
        repeated_first = await ledger.reserve(
            limit=limits[0],
            session_id="session_2",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
            model_attempt_identity=model_attempt_identity(),
        )

        assert first.accepted is True
        assert second.accepted is True
        assert repeated_first.accepted is False
        assert first.record is not None
        assert second.record is not None
        assert first.record.budget_limit_id == limits[0].budget_limit_id
        assert second.record.budget_limit_id == limits[1].budget_limit_id

    asyncio.run(scenario())


def test_sqlite_ledger_reconstructs_exact_limit_and_separates_semantic_change(
    tmp_path,
) -> None:
    path = tmp_path / "budget-identities.sqlite"
    policy = BudgetPolicy(limits=(_limit(),))

    async def scenario() -> None:
        original = _resolve_policy(policy)[0]
        first_ledger = SQLiteBudgetLedger(path)
        try:
            accepted = await first_ledger.reserve(
                limit=original,
                session_id="session_1",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
                model_attempt_identity=model_attempt_identity(),
            )
        finally:
            await first_ledger.close()

        reconstructed = _resolve_policy(
            BudgetPolicy.model_validate(policy.model_dump(mode="json"))
        )[0]
        changed = _resolve_policy(BudgetPolicy(limits=(_limit(maximum="2", rate="2000000"),)))[0]
        second_ledger = SQLiteBudgetLedger(path)
        try:
            rejected = await second_ledger.reserve(
                limit=reconstructed,
                session_id="session_2",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
                model_attempt_identity=model_attempt_identity(),
            )
            independently_accepted = await second_ledger.reserve(
                limit=changed,
                session_id="session_3",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
                model_attempt_identity=model_attempt_identity(),
            )
        finally:
            await second_ledger.close()

        assert accepted.accepted is True
        assert reconstructed.budget_limit_id == original.budget_limit_id
        assert rejected.accepted is False
        assert changed.budget_limit_id != original.budget_limit_id
        assert independently_accepted.accepted is True

    asyncio.run(scenario())


def test_causal_profile_policy_is_stable_while_ledger_scopes_are_distinct() -> None:
    from cayu.budgets.base import request_budget_execution_profile_ids

    first = _limit().model_copy(update={"scope": "causal", "key": "trial-one"})
    second = first.model_copy(update={"key": "trial-two"})

    def profile(limit: BudgetLimit, key: str) -> tuple[str, ...]:
        return request_budget_execution_profile_ids(
            limits=(limit,),
            agent_name="assistant",
            causal_budget_id=key,
        )

    assert profile(first, "trial-one") == profile(second, "trial-two")
    resolved = [
        request_budget_limits_for_session(
            limits=(limit,),
            agent_name="assistant",
            causal_budget_id=key,
        )[0]
        for limit, key in ((first, "trial-one"), (second, "trial-two"))
    ]
    assert resolved[0].budget_limit_id != resolved[1].budget_limit_id
    assert resolved[0].key == "trial-one"
    assert resolved[1].key == "trial-two"
    with pytest.raises(ValueError, match="does not match session causal_budget_id"):
        profile(first, "trial-two")
    for update in (
        {"max_estimated_cost": Decimal("2")},
        {"pricing": _price_book(rate="2000000")},
        {"reservation": BudgetReservation(max_input_tokens=2, max_output_tokens=0)},
        {"scope": "agent", "key": "assistant"},
    ):
        assert profile(first.model_copy(update=update), "trial-one") != profile(first, "trial-one")
