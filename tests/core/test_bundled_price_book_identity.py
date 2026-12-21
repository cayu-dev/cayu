"""Refreshing the prices Cayu bundles neither strands sessions nor resets a budget."""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest
from tests.core._execution_unit_fixtures import model_attempt_identity

import cayu.budgets._price_book_identity as price_book_identity
import cayu.budgets.base as budget_base
import cayu.budgets.pricing as budget_pricing
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.budgets import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    ModelPrice,
    PriceBook,
    copy_price_book,
    default_price_book,
    dump_price_book,
    load_price_book,
)
from cayu.budgets.base import _effective_budget_limits
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import ResumeRequest, RunRequest
from cayu.storage import SQLiteSessionStore
from cayu.storage.budget_ledger import SQLiteBudgetLedger

_MODEL = "claude-fable-5-1"


def _own(price: str = "1", model: str = "private-model") -> ModelPrice:
    return ModelPrice.fixed(
        provider_name="anthropic",
        model=model,
        match="exact",
        input_per_million=Decimal(price),
        output_per_million=Decimal(price),
    )


def _refreshed(price: str = "77", last: str = "3") -> PriceBook:
    """What a later Cayu release bundles: a new price, a new model and a new date."""

    book = default_price_book()
    shipped = PriceBook(
        price_book_version="2099-01-01",
        generated_at="2099-01-01",
        prices=(
            *(_own(price, _MODEL) if item.model == _MODEL else item for item in book.prices),
            _own(last, "model-of-2099"),
        ),
        contextual_pricing_requirements=book.contextual_pricing_requirements,
        resource_mappings=book.resource_mappings,
    )
    shipped._own_prices = 0
    return shipped


def _ship(monkeypatch, book: PriceBook) -> None:
    for module in (budget_pricing, budget_base, price_book_identity):
        monkeypatch.setattr(module, "default_price_book", lambda: book)


def _policy_id(limit: BudgetLimit, namespace: str = "app_policy") -> str:
    [effective] = _effective_budget_limits((limit,), identity_namespace=namespace)
    return effective.budget_limit_id


def _limit(pricing: PriceBook | None = None, **changes) -> BudgetLimit:
    return BudgetLimit.usd("5", scope="app", pricing=pricing, **changes)


def test_the_edition_that_stands_for_the_bundled_book_never_changes() -> None:
    # The identity release 0.29.0 gave this limit. A refresh of the bundled prices
    # must not touch the packaged edition; a failure here moves every app's budgets.
    assert (
        _policy_id(_limit())
        == "blim_175191f117788cb8ab86556d0d3545281a22d67c82fae3482a997ce449fd66b5"
    )


def _bundled() -> PriceBook:
    return budget_pricing.default_price_book()


def test_the_edition_gives_the_identities_a_full_digest_gave() -> None:
    """Sessions and reservations of releases that shipped this edition carry over, and a
    rollback to one of them finds what was reserved since."""

    edition = price_book_identity._identity_edition().model_copy()
    edition._own_prices = 0
    for book in (
        edition,
        edition.with_prices(_own()),
        edition.with_prices(_own("9", _MODEL)),
        edition.with_prices(edition.prices[5], edition.prices[-1]),
    ):
        full, named = (
            budget_base._computed_budget_limit_definition_digest(
                _limit(book), bundled_by_name=by_name
            )[0]
            for by_name in (False, True)
        )
        assert named == full


@pytest.mark.parametrize(
    "build",
    [
        lambda saved: None,
        lambda saved: _bundled().with_prices(_own()),
        lambda saved: _bundled().with_prices(_own("9", _MODEL)),
        lambda saved: _bundled().with_prices(_own("9", _MODEL), _own()).with_prices(_own("8")),
        lambda saved: _bundled().with_prices(
            _own("9", _MODEL).model_copy(update={"provider_name": "Anthropic"})
        ),
        lambda saved: _bundled().with_prices(_own(), price_book_version="mine"),
        lambda saved: _bundled().with_fallback(PriceBook(prices=(_own(),))),
        # A price pinned while it equals the bundled one, also where it already is last.
        lambda saved: _bundled().with_prices(saved.prices[5]),
        lambda saved: _bundled().with_prices(saved.prices[-1]),
        lambda saved: copy_price_book(_bundled().with_prices(saved.prices[-1])),
    ],
    ids=[
        "bundled",
        "extended",
        "overridden",
        "twice",
        "other-spelling",
        "own-version",
        "fallback",
        "pinned",
        "pinned-last",
        "copied",
    ],
)
def test_refreshes_keep_the_identity_of_a_limit_on_the_bundled_book(monkeypatch, build) -> None:
    saved = _refreshed("76", last="5")
    ids = []
    for book in (saved, _refreshed("77", last="6"), _refreshed("78", last="7")):
        _ship(monkeypatch, book)
        ids.append(_policy_id(_limit(build(saved))))
    assert len(set(ids)) == 1


def test_a_saved_book_is_the_applications_own(monkeypatch, tmp_path) -> None:
    path = tmp_path / "prices.json"
    ids = []
    for price in ("76", "77"):
        _ship(monkeypatch, _refreshed(price))
        if price == "76":
            path.write_text(dump_price_book(_bundled()))
            # Where a book came from is no part of its value, only of what it counts as.
            same = PriceBook.model_validate(_bundled().model_dump())
            assert same == _bundled()
            assert _policy_id(_limit(same)) != _policy_id(_limit())
        ids.append(_policy_id(_limit(load_price_book(path))))
    assert len(set(ids)) == 1


def test_the_applications_own_prices_still_count_as_a_change(monkeypatch) -> None:
    bundled = default_price_book()
    ids = {
        _policy_id(_limit(book))
        for book in (
            bundled,
            bundled.with_prices(_own("1")),
            bundled.with_prices(_own("2")),
            bundled.with_prices(_own("2", _MODEL)),
            PriceBook(prices=(_own("1"),)),
            PriceBook(prices=(_own("2"),)),
            # The bundled book with a price edited in place, or one left out.
            bundled.model_copy(update={"prices": bundled.prices[1:]}),
            bundled.model_copy(update={"generated_at": "edited"}),
        )
    }
    assert len(ids) == 8
    assert _policy_id(_limit(allow_unpriced=True)) not in ids


def test_a_requests_limit_keeps_the_exact_book_its_run_recorded(monkeypatch) -> None:
    limit = BudgetLimit.usd("5")
    before = _policy_id(limit, "request")
    _ship(monkeypatch, _refreshed())
    assert _policy_id(limit, "request") == before
    assert _policy_id(BudgetLimit.usd("5", pricing=_refreshed()), "request") != before


class _Provider(ScriptedModelProvider):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:bundled-price-refresh", behavior_version="1", implementation_version="1"
        )


def _app(store, pricing: PriceBook | None = None) -> CayuApp:
    app = CayuApp(
        session_store=store,
        budget_policy=BudgetPolicy(limits=(_limit(pricing, allow_unpriced=True),)),
        enable_logging=False,
    )
    app.register_provider(
        _Provider(
            response_factory=lambda _request: [
                ModelStreamEvent.text_delta("Hello."),
                ModelStreamEvent.completed(),
            ],
            name="fake",
        ),
        default=True,
    )
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    return app


def _store(kind: str, tmp_path, request):
    if kind == "memory":
        return InMemorySessionStore()
    if kind == "sqlite":
        return SQLiteSessionStore(tmp_path / "sessions.sqlite")
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.postgres import PostgresSessionStore

    return PostgresSessionStore(
        request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
    )


@pytest.mark.parametrize("store_kind", ["memory", "sqlite", "postgres"])
def test_a_session_resumes_after_the_bundled_prices_changed(
    monkeypatch, tmp_path, request, store_kind: str
) -> None:
    async def resume(app: CayuApp):
        return [
            event
            async for event in app.resume(
                ResumeRequest(session_id="budgeted", messages=[Message.text("user", "Again.")])
            )
        ]

    async def exercise() -> None:
        store = _store(store_kind, tmp_path, request)
        try:
            async for _ in _app(store).run(
                RunRequest(
                    agent_name="assistant",
                    session_id="budgeted",
                    messages=[Message.text("user", "Hi.")],
                )
            ):
                pass
            _ship(monkeypatch, _refreshed())
            events = await resume(_app(store))
            assert events[-1].type == EventType.SESSION_COMPLETED

            own = _refreshed().with_prices(_own())
            with pytest.raises(ExecutionProfileMismatchError) as changed:
                await resume(_app(store, own))
            assert [item.value for item in changed.value.changed_component_classes] == [
                "application_budget_policy"
            ]
        finally:
            if not isinstance(store, InMemorySessionStore):
                await store.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("store_kind", ["sqlite", "postgres"])
def test_a_refresh_keeps_counting_what_is_already_reserved(
    monkeypatch, tmp_path, request, store_kind: str
) -> None:
    async def reserve(ledger, session_id: str):
        return await ledger.reserve(
            limit=BudgetLimit.usd(
                "100",
                scope="app",
                reservation=BudgetReservation(max_input_tokens=1_000_000, max_output_tokens=0),
            ),
            session_id=session_id,
            agent_name="assistant",
            provider_name="anthropic",
            model=_MODEL,
            model_attempt_identity=model_attempt_identity(),
        )

    async def exercise() -> None:
        if store_kind == "sqlite":
            ledger = SQLiteBudgetLedger(tmp_path / "budgets.sqlite")
        else:
            from cayu.storage import PostgresBudgetLedger
            from cayu.storage.migrations import SchemaMode

            ledger = PostgresBudgetLedger(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            )
        try:
            first = await reserve(ledger, "before")
            assert first.accepted and first.record is not None
            # At 77 a step, one more fits and a second doesn't, unless the first is lost.
            _ship(monkeypatch, _refreshed())
            second = await reserve(ledger, "after")
            assert second.accepted and second.record is not None
            assert second.record.budget_limit_id == first.record.budget_limit_id
            assert second.record.reserved_amount == Decimal("77")
            assert first.record.reserved_amount != Decimal("77")
            assert not (await reserve(ledger, "over")).accepted
        finally:
            await ledger.close()

    asyncio.run(exercise())
