"""Which price book a budget limit uses, as the limit's durable identity counts it.

A limit's identity keys its spend ledger and is part of a session's execution profile,
so it must change when the application changes the budget and stay when Cayu refreshes
the prices it bundles. The bundled book therefore stands in the identity as one fixed
edition, whatever prices the running release ships. An application's own prices stand
as they are, also where they extend or override the bundled ones.

The prices a step is charged at are never read from here: reservations and settlements
use the running book.
"""

from __future__ import annotations

import gzip
from functools import lru_cache
from importlib import resources

from cayu.budgets.pricing import ModelPrice, PriceBook, default_price_book, price_entry


@lru_cache(maxsize=1)
def _identity_edition() -> PriceBook:
    """The edition that stands for the bundled book. Replacing it moves every identity
    built on that book, so no price refresh touches it."""

    packaged = resources.files("cayu.data").joinpath("budget_identity_price_book.json.gz")
    return PriceBook.model_validate_json(gzip.decompress(packaged.read_bytes()))


def price_book_for_identity(book: PriceBook) -> PriceBook:
    """``book`` with the bundled prices in it replaced by the identity edition's.

    Only a book built in this process from ``default_price_book()``, with the
    application's own prices on top or not, holds bundled prices. What a book contains
    can't say so: a price an application pinned may equal the bundled one for now, and a
    saved copy of the bundled book is the application's. Any other book, and one edited
    in place since, is returned as it is.
    """

    if book._own_prices is None:
        return book
    bundled = default_price_book()
    own = book.prices[len(book.prices) - book._own_prices :]
    if (
        book.prices != (*_without(bundled, own), *own)
        or book.generated_at != bundled.generated_at
        or book.contextual_pricing_requirements != bundled.contextual_pricing_requirements
        or book.resource_mappings != bundled.resource_mappings
    ):
        return book
    edition = _identity_edition()
    version = book.price_book_version
    if version.startswith(bundled.price_book_version):
        version = edition.price_book_version + version.removeprefix(bundled.price_book_version)
    try:
        return PriceBook(
            price_book_version=version,
            generated_at=edition.generated_at,
            prices=(*_without(edition, own), *own),
            contextual_pricing_requirements=edition.contextual_pricing_requirements,
            resource_mappings=edition.resource_mappings,
        )
    except ValueError:
        # An own price that matches the same models as another entry of the edition.
        return book


def _without(book: PriceBook, overrides: tuple[ModelPrice, ...]) -> tuple[ModelPrice, ...]:
    replaced = {price_entry(price) for price in overrides}
    return tuple(price for price in book.prices if price_entry(price) not in replaced)
