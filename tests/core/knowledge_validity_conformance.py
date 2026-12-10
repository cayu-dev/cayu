"""Shared store contract for what knowledge rests on, until when, and confirmations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.records import (
    KNOWLEDGE_CHECKS_CONFIRMER,
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeChunk,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeStatus,
    current_knowledge_validity,
)
from cayu.knowledge.search import KnowledgeListQuery, KnowledgeQuery

_OBSERVED = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def _entry(entry_id: str, text: str, revision: int = 1, **fields) -> KnowledgeEntry:
    now = datetime.now(UTC)
    return KnowledgeEntry(
        id=entry_id, revision=revision, text=text, created_at=now, updated_at=now, **fields
    )


def _chunk(entry: KnowledgeEntry) -> KnowledgeChunk:
    return KnowledgeChunk(
        id=f"{entry.id}:r{entry.revision}:0",
        entry_id=entry.id,
        entry_revision=entry.revision,
        chunk_index=0,
        text=entry.text,
    )


def _code_basis() -> list[KnowledgeBasisItem]:
    commit = "3f2a9c1d"
    return [
        KnowledgeBasisItem(
            kind="repository",
            reference="github.com/example/app.git",
            fingerprint=commit,
            observed_at=_OBSERVED,
        ),
        KnowledgeBasisItem(
            kind="file",
            reference="src/billing/invoice.py",
            fingerprint=commit,
            observed_at=_OBSERVED,
        ),
        KnowledgeBasisItem(
            kind="symbol",
            reference="src/billing/invoice.py::finalize_invoice",
            fingerprint=commit,
            observed_at=_OBSERVED,
        ),
    ]


async def assert_knowledge_validity_conformance(store: KnowledgeStore) -> None:
    """Every store keeps a revision's basis and dates, and confirms without a revision."""

    # A code fact: the repository, commit, file and symbol it was checked against.
    confirmed = _OBSERVED + timedelta(minutes=5)
    code = _entry(
        "validity-code",
        "Invoices are finalized once, by finalize_invoice.",
        basis=_code_basis(),
        last_confirmed_at=confirmed,
    )
    await store.create_entry(code, [_chunk(code)])
    stored = await store.get_entry(code.id)
    assert stored is not None
    assert stored.basis == code.basis
    assert stored.last_confirmed_at == confirmed
    assert stored.valid_until is None
    bounded = await store.get_entry(code.id, max_bytes=100_000)
    assert bounded == stored

    # A rule that relies on reference rows and holds until an end date, already past:
    # the entry is still read, listed and found.
    ended = datetime.now(UTC) - timedelta(days=1)
    rule = _entry(
        "validity-rule",
        "Orders over 500 ship free on the standard plan.",
        basis=[
            {"kind": "reference_row", "reference": "plans/standard", "observed_at": _OBSERVED},
            {
                "kind": "reference_row",
                "reference": "shipping_rates/free_threshold",
                "fingerprint": "updated_at=2026-02-27T08:00:00Z",
                "observed_at": _OBSERVED,
            },
        ],
        valid_until=ended,
    )
    await store.create_entry(rule, [_chunk(rule)])
    listed = await store.list_entries(KnowledgeListQuery(limit=10))
    by_id = {item.entry.id: item.entry for item in listed.entries}
    assert by_id[rule.id].valid_until == ended
    assert by_id[rule.id].basis == rule.basis
    assert by_id[code.id].basis == code.basis
    found = await store.search(KnowledgeQuery(text="standard plan ship free", limit=5))
    assert [hit.entry.id for hit in found.hits] == [rule.id]
    assert found.hits[0].entry.valid_until == ended

    # An entry without a basis is used as before.
    plain = _entry("validity-plain", "Support answers within one business day.")
    await store.create_entry(plain, [_chunk(plain)])
    loaded_plain = await store.get_entry(plain.id)
    assert loaded_plain is not None
    assert loaded_plain.basis == [] and loaded_plain.valid_until is None
    assert not current_knowledge_validity(loaded_plain).recheckable
    assert await store.read_confirmation(plain.id) is None

    # Confirming needs the current revision, and refreshes only what the revision rests on.
    with pytest.raises(KnowledgeRevisionConflict):
        await store.confirm_entry(code.id, expected_revision=2)
    with pytest.raises(ValueError):
        await store.confirm_entry(
            code.id,
            expected_revision=1,
            basis=[KnowledgeBasisItem(kind="file", reference="README.md", observed_at=_OBSERVED)],
        )
    with pytest.raises(KeyError):
        await store.confirm_entry("validity-missing", expected_revision=1)
    assert await store.read_confirmation(code.id) is None

    later = _OBSERVED + timedelta(days=2)
    first = await store.confirm_entry(
        code.id,
        expected_revision=1,
        confirmed_at=later,
        basis=[
            KnowledgeBasisItem(
                kind="file",
                reference="src/billing/invoice.py",
                fingerprint="9b8e7a6f",
                observed_at=later,
            )
        ],
    )
    assert first.entry_revision == 1 and first.confirmed_at == later
    assert [item.fingerprint for item in first.basis] == ["3f2a9c1d", "9b8e7a6f", "3f2a9c1d"]
    assert await store.read_confirmation(code.id) == first

    # The revision itself is unchanged: no new revision, the written basis kept.
    after = await store.get_entry(code.id)
    assert after == stored

    # A second confirmation keeps the first one's refresh for the items it leaves alone.
    latest = later + timedelta(hours=1)
    second = await store.confirm_entry(
        code.id,
        expected_revision=1,
        confirmed_at=latest,
        basis=[
            KnowledgeBasisItem(
                kind="repository",
                reference="github.com/example/app.git",
                fingerprint="9b8e7a6f",
                observed_at=latest,
            )
        ],
    )
    assert [item.fingerprint for item in second.basis] == ["9b8e7a6f", "9b8e7a6f", "3f2a9c1d"]
    validity = current_knowledge_validity(after, await store.read_confirmation(code.id))
    assert validity.last_confirmed_at == latest
    assert validity.basis == second.basis and validity.recheckable

    # No time from the future: it would outrank every real recheck until it passed. A
    # confirmation with a future time or observation is refused, whoever asks, and so is
    # a revision written with one; `valid_until` is the one time that may be ahead.
    future = datetime.now(UTC) + timedelta(days=1)
    with pytest.raises(ValueError, match="future"):
        await store.confirm_entry(code.id, expected_revision=1, confirmed_at=future)
    with pytest.raises(ValueError, match="future"):
        await store.confirm_entry(
            code.id,
            expected_revision=1,
            basis=[
                KnowledgeBasisItem(
                    kind="file",
                    reference="src/billing/invoice.py",
                    fingerprint="planted",
                    observed_at=datetime(9999, 1, 1, tzinfo=UTC),
                )
            ],
        )
    assert await store.read_confirmation(code.id) == second
    planted = _entry(
        "validity-planted",
        "Refunds settle in five business days.",
        basis=[
            KnowledgeBasisItem(
                kind="api_record",
                reference="payments/refund-policy",
                fingerprint="planted",
                observed_at=future,
            )
        ],
    )
    with pytest.raises(ValueError, match="future"):
        await store.create_entry(planted, chunks=[_chunk(planted)])
    assert await store.get_entry(planted.id) is None

    # A late or racing confirmation never moves anything back: its older time and older
    # observations are ignored, and a newer observation it carries still counts.
    late = await store.confirm_entry(
        code.id,
        expected_revision=1,
        confirmed_at=later,
        basis=[
            KnowledgeBasisItem(
                kind="repository",
                reference="github.com/example/app.git",
                fingerprint="0000000",
                observed_at=later,
            ),
            KnowledgeBasisItem(
                kind="symbol",
                reference="src/billing/invoice.py::finalize_invoice",
                fingerprint="5e4d3c2b",
                observed_at=latest + timedelta(minutes=1),
            ),
        ],
    )
    assert late.confirmed_at == latest
    assert [item.fingerprint for item in late.basis] == ["9b8e7a6f", "9b8e7a6f", "5e4d3c2b"]
    assert await store.read_confirmation(code.id) == late

    # The store's clock dates a confirmation that names no time.
    dated = await store.confirm_entry(rule.id, expected_revision=1)
    assert dated.basis == rule.basis
    assert abs(dated.confirmed_at - datetime.now(UTC)) < timedelta(minutes=5)

    # A new revision starts unconfirmed; the old one keeps its confirmation.
    revised = stored.model_copy(
        update={
            "revision": 2,
            "text": code.text + " Drafts are never finalized.",
            "basis": [],
            "last_confirmed_at": None,
            "updated_at": datetime.now(UTC),
        }
    )
    await store.append_entry_revision(revised, [_chunk(revised)], expected_revision=1)
    assert await store.read_confirmation(code.id) is None
    assert await store.read_confirmation(code.id, revision=1) == late
    current = await store.get_entry(code.id)
    assert current is not None and current.basis == []

    # Archived knowledge isn't confirmed.
    await store.transition_entry_status(
        plain.id,
        expected_revision=1,
        from_status=KnowledgeStatus.ACTIVE,
        to_status=KnowledgeStatus.ARCHIVED,
    )
    with pytest.raises(ValueError):
        await store.confirm_entry(plain.id, expected_revision=2)

    # Erasing an entry erases its confirmations.
    await store.delete_entry(rule.id, expected_revision=1, hard=True)
    assert await store.read_confirmation(rule.id) is None
    assert await store.get_entry(rule.id) is None


async def assert_knowledge_confirmer_conformance(store: KnowledgeStore) -> None:
    """Every store records who or what made a confirmation, and a caller may name no one."""

    entry = _entry("confirmer-code", "Refunds settle in five business days.", basis=_code_basis())
    await store.create_entry(entry, [_chunk(entry)])

    # A caller that names no one is recorded as such.
    unnamed = await store.confirm_entry(entry.id, expected_revision=1, confirmed_at=_OBSERVED)
    assert unnamed.confirmed_by is None
    assert await store.read_confirmation(entry.id) == unnamed

    # A person, then the checks: the latest confirmation says who made it.
    person = KnowledgeConfirmer(type=KnowledgeActorType.USER, identity="local:reviewer")
    first = await store.confirm_entry(
        entry.id,
        expected_revision=1,
        confirmed_at=_OBSERVED + timedelta(hours=1),
        confirmed_by=person,
    )
    assert first.confirmed_by == person
    assert await store.read_confirmation(entry.id) == first
    checks = KnowledgeConfirmer(
        type=KnowledgeActorType.SYSTEM,
        identity=KNOWLEDGE_CHECKS_CONFIRMER,
        checks=["catalog-rows", "cayu.valid-until"],
    )
    second = await store.confirm_entry(
        entry.id,
        expected_revision=1,
        confirmed_at=_OBSERVED + timedelta(hours=2),
        confirmed_by=checks,
    )
    assert (await store.read_confirmation(entry.id)) == second
    assert second.confirmed_by == checks

    # A late confirmation keeps the newer time, and with it who made that one.
    late = await store.confirm_entry(
        entry.id,
        expected_revision=1,
        confirmed_at=_OBSERVED + timedelta(minutes=30),
        confirmed_by=person,
    )
    assert late.confirmed_at == second.confirmed_at and late.confirmed_by == checks
    assert await store.read_confirmation(entry.id) == late

    # The confirmer is read with the time it belongs to.
    stored = await store.get_entry(entry.id)
    assert stored is not None
    validity = current_knowledge_validity(stored, await store.read_confirmation(entry.id))
    assert validity.last_confirmed_by == checks

    # The next confirmation that names no one replaces who was named before.
    again = await store.confirm_entry(entry.id, expected_revision=1)
    assert again.confirmed_by is None
    assert (await store.read_confirmation(entry.id)) == again
    with pytest.raises(TypeError):
        await store.confirm_entry(
            entry.id,
            expected_revision=1,
            confirmed_by="local:reviewer",  # type: ignore[arg-type]
        )

    # Over a newer time written with the revision, the confirmation names no one.
    written = _entry(
        "confirmer-written",
        "Exchanges are free within 14 days.",
        basis=_code_basis(),
        last_confirmed_at=_OBSERVED + timedelta(days=1),
    )
    await store.create_entry(written, [_chunk(written)])
    older = await store.confirm_entry(
        written.id, expected_revision=1, confirmed_at=_OBSERVED, confirmed_by=person
    )
    assert current_knowledge_validity(written, older).last_confirmed_by is None


async def assert_knowledge_renewal_conformance(store: KnowledgeStore) -> None:
    """Every store keeps, per check, when it last found a revision still correct on its
    own, apart from confirmations: merged newest-first, never a confirmation, never
    serialized."""

    entry = _entry("renewal-code", "Refunds settle in five business days.", basis=_code_basis())
    await store.create_entry(entry, [_chunk(entry)])
    assert await store.read_check_renewals(entry.id) == {}

    # Renewals alone make no confirmation and set no confirmation time.
    first = await store.record_check_renewals(
        entry.id,
        expected_revision=1,
        renewed={"window-check": _OBSERVED + timedelta(hours=1)},
    )
    assert first == {"window-check": _OBSERVED + timedelta(hours=1)}
    assert await store.read_confirmation(entry.id) is None
    stored = await store.get_entry(entry.id)
    assert stored is not None
    assert current_knowledge_validity(stored).last_confirmed_at is None

    # They merge by check, the later time winning; an earlier one never moves it back.
    second = await store.record_check_renewals(
        entry.id,
        expected_revision=1,
        renewed={
            "window-check": _OBSERVED + timedelta(minutes=30),
            "recheck": _OBSERVED + timedelta(hours=2),
        },
    )
    expected = {
        "window-check": _OBSERVED + timedelta(hours=1),
        "recheck": _OBSERVED + timedelta(hours=2),
    }
    assert second == expected
    assert await store.read_check_renewals(entry.id) == expected
    assert await store.read_check_renewals(entry.id, revision=1) == expected

    # A real confirmation leaves them as they are, and they never serialize.
    confirmation = await store.confirm_entry(
        entry.id, expected_revision=1, confirmed_at=_OBSERVED + timedelta(minutes=90)
    )
    assert confirmation.confirmed_at == _OBSERVED + timedelta(minutes=90)
    assert await store.read_check_renewals(entry.id) == expected
    validity = current_knowledge_validity(stored, confirmation, expected)
    assert validity.renewed == expected
    assert "renewed" not in validity.model_dump(mode="json")

    # A wrong revision and a future renewal are refused, as for a confirmation.
    with pytest.raises(KnowledgeRevisionConflict):
        await store.record_check_renewals(
            entry.id, expected_revision=2, renewed={"recheck": _OBSERVED}
        )
    with pytest.raises(ValueError, match="renewed"):
        await store.record_check_renewals(
            entry.id,
            expected_revision=1,
            renewed={"recheck": datetime.now(UTC) + timedelta(days=1)},
        )
