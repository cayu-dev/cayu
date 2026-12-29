"""A notice's role, agent, link and fields: validated, stored beside the record, listed by role."""

from __future__ import annotations

import json
import random
import string
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from tests.core.test_notice_text_audience import backend  # noqa: F401 - the three stores

from cayu import CayuApp
from cayu.notices import (
    NOTICE_KEY_MAX_BYTES,
    NOTICE_RECORD_MAX_BYTES,
    NOTICE_ROLE_MAX_BYTES,
    InMemoryNoticeStore,
    Notice,
    NoticeAmount,
    sort_notices,
)
from cayu.storage._notice_schema import NOTICE_DETAILS_REVISION, NOTICE_REVISION
from cayu.storage.migrations import revision
from cayu.vaults.redaction import SecretRedactor

pytestmark = pytest.mark.anyio

FIELDS = {
    "claimed": NoticeAmount(Decimal("1250.10"), "USD"),
    "due": date(2030, 1, 5),
    "days": 3,
    "vessel": "Example",
}


def _values(notice: Notice) -> list[tuple]:
    return [(field.name, field.type, field.value, field.currency) for field in notice.fields]


async def test_details_are_kept_replaced_and_cleared(backend) -> None:  # noqa: F811
    store = backend.open()
    try:
        raised = await store.raise_notice(
            "claim", "Ready", role="analyst", agent="claims", link="/claims/1", fields=FIELDS
        )
        assert _values(raised) == [
            ("claimed", "amount", "1250.10", "USD"),
            ("due", "date", "2030-01-05", None),
            ("days", "number", "3", None),
            ("vessel", "text", "Example", None),
        ]
        assert await store.get_notice("claim") == raised
        assert (raised.role, raised.agent, raised.link) == ("analyst", "claims", "/claims/1")
        # The record itself stays readable by a release that forbids unknown keys.
        assert not {"role", "agent", "link", "fields"} & set(json.loads(raised.model_dump_json()))
        # The same raise again changes nothing; an answer keeps the details.
        assert (
            await store.raise_notice(
                "claim", "Ready", role="analyst", agent="claims", link="/claims/1", fields=FIELDS
            )
            == raised
        )
        acknowledged = await store.acknowledge_notice("claim", 1, by="person")
        assert (acknowledged.role, acknowledged.fields) == ("analyst", raised.fields)
        # Raised with others, they are replaced and the acknowledgement stands.
        moved = await store.raise_notice("claim", "Ready", role="trader")
        assert (moved.role, moved.link, moved.fields) == ("trader", None, ())
        assert (moved.status, moved.acknowledged_by) == ("acknowledged", "person")
        listed = await store.list_notices(role="trader", statuses=["acknowledged"], limit=5)
        assert listed == [moved]
        cleared = await store.raise_notice("claim", "Ready")
        assert cleared.role is None and await store.get_notice("claim") == cleared
    finally:
        await store.close()


async def test_a_role_lists_only_its_notices_a_page_at_a_time(backend) -> None:  # noqa: F811
    store = backend.open()
    try:
        for n in range(12):
            role = [None, "analyst", "trader", "analyst-two"][n % 4]
            await store.raise_notice(f"k{n:02d}", "Title", role=role)
        await store.resolve_notice("k05")
        seen, after = [], None
        while page := await store.list_notices(role="analyst", limit=1, after=after):
            seen.append(page[0].key)
            after = page[0].key
        assert seen == ["k01", "k09"]
        assert await store.list_notices(role="nobody", limit=5) == []
        assert len(await store.list_notices(limit=50)) == 11
    finally:
        await store.close()


async def test_an_older_release_leaves_the_details_until_a_newer_one_raises_again(
    backend,  # noqa: F811
) -> None:
    if backend.name == "memory":
        pytest.skip("One process.")
    store = backend.open()
    try:
        raised = await store.raise_notice("k", "First", role="analyst", fields={"n": 1})
        # What a release without the two columns writes when it raises the notice again.
        record = raised.model_copy(update={"title": "Second"}).model_dump_json()
        await backend.execute(
            "UPDATE cayu_notices SET notice_json = '" + record + "' WHERE notice_key = 'k'"
        )
        [read] = await store.list_notices(role="analyst", limit=5)
        assert (read.title, read.role, read.fields) == ("Second", "analyst", raised.fields)
        again = await store.raise_notice("k", "Third", role="trader")
        assert (again.role, again.fields) == ("trader", ())
        assert await store.list_notices(role="analyst", limit=5) == []
        # Details from a release after this one never hide the notice.
        for stored in ('{"role":"trader","later":1}', "[]", "{"):
            await backend.execute("UPDATE cayu_notices SET details_json = '" + stored + "'")
            [read] = await store.list_notices(limit=5)
            assert read.title == "Third" and not hasattr(read, "later")
        # Nor does a kind of field it can't read take the others along, and settling the
        # notice leaves what is stored as it is.
        stored = (
            '{"role":"trader","fields":[{"name":"at","type":"later","value":"x"},'
            '{"name":"n","type":"number","value":"1"}]}'
        )
        await backend.execute("UPDATE cayu_notices SET details_json = '" + stored + "'")
        acknowledged = await store.acknowledge_notice("k", 1)
        assert acknowledged.role == "trader"
        assert [field.name for field in acknowledged.fields] == ["n"]
        await store.resolve_notice("k")
        kept = "SELECT role, details_json FROM cayu_notices"
        assert [tuple(row) for row in await backend.execute(kept)] == [("trader", stored)]
        # Raised again after that, it holds what the raise gave.
        await store.raise_notice("k", "Fourth")
        assert [tuple(row) for row in await backend.execute(kept)] == [(None, None)]
    finally:
        await store.close()


async def test_a_store_that_does_not_keep_details_refuses_them() -> None:
    class Silent(InMemoryNoticeStore):
        keeps_details = False

    store = Silent()
    assert (await store.raise_notice("k", "T")).role is None
    for details in ({"role": "r"}, {"agent": "a"}, {"link": "/"}, {"fields": {"n": 0}}):
        with pytest.raises(NotImplementedError, match="keeps_details"):
            await store.raise_notice("k", "T", **details)


async def test_the_role_index_serves_the_list_and_holds_the_longest_names(
    backend,  # noqa: F811
) -> None:
    if backend.name == "memory":
        pytest.skip("No index.")
    letters = random.Random(6)
    key, role = (
        "".join(letters.choices(string.ascii_letters + string.digits, k=size))
        for size in (NOTICE_KEY_MAX_BYTES, NOTICE_ROLE_MAX_BYTES)
    )
    store = backend.open()
    try:
        await store.raise_notice(key, "Title", role=role)
        await store.acknowledge_notice(key, 1)
        listed = await store.list_notices(role=role, statuses=["acknowledged"], limit=1)
        assert [notice.key for notice in listed] == [key]
        for n in range(300):
            await store.raise_notice(f"k{n}", "Title", role="analyst" if n == 7 else None)
        query = (
            "SELECT notice_json FROM cayu_notices WHERE role = 'analyst' AND status = 'open' "
            "AND notice_key > '' ORDER BY notice_key LIMIT 5"
        )
        explain = "EXPLAIN QUERY PLAN " if backend.name == "sqlite" else "EXPLAIN "
        plan = str(await backend.execute(explain + query))
        assert "cayu_notices_role" in plan and "SCAN cayu_notices" not in plan, plan
    finally:
        await store.close()


@pytest.mark.parametrize(
    "link",
    ["https://app.example/claims/1?a=1#top", "https://[::1]:8443/x", "/claims/1", "/", "/a%20b"],
)
async def test_a_safe_link_is_kept(link: str) -> None:
    assert (await InMemoryNoticeStore().raise_notice("k", "T", link=link)).link == link


@pytest.mark.parametrize(
    "link",
    [
        "javascript:alert(1)",
        "JaVaScRiPt:alert(1)",
        "data:text/html,x",
        "http://app.example/",
        "HTTPS://app.example/",
        "//other.example/x",
        "/\\other.example/x",
        "https://bank.example@other.example/",
        "https://app.example\\@other.example/",
        "https:/other.example",
        "https:///x",
        "https://",
        "/a b",
        "/a\nb",
        "/a\u202eb",
        "https://\u0430pp.example/",
        "/%zz",
        "claims/1",
        " /claims",
        "",
    ],
)
async def test_any_other_link_is_refused(link: str) -> None:
    with pytest.raises(ValueError):
        await InMemoryNoticeStore().raise_notice("k", "T", link=link)


@pytest.mark.parametrize(
    "value",
    [1.5, True, None, datetime(2030, 1, 5, tzinfo=UTC), NoticeAmount(1.5, "USD"), ["x"]],  # ty: ignore[invalid-argument-type]
)
async def test_a_value_that_is_not_exact_or_typed_is_refused(value) -> None:
    with pytest.raises(TypeError):
        await InMemoryNoticeStore().raise_notice("k", "T", fields={"amount": value})


@pytest.mark.parametrize(
    "value",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal(f"1E+{NOTICE_RECORD_MAX_BYTES}"),
        "",
        NoticeAmount(1, "usd"),
    ],
)
async def test_a_value_that_cannot_be_shown_is_refused(value) -> None:
    with pytest.raises(ValueError):
        await InMemoryNoticeStore().raise_notice("k", "T", fields={"amount": value})


async def test_details_are_never_cut_and_the_text_makes_room() -> None:
    store = InMemoryNoticeStore()
    note = "n" * 1000
    raised = await store.raise_notice(
        "k", "T", text="x" * NOTICE_RECORD_MAX_BYTES, fields={"note": note}
    )
    assert raised.fields[0].value == note
    assert raised.text is not None and raised.text.endswith("record limit.]")
    with pytest.raises(ValueError, match="never cut"):
        await store.raise_notice("k2", "T", fields={"note": "x" * NOTICE_RECORD_MAX_BYTES})


async def test_a_list_sorts_by_a_field_some_notices_lack() -> None:
    store = InMemoryNoticeStore()
    for key, value in {
        "a": "later",
        "b": NoticeAmount(Decimal("100"), "USD"),
        "c": None,
        "d": NoticeAmount(Decimal("9.5"), "USD"),
        "e": NoticeAmount(5, "EUR"),
        "f": 2,
        "g": date(2030, 1, 5),
        "h": NoticeAmount(Decimal("100.00"), "USD"),
    }.items():
        await store.raise_notice(key, "T", fields=None if value is None else {"x": value})
    notices = await store.list_notices(limit=50)
    assert "".join(n.key for n in sort_notices(notices, "x")) == "edbhfgac"
    assert "".join(n.key for n in sort_notices(notices, "x", descending=True)) == "ebhdfgac"


async def test_secrets_are_redacted_from_text_and_refused_elsewhere() -> None:
    secret = "fake-test-secret-" + "0" * 30
    app = CayuApp(
        enable_logging=False,
        notice_store=InMemoryNoticeStore(),
        secret_redactor=SecretRedactor(secret),
    )
    try:
        raised = await app.raise_notice("k", "T", fields={"note": f"uses {secret}"})
        assert secret not in raised.fields[0].value
        for details in (
            {"role": secret},
            {"agent": secret},
            {"link": f"/x?t={secret}"},
            {"fields": {secret: 1}},
            {"fields": {secret: 1.5}},
            {"fields": {secret: Decimal("NaN")}},
        ):
            with pytest.raises(ValueError, match="holds a configured secret") as refused:
                await app.raise_notice("k", "T", **details)
            assert secret not in str(refused.value)
    finally:
        await app.aclose()


async def test_an_overriding_store_is_called_as_before_without_details() -> None:
    class Older(InMemoryNoticeStore):
        async def raise_notice(  # ty: ignore[invalid-method-override]
            self, key, title, *, text, severity, reopen, text_audience
        ):
            return await super().raise_notice(key, title, text=text)

    app = CayuApp(enable_logging=False, notice_store=Older())
    try:
        assert (await app.raise_notice("k", "T")).title == "T"
        # One that can't take a role or reopen_if_changed says so; neither is dropped.
        with pytest.raises(TypeError, match="role"):
            await app.raise_notice("k", "T", role="analyst")
        with pytest.raises(TypeError, match="reopen_if_changed"):
            await app.raise_notice("k", "T", reopen_if_changed=True)
    finally:
        await app.aclose()


def test_the_revision_adds_to_the_notices_and_keeps_their_floor() -> None:
    added = revision(NOTICE_DETAILS_REVISION)
    assert added.kind == "additive"
    assert added.compatible_from == revision(NOTICE_REVISION).compatible_from
