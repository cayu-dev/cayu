"""A notice that asks a question: each state against each change, on the three stores."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import BaseModel, ConfigDict
from tests.core.test_notice_text_audience import backend  # noqa: F401 - the three stores
from tests.core.test_notices import _receiver
from tests.core.test_sleep_until import _StableScriptedProvider, _tool_results
from tests.core.test_sleep_until_children import _sleep, _text

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.human_attention_handoff import MAX_OBSERVATIONS, HumanAttentionHandoff
from cayu.notices import (
    NOTICE_RECORD_MAX_BYTES,
    InMemoryNoticeStore,
    Notice,
    NoticeConflict,
    NoticeQuestion,
    NoticeStore,
)
from cayu.sessions._inbox_item_ids import inbox_notice_item_id
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.tasks import InMemoryTaskStore, run_task_worker_until_idle
from cayu.tools import SleepUntilTool
from cayu.vaults.redaction import SecretRedactor

pytestmark = pytest.mark.anyio

START = datetime(2030, 1, 5, 12, tzinfo=UTC)
DEADLINE = START + timedelta(hours=1)
ASK = NoticeQuestion(choices=("Raise", "Stop"), answer_by=DEADLINE)
STATES = ("open", "expired", "answered", "withdrawn", "acknowledged")


class _Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr("cayu.notices._now", clock)
    return clock


async def _ask(store, *, text: str | None = "Spent 90 of 100.", **options) -> Notice:
    options.setdefault("question", ASK)
    return await store.raise_notice("limit", "Raise the limit?", text=text, **options)


async def _older_release_acknowledges(backend, store, notice: Notice) -> None:  # noqa: F811
    """What a release without questions writes: the record and its status, nothing beside."""

    acknowledged = notice.model_copy(update={"status": "acknowledged", "acknowledged_at": START})
    if backend.name == "memory":
        store._notices["limit"] = acknowledged
        return
    await backend.execute(
        "UPDATE cayu_notices SET notice_json = ?, status = 'acknowledged'",
        (acknowledged.model_dump_json(),),
    )


async def _in(state: str, backend, store, clock: _Clock) -> Notice:  # noqa: F811
    notice = await _ask(store)
    if state == "expired":
        clock.now = DEADLINE
    elif state == "answered":
        await store.answer_notice("limit", 1, "Raise", by="person")
    elif state == "withdrawn":
        await store.resolve_notice("limit", reason="The mission ended.")
    elif state == "acknowledged":
        await _older_release_acknowledges(backend, store, notice)
    notice = await store.get_notice("limit")
    assert notice is not None and notice.question_state == state
    return notice


async def test_an_answer_is_kept_with_who_gave_it_and_when(backend, clock) -> None:  # noqa: F811
    store = backend.open()
    try:
        asked = await _ask(store, role="analyst", fields={"spent": 90})
        assert (asked.question, asked.question_state, asked.answer) == (ASK, "open", None)
        clock.now += timedelta(minutes=5)
        answered = await store.answer_notice("limit", 1, "Raise", by="person")
        assert answered.question_state == "answered" and answered.answer is not None
        assert answered.answer.model_dump() == {"text": "Raise", "by": "person", "at": clock.now}
        assert await store.get_notice("limit") == answered
        assert await store.count_notices() == 0 and await store.list_notices(limit=5) == []
        # Resolving says the answer was used. It stays readable, with everything else.
        used = await store.resolve_notice("limit")
        assert used is not None and await store.get_notice("limit") == used
        assert (used.question_state, used.answer) == ("answered", answered.answer)
        assert (used.role, used.fields) == ("analyst", asked.fields)
    finally:
        await store.close()


@pytest.mark.parametrize(
    ("state", "same", "changed"),
    [
        ("open", "kept", "next"),
        ("expired", "kept", "next"),
        ("answered", "kept", "conflict"),
        ("withdrawn", "next", "next"),
        ("acknowledged", "next", "next"),
    ],
)
async def test_raising_a_question_again(backend, clock, state, same, changed) -> None:  # noqa: F811
    for what, options in (
        (same, {}),
        (changed, {"question": NoticeQuestion(choices=("Raise", "Wait"), answer_by=DEADLINE)}),
        (changed, {"text": "Spent 95 of 100."}),
        (changed, {"question": None}),
    ):
        clock.now = START
        store = backend.open()
        try:
            before = await _in(state, backend, store, clock)
            occurrence = before.occurrence
            if what == "conflict":
                with pytest.raises(NoticeConflict, match="answered") as refused:
                    await _ask(store, **options)
                assert refused.value.notice == before == await store.get_notice("limit")
                # The application may say that it is done with the answer.
                after = await _ask(store, reopen=occurrence, **options)
                assert (after.occurrence, after.answer, after.status) == (2, None, "open")
            else:
                after = await _ask(store, **options)
                if what == "kept":
                    assert after == before
                else:
                    assert (after.occurrence, after.answer) == (occurrence + 1, None)
                    assert after.status == "open"
        finally:
            await store.close()
        if backend.name == "memory":
            backend.memory = InMemoryNoticeStore()
        else:
            await backend.execute("DELETE FROM cayu_notices")


async def test_an_open_question_keeps_its_first_deadline_and_updates_who_it_is_for(
    backend,  # noqa: F811
    clock,
) -> None:
    store = backend.open()
    try:
        await _ask(store, role="analyst")
        clock.now += timedelta(minutes=5)
        later = NoticeQuestion(choices=ASK.choices, answer_by=clock.now + timedelta(hours=1))
        again = await _ask(store, question=later, role="trader", severity="error")
        assert (again.occurrence, again.question) == (1, ASK)
        assert (again.role, again.severity) == ("trader", "error")
        assert await store.get_notice("limit") == again
    finally:
        await store.close()


@pytest.mark.parametrize("state", ["answered", "expired"])
async def test_only_reopen_asks_the_same_question_again(backend, clock, state) -> None:  # noqa: F811
    store = backend.open()
    try:
        await _in(state, backend, store, clock)
        assert (await _ask(store, reopen=7)).occurrence == 1
        later = NoticeQuestion(choices=ASK.choices, answer_by=clock.now + timedelta(hours=1))
        again = await _ask(store, question=later, reopen=1)
        assert (again.occurrence, again.question_state, again.question) == (2, "open", later)
        # Callers that decided at once to ask again ask once.
        assert (await _ask(store, question=later, reopen=1)).occurrence == 2
    finally:
        await store.close()


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ("expired", "expired before it was answered"),
        ("answered", "already answered"),
        ("withdrawn", "withdrew this question. The mission ended."),
        ("acknowledged", "acknowledged without an answer"),
    ],
)
async def test_a_closed_question_refuses_an_answer_and_says_why(
    backend,  # noqa: F811
    clock,
    state,
    message,
) -> None:
    store = backend.open()
    try:
        before = await _in(state, backend, store, clock)
        with pytest.raises(NoticeConflict, match=message) as refused:
            await store.answer_notice("limit", 1, "Stop", by="other")
        assert refused.value.notice == before == await store.get_notice("limit")
        # Another occurrence, or none, is no longer open.
        for key, occurrence in (("limit", 2), ("never", 1)):
            with pytest.raises(NoticeConflict, match="no longer open"):
                await store.answer_notice(key, occurrence, "Stop")
    finally:
        await store.close()


async def test_the_same_answer_again_replays_and_choices_hold(backend, clock) -> None:  # noqa: F811
    store = backend.open()
    try:
        await _ask(store)
        for text in ("raise", "Wait"):
            with pytest.raises(ValueError, match="one of the question's choices"):
                await store.answer_notice("limit", 1, text)
        first = await store.answer_notice("limit", 1, "Raise", by="person")
        # Even after the deadline: it was given in time.
        clock.now = DEADLINE
        assert await store.answer_notice("limit", 1, "Raise", by="other") == first
        # Without choices any text answers; a notice that asks nothing takes none.
        await store.raise_notice("free", "Why?", question=NoticeQuestion())
        free = await store.answer_notice("free", 1, "Because.")
        assert free.answer is not None and free.answer.text == "Because."
        await store.raise_notice("plain", "Look")
        with pytest.raises(NoticeConflict, match="asks no question"):
            await store.answer_notice("plain", 1, "Yes")
    finally:
        await store.close()


@pytest.mark.parametrize("state", STATES)
async def test_seeing_a_question_is_no_answer(backend, clock, state) -> None:  # noqa: F811
    store = backend.open()
    try:
        before = await _in(state, backend, store, clock)
        if state == "acknowledged":
            assert await store.acknowledge_notice("limit", 1, by="person") == before
        else:
            message = "no longer open" if state == "withdrawn" else "takes an answer"
            with pytest.raises(NoticeConflict, match=message):
                await store.acknowledge_notice("limit", 1, by="person")
        assert await store.get_notice("limit") == before
    finally:
        await store.close()


@pytest.mark.parametrize("state", STATES)
async def test_resolving_keeps_what_came_of_the_question(backend, clock, state) -> None:  # noqa: F811
    store = backend.open()
    try:
        before = await _in(state, backend, store, clock)
        resolved = await store.resolve_notice("limit", reason="Done.")
        clock.now = DEADLINE + timedelta(days=1)
        # A question withdrawn in time stays withdrawn once its deadline passes.
        expected = "withdrawn" if state in ("open", "acknowledged") else state
        assert resolved is not None and resolved.question_state == expected
        assert resolved.answer == before.answer
        assert resolved.resolved_reason == (
            "The mission ended." if state == "withdrawn" else "Done."
        )
        assert await store.get_notice("limit") == resolved
    finally:
        await store.close()


async def test_two_answers_at_once_record_one(backend, clock) -> None:  # noqa: F811
    stores = [backend.open(), backend.open()]
    try:
        await _ask(stores[0])
        results = await asyncio.gather(
            stores[0].answer_notice("limit", 1, "Raise", by="first"),
            stores[1].answer_notice("limit", 1, "Stop", by="second"),
            return_exceptions=True,
        )
        [recorded] = [result for result in results if isinstance(result, Notice)]
        [refused] = [result for result in results if isinstance(result, NoticeConflict)]
        assert refused.notice == recorded == await stores[0].get_notice("limit")
    finally:
        for store in stores:
            await store.close()


async def test_an_answer_and_a_withdrawal_at_once_leave_one_truth(backend, clock) -> None:  # noqa: F811
    stores = [backend.open(), backend.open()]
    try:
        await _ask(stores[0])
        answer, withdrawn = await asyncio.gather(
            stores[0].answer_notice("limit", 1, "Raise"),
            stores[1].resolve_notice("limit"),
            return_exceptions=True,
        )
        assert isinstance(withdrawn, Notice)
        if isinstance(answer, NoticeConflict):
            assert withdrawn.question_state == "withdrawn"
        else:
            # The application learns of the answer from the notice it resolved.
            assert withdrawn.question_state == "answered"
    finally:
        for store in stores:
            await store.close()


async def test_the_deadline_itself_is_too_late(backend, clock) -> None:  # noqa: F811
    store = backend.open()
    try:
        await _ask(store)
        await store.raise_notice("open-ended", "Why?", question=NoticeQuestion())
        await store.raise_notice("plain", 'Holds "answer_by":x', fields={"n": '"answer_by":1'})
        clock.now = DEADLINE - timedelta(microseconds=1)
        assert await store.count_notices() == 3
        clock.now = DEADLINE
        assert await store.count_notices() == 2
        assert await store.count_notices(statuses=("open", "resolved")) == 2
        with pytest.raises(NoticeConflict, match="expired"):
            await store.answer_notice("limit", 1, "Raise")
        # An application still finds what went unanswered.
        listed = await store.list_notices(limit=5)
        assert [n.key for n in listed if n.question_state == "expired"] == ["limit"]
    finally:
        await store.close()


class _ReleasedNotice(BaseModel):
    """The stored record as Cayu 0.35.0 reads it: it forbids keys it doesn't know."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    occurrence: int
    status: str
    severity: str
    title: str
    text: str | None = None
    raised_at: datetime
    updated_at: datetime
    acknowledged_by: str | None = None
    acknowledged_reason: str | None = None
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None


@pytest.mark.parametrize("state", STATES)
async def test_the_previous_release_reads_every_row(backend, clock, state) -> None:  # noqa: F811
    store = backend.open()
    try:
        notice = await _in(state, backend, store, clock)
        record = notice.model_dump_json()
        if backend.name != "memory":
            [(record, status)] = await backend.execute(
                "SELECT notice_json, status FROM cayu_notices"
            )
            assert status in ("open", "acknowledged", "resolved")
        released = _ReleasedNotice.model_validate_json(record)
        assert released.status == notice.status
        assert (released.acknowledged_at is None) == (state not in ("answered", "acknowledged"))
    finally:
        await store.close()


async def test_an_answer_never_goes_with_words_an_older_release_wrote(
    backend,  # noqa: F811
    clock,
) -> None:
    if backend.name == "memory":
        pytest.skip("One process.")
    store = backend.open()
    try:
        answered = await _in("answered", backend, store, clock)
        write = "UPDATE cayu_notices SET notice_json = ?, status = ?"
        for change in (
            {"text": "Another question."},
            {"title": "Another?"},
            # Resolved and raised again with the same words: a new occurrence, never answered.
            {"occurrence": 2, "status": "open", "acknowledged_at": None, "acknowledged_by": None},
        ):
            rewritten = answered.model_copy(update=change)
            await backend.execute(write, (rewritten.model_dump_json(), rewritten.status))
            read = await store.get_notice("limit")
            assert read is not None and (read.question, read.answer) == (None, None)
        # Raised by this release again, it is asked anew.
        asked = await _ask(store)
        assert (asked.occurrence, asked.question_state) == (3, "open")
    finally:
        await store.close()


async def test_a_question_this_release_cannot_read_does_not_hide_the_notice(
    backend,  # noqa: F811
    clock,
    caplog,
) -> None:
    if backend.name == "memory":
        pytest.skip("One process.")
    store = backend.open()
    try:
        await _ask(store, role="analyst")
        [(stored,)] = await backend.execute("SELECT details_json FROM cayu_notices")
        details = json.loads(stored)
        for later in ({"kind": "later"}, {"choices": "x"}, {"answer": "no time"}):
            details["question"] = {**json.loads(stored)["question"], **later}
            await backend.execute(
                "UPDATE cayu_notices SET details_json = ?", (json.dumps(details),)
            )
            [read] = await store.list_notices(limit=5)
            assert (read.role, read.question) == ("analyst", None)
            assert "asks a question this release can't read" in caplog.text
        # Settling it as a plain notice leaves what is stored for the release that can.
        await store.acknowledge_notice("limit", 1)
        [(kept,)] = await backend.execute("SELECT details_json FROM cayu_notices")
        assert json.loads(kept) == details
    finally:
        await store.close()


async def test_settling_keeps_a_detail_this_release_cannot_read(backend, clock) -> None:  # noqa: F811
    if backend.name == "memory":
        pytest.skip("One process.")
    store = backend.open()
    try:
        await _ask(store, role="analyst")
        [(stored,)] = await backend.execute("SELECT details_json FROM cayu_notices")
        await backend.execute(
            "UPDATE cayu_notices SET details_json = ?",
            (json.dumps({**json.loads(stored), "later": [1]}),),
        )
        answered = await store.answer_notice("limit", 1, "Stop")
        assert await store.get_notice("limit") == answered
        [(kept,)] = await backend.execute("SELECT details_json FROM cayu_notices")
        assert json.loads(kept)["later"] == [1]
    finally:
        await store.close()


async def test_the_text_makes_room_for_an_answer_that_is_never_cut(clock) -> None:
    store = InMemoryNoticeStore()
    long = "x" * NOTICE_RECORD_MAX_BYTES
    asked = await _ask(store, text=long, question=NoticeQuestion())
    # The same question, though its text was cut to fit.
    assert await _ask(store, text=long, question=NoticeQuestion()) == asked
    answer = "y" * 1000
    answered = await store.answer_notice("limit", 1, answer)
    assert answered.answer is not None and answered.answer.text == answer
    assert (await _ask(store, text=long, question=NoticeQuestion())).answer == answered.answer
    await store.raise_notice("short", "Why?", question=NoticeQuestion())
    with pytest.raises(ValueError, match="never cut"):
        await store.answer_notice("short", 1, long)
    assert (await store.list_notices(limit=5))[0].question_state == "open"


@pytest.mark.parametrize(
    "options",
    [
        {"choices": ("Yes", "Yes")},
        {"choices": (" ",)},
        {"answer_by": datetime(2030, 1, 5)},
        {"later": 1},
    ],
)
def test_a_question_that_cannot_be_asked_is_refused(options) -> None:
    with pytest.raises(ValueError):
        NoticeQuestion(**options)


async def test_a_store_that_does_not_keep_questions_refuses_them() -> None:
    class Plain(InMemoryNoticeStore):
        keeps_details = False

    store = Plain()
    with pytest.raises(NotImplementedError, match="question"):
        await store.raise_notice("k", "T", question=NoticeQuestion())
    await store.raise_notice("k", "T")
    with pytest.raises(NotImplementedError, match="why"):
        await store.resolve_notice("k", reason="Done.")
    assert await store.count_notices() == 1


async def test_a_store_of_ones_own_counts_without_expired_questions(clock) -> None:
    class Paged(InMemoryNoticeStore):
        _open_with_deadline = NoticeStore._open_with_deadline

    store = Paged()
    for number in range(450):
        await store.raise_notice(f"k{number:03}", "Why?", question=ASK if number % 2 else None)
    clock.now = DEADLINE
    assert await store.count_notices() == 225


async def test_the_app_redacts_an_answer_and_refuses_a_secret_choice(clock) -> None:
    secret = "fake-test-secret-" + "0" * 30
    app = CayuApp(
        enable_logging=False,
        notice_store=InMemoryNoticeStore(),
        secret_redactor=SecretRedactor(secret),
    )
    try:
        with pytest.raises(ValueError, match="holds a configured secret") as refused:
            await app.raise_notice("k", "T", question=NoticeQuestion(choices=("No", secret)))
        assert secret not in str(refused.value)
        await app.raise_notice("k", "T", question=NoticeQuestion())
        answered = await app.answer_notice("k", 1, f"Use {secret}", by="person")
        assert answered.answer is not None and secret not in answered.answer.text
        resolved = await app.resolve_notice("k", reason=f"Used {secret}")
        assert resolved is not None and secret not in (resolved.resolved_reason or "")
    finally:
        await app.aclose()


async def test_an_expired_question_is_not_handed_over(clock) -> None:
    store = InMemoryNoticeStore()
    await _ask(store)
    await store.raise_notice("plain", "Look")
    app = CayuApp(enable_logging=False, notice_store=store)
    try:
        for now, keys in ((START, ["limit", "plain"]), (DEADLINE, ["plain"])):
            clock.now = now
            posted: list[dict] = []
            receiver = _receiver(posted, [], {"notices": True})
            handoff = HumanAttentionHandoff(receiver)
            handoff.bind(app)
            await handoff.reconcile_once()
            assert [n["key"] for body in posted for n in body["notices"]] == keys
    finally:
        await app.aclose()


async def test_a_receiver_that_takes_questions_gets_the_choices_and_the_deadline(clock) -> None:
    store = InMemoryNoticeStore()
    await _ask(store)
    await store.raise_notice("plain", "Look")
    app = CayuApp(enable_logging=False, notice_store=store)
    asked = {"choices": list(ASK.choices), "answer_by": DEADLINE.isoformat().replace("+00:00", "Z")}
    try:
        for state, sent in ({"notice_questions": True}, [asked, None]), ({}, ["-", "-"]):
            posted: list[dict] = []
            handoff = HumanAttentionHandoff(_receiver(posted, [], {"notices": True, **state}))
            handoff.bind(app)
            await handoff.reconcile_once()
            assert [n.get("question", "-") for body in posted for n in body["notices"]] == sent
        # An answer wakes the loop, and the next pass closes the item.
        posted.clear()
        await app.answer_notice("limit", 1, ASK.choices[0], by="person")
        await handoff.reconcile_once()
        assert [n["key"] for body in posted for n in body["notices"]] == ["plain"]
    finally:
        await app.aclose()


def _after_call(held: set[str], body: dict) -> set[str]:
    """What a receiver holds after one call, as docs/runtime-contracts.md has it."""

    listed = {notice["item_id"]: notice["key"] for notice in body["notices"]}
    if "after" not in body:
        return set(listed) if body["complete"] else held | set(listed)
    first, last = body["after"] or "", max(listed.values(), default="")

    def covered(item_id: str) -> bool:
        key = _key_of(item_id)
        return key > first and (body["complete"] or key <= last)

    return {item_id for item_id in held if not covered(item_id)} | set(listed)


def _key_of(item_id: str) -> str:
    ids = {inbox_notice_item_id(key, occurrence): key for key in _KEYS for occurrence in (1, 2)}
    return ids[item_id]


_KEYS = [f"job-{number:04}" for number in range(MAX_OBSERVATIONS + 2)]


@pytest.mark.parametrize("paged", [True, False])
@pytest.mark.parametrize("live", [MAX_OBSERVATIONS, MAX_OBSERVATIONS + 1])
@pytest.mark.parametrize("edge", [0, MAX_OBSERVATIONS - 1, MAX_OBSERVATIONS, None])
async def test_a_receiver_that_follows_the_protocol_holds_exactly_what_is_live(
    clock, paged, live, edge
) -> None:
    """``live`` notices and one question that expires at ``edge`` (last when ``None``)."""

    store = InMemoryNoticeStore()
    keys = _KEYS[: live + 1]
    expiring = keys[-1 if edge is None else edge]
    for key in keys:
        await store.raise_notice(key, "Go on?", question=ASK if key == expiring else None)
    app = CayuApp(enable_logging=False, notice_store=store)
    posted: list[dict] = []
    receiver = _receiver(posted, [], {"notices": True, "notice_pages": paged})
    held: set[str] = set()

    async def a_round() -> set[str]:
        nonlocal held
        posted.clear()
        handoff = HumanAttentionHandoff(receiver)
        handoff.bind(app)
        await handoff.reconcile_once()
        for body in posted:
            held = _after_call(held, body)
        waiting = [n for key in keys if (n := await store.get_notice(key)) and n.waits_on_person]
        return {inbox_notice_item_id(notice.key, notice.occurrence) for notice in waiting}

    try:
        now = await a_round()
        assert len(now) == live + 1
        assert held == now if paged else held < now
        clock.now = DEADLINE
        now = await a_round()
        assert len(now) == live
        if paged or live <= MAX_OBSERVATIONS:
            assert held == now
        else:
            # One call that can't hold them all is full and closes nothing.
            assert [(len(b["notices"]), b["complete"]) for b in posted] == [(200, False)]
        # Asked again, it is a new item, also when it stands at the edge of a page.
        later = NoticeQuestion(choices=ASK.choices, answer_by=DEADLINE + timedelta(hours=1))
        await store.raise_notice(expiring, "Go on?", question=later, reopen=1)
        now = await a_round()
        assert inbox_notice_item_id(expiring, 2) in now and len(now) == live + 1
        assert held == now if paged else True
        # And when everything is gone, one call says so.
        for key in keys:
            await store.resolve_notice(key)
        assert await a_round() == held == set()
    finally:
        await app.aclose()


async def test_a_question_that_expires_between_two_pages_is_closed_by_the_next_round(
    clock,
) -> None:
    store = InMemoryNoticeStore()
    keys = _KEYS[: MAX_OBSERVATIONS + 1]
    for key in keys:
        await store.raise_notice(key, "Go on?", question=ASK if key == keys[5] else None)

    class Posted(list):
        def append(self, body) -> None:
            super().append(body)
            clock.now = DEADLINE

    posted = Posted()
    receiver = _receiver(posted, [], {"notices": True, "notice_pages": True})
    app = CayuApp(enable_logging=False, notice_store=store)
    held: set[str] = set()
    try:
        for expected in (len(keys), len(keys) - 1):
            posted.clear()
            handoff = HumanAttentionHandoff(receiver)
            handoff.bind(app)
            await handoff.reconcile_once()
            for body in posted:
                held = _after_call(held, body)
            assert len(held) == expected
        assert inbox_notice_item_id(keys[5], 1) not in held
    finally:
        await app.aclose()


async def test_every_reader_agrees_around_the_deadline(backend, clock) -> None:  # noqa: F811
    """``status`` stays ``open``; whatever tells a person what waits goes by the clock."""

    store = backend.open()
    app = CayuApp(enable_logging=False, notice_store=store)
    try:
        await _ask(store)
        for now, waits in (
            (DEADLINE - timedelta(microseconds=1), True),
            (DEADLINE, False),
            (DEADLINE + timedelta(days=1), False),
        ):
            clock.now = now
            notice = await store.get_notice("limit")
            assert notice is not None and notice.status == "open"
            assert notice.waits_on_person is waits
            assert await store.count_notices() == int(waits)
            # The application's own listing keeps it, and says what it is.
            assert await store.list_notices(limit=5) == [notice]
            assert await _WaitForLimit().may_wake_early({}, app=app) is not waits
            for state in ({}, {"notice_pages": True}):
                posted: list[dict] = []
                handoff = HumanAttentionHandoff(_receiver(posted, [], {"notices": True, **state}))
                handoff.bind(app)
                await handoff.reconcile_once()
                assert [len(body["notices"]) for body in posted] == [int(waits)]
                assert posted[0]["complete"] is True
    finally:
        await app.aclose()
        await store.close()


class _WaitForLimit(SleepUntilTool):
    """The example in docs/inbox.md: asleep until the deadline, or the answer."""

    def wakes_early_on(self, notice_key: str) -> bool:
        return notice_key == "limit"

    async def may_wake_early(self, arguments, *, app) -> bool:
        notice = await app.notice_store.get_notice("limit")
        return notice is not None and notice.question_state != "open"


async def test_an_answer_wakes_a_session_asleep_on_the_question() -> None:
    def respond(request):
        return _text("done") if _tool_results(request) else _sleep(3600)

    sessions, tasks = InMemorySessionStore(), InMemoryTaskStore()
    app = CayuApp(
        enable_logging=False,
        session_store=sessions,
        task_store=tasks,
        notice_store=InMemoryNoticeStore(),
    )
    app.register_provider(_StableScriptedProvider(response_factory=respond), default=True)
    app.register_agent(AgentSpec(name="asker", model="m"), tools=[_WaitForLimit()])

    async def never(app, task, worker_id):
        raise AssertionError(f"Nothing but the wake should run: {task.id}")

    async def work() -> int:
        idle = await run_task_worker_until_idle(
            app, tasks, never, worker_id="w", recovered_interrupted_task_handler=never
        )
        return idle.handled

    async def status() -> SessionStatus:
        return (await sessions.load("s")).status

    try:
        await app.raise_notice("limit", "Raise the limit?", question=NoticeQuestion())
        request = RunRequest(
            agent_name="asker", session_id="s", messages=[Message.text("user", "go")]
        )
        async for _event in app.run(request):
            pass
        assert await work() == 0 and await status() is SessionStatus.INTERRUPTED
        await app.answer_notice("limit", 1, "Yes", by="person")
        while (sweep := app._early_wakes.sweep) is not None and not sweep.done():
            await sweep
        assert await work() == 1 and await status() is SessionStatus.COMPLETED
    finally:
        await app.aclose()
