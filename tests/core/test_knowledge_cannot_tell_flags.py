"""Asking a person when an agent's recheck answered that it couldn't tell."""

from __future__ import annotations

import asyncio
import dataclasses
from datetime import timedelta
from typing import Any

import pytest
from tests.core.test_knowledge_agent_checks import (
    AGENT,
    MODEL,
    NAMESPACE,
    SCOPE,
    ReadFile,
    SlowProvider,
    _answer,
    _check,
    _entry,
    _read_file_call,
    _scripted,
)

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge import at_use as at_use_module
from cayu.knowledge._flag_settlement import confirm_knowledge_entry
from cayu.knowledge.agent_checks import AgentRecheck
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    EVERY_USE,
    RECHECK_CANNOT_TELL_REASON,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    knowledge_check_producer,
    scoped_knowledge_reader,
)
from cayu.knowledge.flag_maintenance import (
    KnowledgeFlagMaintenance,
    KnowledgeFlagProducer,
    KnowledgeFlagScan,
)
from cayu.knowledge.flags import (
    knowledge_evidence_audience,
    knowledge_flag_audience,
    knowledge_flag_key,
    list_knowledge_flags,
    raise_knowledge_flag,
)
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.notices import InMemoryNoticeStore, NoticeStore
from cayu.storage import InMemoryKnowledgeStore, KnowledgeStatus, SQLiteKnowledgeStore
from cayu.storage.notices_sqlite import SQLiteNoticeStore
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy

pytestmark = pytest.mark.anyio

REF = KnowledgeRevisionRef(entry_id="parse-note", revision=1)
KEY = knowledge_flag_key(REF, RECHECK_CANNOT_TELL_REASON)
WAIT = 30.0
NOT_FOUND = "The file is not in my workspace."
AUDIENCE = knowledge_evidence_audience([])
_APPS: list[CayuApp] = []


@pytest.fixture(autouse=True)
async def _close_own_apps():
    yield
    while _APPS:
        await _APPS.pop().aclose()


class Counting(InMemoryNoticeStore):
    """A notice store that counts its reads and raises."""

    def __init__(self) -> None:
        super().__init__()
        self.reads = self.raised = 0

    async def get_notice(self, key):
        self.reads += 1
        return await super().get_notice(key)

    async def raise_notice(self, key, title, **options):
        self.raised += 1
        return await super().raise_notice(key, title, **options)


async def _memory(notices: NoticeStore | None = None) -> tuple[Any, Any]:
    knowledge = InMemoryKnowledgeStore()
    await knowledge.create_entry(_entry(), access_scope=SCOPE)
    return knowledge, InMemoryNoticeStore() if notices is None else notices


@pytest.fixture(params=["memory", "sqlite"])
async def stores(request, tmp_path):
    if request.param == "memory":
        knowledge, notices = await _memory()
    else:
        path = tmp_path / "cayu.sqlite"
        knowledge, notices = SQLiteKnowledgeStore(path), SQLiteNoticeStore(str(path))
        await knowledge.create_entry(_entry(), access_scope=SCOPE)
    yield knowledge, notices
    await notices.close()
    close = getattr(knowledge, "close", None)
    if close is not None:
        await close()


def _app(provider: ScriptedModelProvider, **options: Any) -> CayuApp:
    app = CayuApp(enable_logging=False)
    _APPS.append(app)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name=AGENT, model=MODEL), **options)
    return app


def _cannot_tell(n: int = 1, reason: str = NOT_FOUND) -> ScriptedModelProvider:
    return _scripted(*[_answer("cannot_tell", reason=reason) for _ in range(n)])


def _registry(app: CayuApp, **options: Any) -> KnowledgeChecks:
    check = _check(app, at_use="budget", at_use_wait_seconds=WAIT)
    return KnowledgeChecks([check], **{"ask_on_cannot_tell": True, **options})


def _pass_checks(app: CayuApp, ask: bool = True, **options: Any) -> KnowledgeChecks:
    # A fresh registry each pass, as in another process: no recheck is held in memory.
    return KnowledgeChecks([_check(app, **options)], ask_on_cannot_tell=ask)


async def _use(checks: KnowledgeChecks, knowledge, notices, session: str = "reader", flags=None):
    return await knowledge_use_notes(
        [REF],
        flags=notices if flags is None else flags,
        knowledge=scoped_knowledge_reader(knowledge, SCOPE),
        session_id=session,
        checks=KnowledgeCheckBinding(checks, notices=notices),
    )


def _pass(knowledge, notices, *registries: KnowledgeChecks, writer=None):
    return KnowledgeFlagMaintenance(
        knowledge,
        notices,
        namespace=NAMESPACE,
        access_scope=SCOPE,
        writer=writer,
        producers=[
            knowledge_check_producer(
                checks, knowledge, notices, namespace=NAMESPACE, access_scope=SCOPE, id=f"p{n}"
            )
            for n, checks in enumerate(registries)
        ],
    )


async def _asked(notices: NoticeStore) -> list:
    flags = await list_knowledge_flags(notices, statuses=("open", "acknowledged", "resolved"))
    return [flag for flag in flags if flag.reason == RECHECK_CANNOT_TELL_REASON]


async def _state(notices: NoticeStore) -> tuple[str, int]:
    [flag] = await _asked(notices)
    return flag.status, flag.notice.occurrence


async def _raised_elsewhere(notices: NoticeStore) -> None:
    await raise_knowledge_flag(
        notices, REF, RECHECK_CANNOT_TELL_REASON, "Asked", text="x", audience=AUDIENCE
    )


def _plain(verdict: Any = None) -> KnowledgeCheck:
    async def run(subject) -> KnowledgeCheckVerdict:
        return verdict or KnowledgeCheckVerdict.still_correct()

    return KnowledgeCheck(
        id="plain", reasons=frozenset({"plain_gone"}), run=run, basis_kinds={"file"}
    )


async def test_a_cannot_tell_answer_asks_once_with_what_the_recheck_said() -> None:
    knowledge, notices = await _memory()
    app = _app(_cannot_tell(2))
    # Off by default: nobody is asked.
    assert KnowledgeChecks().ask_on_cannot_tell is False
    await _use(_registry(app, ask_on_cannot_tell=False), knowledge, notices)
    assert await list_knowledge_flags(notices) == []
    assert (await _use(_registry(app), knowledge, notices, "on")).unchecked == {REF}
    [flag] = await list_knowledge_flags(notices)
    assert flag.ref == REF and flag.reason == RECHECK_CANNOT_TELL_REASON
    assert flag.status == "open" and flag.notice.occurrence == 1
    assert flag.title == "A recheck couldn't tell whether this still holds."
    assert flag.text == f"{AGENT} said: {NOT_FOUND} It says so."
    # Recorded as a wrong answer's is: the scopes the run read with (none here).
    assert knowledge_flag_audience(flag) == AUDIENCE
    # The registry owns the reason, asking or not: no check may.
    owner = dataclasses.replace(_check(app), reasons=frozenset({RECHECK_CANNOT_TELL_REASON}))
    for ask in (False, True):
        with pytest.raises(ValueError, match="belongs to the registry"):
            KnowledgeChecks([owner], ask_on_cannot_tell=ask)


@pytest.mark.parametrize("unchecked", ["mark", "silent", "withhold"])
async def test_asking_never_changes_what_unchecked_shows(unchecked) -> None:
    seen = []
    for ask in (False, True):
        knowledge, notices = await _memory()
        checks = _registry(_app(_cannot_tell()), unchecked=unchecked, ask_on_cannot_tell=ask)
        first = await _use(checks, knowledge, notices, "first")
        # A later use (the recheck is held): the open flag is shown as any flag is.
        later = await _use(checks, knowledge, notices, "later")
        seen.append(
            [(notes.unchecked, notes.withheld, notes.rechecking) for notes in (first, later)]
        )
        assert dict(first.flags) == {}
        assert [flag.reason for flag in later.flags.get(REF, ())] == (
            [RECHECK_CANNOT_TELL_REASON] if ask else []
        )
    # What unchecked shows is the same on both uses, asked or not.
    assert seen[0] == seen[1]


async def test_a_question_open_already_shows_when_the_recheck_cannot_tell_again() -> None:
    knowledge, notices = await _memory()
    app = _app(_cannot_tell(3))
    assert not (await _use(_registry(app), knowledge, notices, "first")).flags
    # Another process: nothing holds the recheck there, so it runs again.
    again = await _use(_registry(app), knowledge, notices, "again")
    assert [flag.reason for flag in again.flags[REF]] == [RECHECK_CANNOT_TELL_REASON]
    assert again.unchecked == {REF} and (await _state(notices)) == ("open", 1)


@pytest.mark.parametrize("asked_before", [True, False])
@pytest.mark.parametrize("answer", ["none", "acknowledged", "resolved"])
async def test_a_question_answered_while_the_recheck_runs_is_waited_for_no_more(
    monkeypatch, asked_before, answer
) -> None:
    knowledge, notices = await _memory()
    app = _app(_cannot_tell(2))
    options = {"ask_wait": timedelta(hours=1)}
    if asked_before:
        assert REF in (await _use(_registry(app, **options), knowledge, notices, "a")).awaiting
    look = at_use_module.check_knowledge_at_use

    async def then_answer(*args: Any, **kwargs: Any) -> Any:
        found = await look(*args, **kwargs)
        [flag] = await _asked(notices)
        if answer == "acknowledged":
            await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="person")
        elif answer == "resolved":
            await notices.resolve_notice(flag.notice.key)
        return found

    monkeypatch.setattr(at_use_module, "check_knowledge_at_use", then_answer)
    notes = await _use(_registry(app, **options), knowledge, notices, "b")
    assert (REF in notes.awaiting) is (answer == "none")
    assert (REF in notes.flags) is (asked_before and answer == "none")
    assert (REF in notes.unchecked) is (answer != "none")


async def test_a_timeout_a_failure_or_an_unanswered_run_asks_nobody() -> None:
    knowledge, notices = await _memory()
    paused = _app(
        _scripted(_read_file_call()),
        tools=[ReadFile()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["read_file"]),
    )
    for checks in [
        _pass_checks(_app(SlowProvider()), timeout_seconds=1),
        # A provider that fails before any output.
        _pass_checks(_app(_scripted())),
        # Answered, but paused for approval and closed: no can't-tell answer.
        _pass_checks(paused),
        # A plain check that says why it can't tell is no agent's recheck.
        KnowledgeChecks(
            [
                _plain(
                    KnowledgeCheckVerdict.cannot_tell(
                        KnowledgeContradictionEvidence(source="catalog", summary="Unreachable.")
                    )
                )
            ],
            ask_on_cannot_tell=True,
        ),
    ]:
        await _pass(knowledge, notices, checks).run()
    assert await list_knowledge_flags(notices) == []


async def test_no_free_slot_a_closed_registry_or_a_held_recheck_asks_nobody() -> None:
    knowledge, notices = await _memory()
    short = KnowledgeChecks(
        [_check(_app(_scripted()), at_use="budget", at_use_wait_seconds=0.5)],
        max_concurrency=1,
        ask_on_cannot_tell=True,
    )
    assert short._scheduled_slots.try_acquire() and short._slots.try_acquire()
    assert (await _use(short, knowledge, notices)).unchecked
    assert await _asked(notices) == []
    # Asked once, then resolved with no answer: a held recheck runs nothing and asks nobody.
    provider = _cannot_tell(2)
    checks = _registry(_app(provider))
    await _use(checks, knowledge, notices, "first")
    [asked] = await _asked(notices)
    await notices.resolve_notice(asked.notice.key)
    assert (await _use(checks, knowledge, notices, "held")).unchecked
    checks.close()
    assert (await _use(checks, knowledge, notices, "closed")).unchecked
    assert len(provider.requests) == 1 and await _state(notices) == ("resolved", 1)
    # With no notice store there is no record to decide by: nobody is asked.
    alone = _registry(_app(_cannot_tell()))
    assert (await _use(alone, knowledge, None, flags=InMemoryNoticeStore())).unchecked
    assert await _state(notices) == ("resolved", 1)


async def test_twenty_uses_in_one_and_in_many_processes_make_one_item(stores) -> None:
    knowledge, notices = stores
    # One process: twenty sessions share one run.
    checks = _registry(_app(_cannot_tell()))
    await asyncio.gather(*(_use(checks, knowledge, notices, f"s{n}") for n in range(20)))
    # Twenty processes, or restarts: each its own registry and run, each worded differently.
    app = _app(_scripted(*[_answer("cannot_tell", reason=f"Try {n}.") for n in range(20)]))
    others = [_registry(app) for _ in range(20)]
    await asyncio.gather(
        *(_use(other, knowledge, notices, f"p{n}") for n, other in enumerate(others))
    )
    [flag] = await _asked(notices)
    assert (flag.status, flag.notice.occurrence) == ("open", 1)
    assert flag.text == f"{AGENT} said: {NOT_FOUND} It says so."
    # Its text and audience were written together, so the audience is for this text.
    assert knowledge_flag_audience(flag) == AUDIENCE


async def test_a_persons_answer_stands_for_the_revision(stores) -> None:
    knowledge, notices = stores
    app = _app(_cannot_tell(7))
    await _use(_registry(app), knowledge, notices)
    entry = await knowledge.get_entry("parse-note", access_scope=SCOPE)
    await confirm_knowledge_entry(
        knowledge, notices, notices, entry, by="person", expected_revision=1, access_scope=SCOPE
    )
    [answered] = await _asked(notices)
    assert answered.status == "acknowledged"
    # Fresh registries (no hold in memory) keep failing to tell, at use and by the pass.
    for n in range(3):
        await _use(_registry(app), knowledge, notices, f"s{n}")
        await _pass(knowledge, notices, _pass_checks(app)).run()
    [flag] = await _asked(notices)
    assert flag.notice == answered.notice


async def test_an_answered_flag_resolved_since_is_not_asked_again() -> None:
    knowledge, notices = await _memory()
    provider = _cannot_tell()
    await _raised_elsewhere(notices)
    await notices.acknowledge_notice(KEY, 1, by="person")
    await notices.resolve_notice(KEY)
    await _pass(knowledge, notices, _pass_checks(_app(provider))).run()
    assert len(provider.requests) == 1  # it ran and couldn't tell
    assert await _state(notices) == ("resolved", 1)


async def test_a_flag_raised_elsewhere_during_a_pass_is_left_open() -> None:
    knowledge, notices = await _memory()

    async def meanwhile(subject) -> KnowledgeCheckVerdict:
        # Another process's use asks while this pass runs, after it read its flags.
        await _raised_elsewhere(notices)
        return KnowledgeCheckVerdict.still_correct()

    plain = dataclasses.replace(_plain(), run=meanwhile)
    await _pass(knowledge, notices, KnowledgeChecks([plain], ask_on_cannot_tell=True)).run()
    assert await _state(notices) == ("open", 1)


async def test_the_pass_asks_through_its_writer_and_a_use_reads_the_flag_once() -> None:
    notices = Counting()
    knowledge, _ = await _memory(notices)

    class Writer:
        """The application's notice writer, as the pass is given it."""

        raised: list[str] = []

        async def raise_notice(self, key, title, **options):
            self.raised.append(key)
            return await notices.raise_notice(key, title, **options)

        async def resolve_notice(self, key, *, seen=None):
            return await notices.resolve_notice(key, seen=seen)

    writer = Writer()
    app = _app(_cannot_tell(2))
    await _pass(knowledge, notices, _pass_checks(app), writer=writer).run()
    assert (await _asked(notices))[0].text == f"{AGENT} said: {NOT_FOUND} It says so."
    named = knowledge_flag_key(
        REF, RECHECK_CANNOT_TELL_REASON, await knowledge.read_store_identity()
    )
    assert writer.raised == [named] and notices.raised == 1
    # A use whose own flag lookup found the flag reads no record a second time.
    reads = notices.reads
    await _use(_registry(app), knowledge, notices)
    assert notices.reads == reads


async def test_a_later_definite_verdict_leaves_the_question_to_a_person(stores) -> None:
    knowledge, notices = stores
    app = _app(_scripted(_answer("cannot_tell"), _answer("wrong")))
    for _ in range(2):
        await _pass(knowledge, notices, _pass_checks(app)).run()
    flags = await list_knowledge_flags(notices)
    # Wrong raises its own flag beside it (still correct: the cycle test below).
    assert {(flag.reason, flag.notice.occurrence) for flag in flags} == {
        (RECHECK_CANNOT_TELL_REASON, 1),
        ("function_changed", 1),
    }


@pytest.mark.parametrize("change", [{"text": "New text"}, {"status": KnowledgeStatus.ARCHIVED}])
async def test_an_edit_or_retirement_settles_the_flag(stores, change) -> None:
    knowledge, notices = stores
    app = _app(_scripted(_answer("cannot_tell"), _answer("still_correct")))
    await _pass(knowledge, notices, _pass_checks(app)).run()
    stored = await knowledge.get_entry("parse-note", access_scope=SCOPE)
    await knowledge.append_entry_revision(
        stored.model_copy(update={"revision": 2, **change}), expected_revision=1, access_scope=SCOPE
    )
    await _pass(knowledge, notices, _pass_checks(app)).run()
    [flag] = await _asked(notices)
    assert flag.ref == REF and flag.status == "resolved"


async def test_no_registry_app_or_setting_settles_anothers_question() -> None:
    knowledge, notices = await _memory()
    asking, quiet = _app(_cannot_tell(8)), _app(_scripted(*[_answer("still_correct")] * 8))
    entry = await knowledge.get_entry("parse-note", access_scope=SCOPE)

    def broken(subject) -> bool:
        raise RuntimeError("rule failed")

    passes = [
        # Asking off, beside an asking registry in one pass.
        [_pass_checks(asking), _pass_checks(quiet, ask=False, id="q", reason="q_changed")],
        # The recheck removed, or exempted.
        [KnowledgeChecks([_plain()], ask_on_cannot_tell=True)],
        [KnowledgeChecks([_check(quiet)], exempt_kinds=[entry.kind], ask_on_cannot_tell=True)],
        # One recheck still correct while another's applies fails, or another can't tell.
        [
            KnowledgeChecks(
                [
                    _check(quiet),
                    dataclasses.replace(_check(asking, id="a", reason="a_changed"), applies=broken),
                ]
            )
        ],
        [_pass_checks(asking), _pass_checks(quiet, id="q", reason="q_changed")],
        # The only recheck there is says still correct.
        [_pass_checks(quiet)],
    ]
    seen = []
    for n, registries in enumerate(passes):
        await _use(_registry(asking), knowledge, notices, f"s{n}")
        await _pass(knowledge, notices, *registries).run()
        seen.append(await _state(notices))
    assert seen == [("open", 1)] * len(passes)


async def test_only_settle_only_reasons_may_be_shared_by_producers() -> None:
    async def scan() -> KnowledgeFlagScan:
        return KnowledgeFlagScan()

    def producer(name: str, settle_only: bool) -> KnowledgeFlagProducer:
        only = frozenset({"r"}) if settle_only else frozenset()
        return KnowledgeFlagProducer(
            id=name, version="1", reasons=frozenset({"r"}), scan=scan, settle_only=only
        )

    def maintenance(*producers: KnowledgeFlagProducer) -> Any:
        return KnowledgeFlagMaintenance(
            InMemoryKnowledgeStore(),
            InMemoryNoticeStore(),
            namespace=NAMESPACE,
            access_scope=SCOPE,
            producers=producers,
        )

    maintenance(producer("a", True), producer("b", True), producer("c", True))
    for first, second in [(False, False), (True, False), (False, True)]:
        with pytest.raises(ValueError, match="belongs to both"):
            maintenance(producer("a", first), producer("b", second))


async def test_a_recheck_on_every_use_writes_the_flag_once() -> None:
    knowledge, notices = await _memory()
    provider = _scripted(*[_answer("cannot_tell", reason=f"Try {n}.") for n in range(5)])
    every = dataclasses.replace(
        _check(_app(provider), at_use="budget", at_use_wait_seconds=WAIT), fresh_for=EVERY_USE
    )
    checks = KnowledgeChecks([every], ask_on_cannot_tell=True)
    for n in range(5):
        assert (await _use(checks, knowledge, notices, f"s{n}")).unchecked
    assert len(provider.requests) == 5
    [flag] = await _asked(notices)
    # Every use ran the recheck, but the open flag was written once and never rewritten.
    assert flag.notice.occurrence == 1 and flag.notice.updated_at == flag.notice.raised_at
    assert flag.text == f"{AGENT} said: Try 0. It says so."


@pytest.mark.parametrize("ask", [False, True])
async def test_the_audience_is_worked_out_only_when_someone_will_be_asked(ask, monkeypatch) -> None:
    knowledge, notices = await _memory()
    looked: list[str] = []
    real = AgentRecheck._audience

    async def counted(self, session_id, reads, budget):
        looked.append(session_id)
        return await real(self, session_id, reads, budget)

    monkeypatch.setattr(AgentRecheck, "_audience", counted)
    await _use(_registry(_app(_cannot_tell()), ask_on_cannot_tell=ask), knowledge, notices)
    assert len(looked) == (1 if ask else 0)


async def test_an_audience_that_cant_be_worked_out_still_asks_for_all_knowledge(
    monkeypatch,
) -> None:
    knowledge, notices = await _memory()

    async def unreadable(self, session_id):
        raise RuntimeError("session store down")

    monkeypatch.setattr(AgentRecheck, "_handed_on", unreadable)
    await _use(_registry(_app(_cannot_tell())), knowledge, notices)
    [flag] = await _asked(notices)
    assert knowledge_flag_audience(flag) == knowledge_evidence_audience(None)


async def test_a_tools_own_flag_store_shows_the_flag_too() -> None:
    knowledge, notices = await _memory()
    shown = InMemoryNoticeStore()
    app = _app(_cannot_tell())
    await _use(_registry(app), knowledge, notices, "first", flags=shown)
    # Turning asking off stops new asks, not the showing of an open question.
    for ask in (True, False):
        later = await _use(_registry(app, ask_on_cannot_tell=ask), knowledge, notices, flags=shown)
        assert [flag.reason for flag in later.flags.get(REF, ())] == [RECHECK_CANNOT_TELL_REASON]
