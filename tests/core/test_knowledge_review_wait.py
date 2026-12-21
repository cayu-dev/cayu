"""Waiting for a person asked about a revision: ``KnowledgeChecks(ask_wait=...)`` and the
``await_knowledge_review`` tool."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import re
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import SecretStr
from tests.core import test_knowledge_checks_recall as recall
from tests.core.test_knowledge_cannot_tell_flags import (
    KEY,
    REF,
    SCOPE,
    Counting,
    _cannot_tell,
    _entry,
    _memory,
    _plain,
    _registry,
    _use,
)
from tests.core.test_knowledge_cannot_tell_flags import _app as _checker_app
from tests.core.test_knowledge_checks_recall import (
    Plan,
    _direct_context_memory_evidence_key,  # noqa: F401 - recall's autouse key fixture
    _j,
    _manifest,
    _recall,
)
from tests.core.test_sleep_until import _Clock, _StableScriptedProvider, _tool_results
from tests.core.test_sleep_until_children import _results

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals.runtime_replay import (
    RuntimeReplayReason,
    _ReplayUnavailable,
    _require_candidate_boundary,
)
from cayu.knowledge import at_use
from cayu.knowledge._review_wait import read_review_token, review_token
from cayu.knowledge.at_use import (
    KNOWLEDGE_REVIEW_PREFIX,
    KnowledgeUseNotes,
    is_knowledge_check_line,
    knowledge_flags_scope,
    knowledge_use_notes,
)
from cayu.knowledge.checks import (
    RECHECK_CANNOT_TELL_REASON,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    knowledge_checks_scope,
)
from cayu.knowledge.flags import (
    knowledge_evidence_audience,
    list_knowledge_flags,
    raise_knowledge_flag,
)
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.notices import InMemoryNoticeStore
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.public_authority import PublicAuthorityAliasKeyring
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.storage import InMemoryKnowledgeStore
from cayu.tasks import SESSION_WAKE_TASK_TYPE, InMemoryTaskStore, run_task_worker
from cayu.tools import KnowledgeReviewWaitTool, ReadKnowledgeTool
from cayu.tools.base import ToolContext
from cayu.tools.knowledge_review_wait import MAX_KNOWLEDGE_REVIEWS_PER_WAIT
from cayu.tools.sleep_until import DEFAULT_MAX_SLEEP

WAIT = timedelta(hours=1)
EVIDENCE = "Evidence only some readers may see."
CANNOT_TELL = KnowledgeCheckVerdict.cannot_tell()
_REVIEW = re.compile(re.escape(KNOWLEDGE_REVIEW_PREFIX) + r"([A-Za-z0-9_.\-]+)")


def _checks(clock, verdict=None, **options) -> KnowledgeChecks:
    return KnowledgeChecks([_plain(verdict)], ask_on_cannot_tell=True, clock=clock, **options)


def _keyring(byte: int) -> PublicAuthorityAliasKeyring:
    key = SecretStr(base64.urlsafe_b64encode(bytes([byte]) * 32).decode().rstrip("="))
    return PublicAuthorityAliasKeyring(active_key_id="k", keys={"k": key})


async def _ask(notices, ref: KnowledgeRevisionRef = REF):
    return await raise_knowledge_flag(
        notices,
        ref,
        RECHECK_CANNOT_TELL_REASON,
        "Asked",
        text=EVIDENCE,
        audience=knowledge_evidence_audience([]),
    )


def _view(notes) -> tuple:
    """Everything a use tells the model about ``REF``."""

    flags = [(flag.reason, flag.status) for flag in notes.flags_for(REF)]
    return notes.unchecked, notes.withheld, notes.rechecking, notes.check_lines(REF), flags


def _review(notes) -> str:
    [line] = notes.check_lines(REF)
    assert line.startswith(KNOWLEDGE_REVIEW_PREFIX) and is_knowledge_check_line(line)
    return line.removeprefix(KNOWLEDGE_REVIEW_PREFIX)


def test_ask_wait_is_off_by_default_and_refused_where_it_cannot_hold() -> None:
    assert KnowledgeChecks().ask_wait is None
    for value in (30, timedelta(0), -WAIT, DEFAULT_MAX_SLEEP + timedelta(microseconds=1)):
        with pytest.raises(ValueError, match="positive timedelta"):
            KnowledgeChecks(ask_on_cannot_tell=True, ask_wait=value)
    assert KnowledgeChecks(ask_on_cannot_tell=True, ask_wait=DEFAULT_MAX_SLEEP).ask_wait
    with pytest.raises(ValueError, match="ask_on_cannot_tell"):
        KnowledgeChecks(ask_wait=WAIT)
    proceeding = dataclasses.replace(_plain(), while_rechecking="proceed")
    for options in ({"while_rechecking": "proceed"}, {"checks": [proceeding]}):
        with pytest.raises(ValueError, match="ask_wait refuses"):
            KnowledgeChecks(ask_on_cannot_tell=True, ask_wait=WAIT, **options)
    with pytest.raises(ValueError, match="ask_wait"):
        KnowledgeReviewWaitTool(KnowledgeChecks(ask_on_cannot_tell=True))


@pytest.mark.parametrize("unchecked", ["mark", "silent", "withhold"])
def test_an_open_question_withholds_the_revision_until_its_window_ends(unchecked) -> None:
    async def run() -> None:
        knowledge, notices = await _memory()
        flag = await _ask(notices)
        end = flag.notice.raised_at + WAIT
        clock = _Clock(flag.notice.raised_at)
        main = await _use(_checks(clock, CANNOT_TELL, unchecked=unchecked), knowledge, notices)
        checks = _checks(clock, CANNOT_TELL, unchecked=unchecked, ask_wait=WAIT)

        waiting = await _use(checks, knowledge, notices)
        assert REF in waiting.withheld and waiting.check_state(REF) == "withheld"
        assert REF not in waiting.unchecked | waiting.rechecking
        review = _review(waiting)
        # The fixed line and the review: nothing of the flag's text.
        assert EVIDENCE not in KNOWLEDGE_REVIEW_PREFIX + review
        assert read_review_token(checks._review_key, review) == (REF, end)
        # The open flag shows as any open flag does.
        assert _view(waiting)[-1] == _view(main)[-1] == [(RECHECK_CANNOT_TELL_REASON, "open")]

        clock.now = end - timedelta(microseconds=1)
        assert REF in (await _use(checks, knowledge, notices)).awaiting
        # The window is over: shown as unchecked says, with no invitation to wait.
        clock.now = end
        assert _view(await _use(checks, knowledge, notices)) == _view(main)
        # Answered within the window: shown as without ask_wait.
        clock.now = flag.notice.raised_at
        await notices.acknowledge_notice(KEY, 1, by="person")
        main = await _use(_checks(clock, CANNOT_TELL, unchecked=unchecked), knowledge, notices)
        assert _view(await _use(checks, knowledge, notices)) == _view(main)

    asyncio.run(run())


def test_without_ask_wait_nothing_new_runs_and_with_it_nothing_more_is_read(monkeypatch) -> None:
    async def run() -> None:
        notices = Counting()
        knowledge, _ = await _memory(notices)
        flag = await _ask(notices)
        clock = _Clock(flag.notice.raised_at)

        def never(*args, **kwargs):
            raise AssertionError("ask_wait is unset")

        with monkeypatch.context() as patch:
            patch.setattr(at_use, "awaiting_review", never)
            patch.setattr(at_use, "_asked_without_checks", never)
            reads = notices.reads
            main = await _use(_checks(clock), knowledge, notices)
            unset_reads, notices.reads = notices.reads - reads, reads
            alone = KnowledgeCheckBinding(_checks(clock), notices=notices)
            assert await knowledge_use_notes([REF], flags=None, checks=alone) == KnowledgeUseNotes()
        assert not main.awaiting and REF not in main.withheld
        waiting = await _use(_checks(clock, ask_wait=WAIT), knowledge, notices)
        assert REF in waiting.awaiting and notices.reads - reads == unset_reads

    asyncio.run(run())


@pytest.mark.parametrize("unchecked", ["mark", "silent", "withhold"])
def test_the_use_that_asks_and_one_racing_it_are_withheld_as_later_uses_are(unchecked) -> None:
    async def run() -> None:
        knowledge, notices = await _memory()
        app = _checker_app(_cannot_tell(3))
        # Two registries, as two processes, each running its own recheck at once; and a
        # use sharing the first one's run in flight.
        first, other = (_registry(app, unchecked=unchecked, ask_wait=WAIT) for _ in range(2))
        try:
            uses = await asyncio.gather(
                _use(first, knowledge, notices, "first"),
                _use(other, knowledge, notices, "other"),
                _use(first, knowledge, notices, "shared"),
            )
            uses.append(await _use(first, knowledge, notices, "later"))
        finally:
            await app.aclose()
        flag = await notices.get_notice(await _asked_key(notices))
        assert flag is not None and flag.status == "open" and flag.occurrence == 1
        for notes, checks in zip(uses, (first, other, first, first), strict=True):
            assert REF in notes.withheld and REF not in notes.unchecked
            assert read_review_token(checks._review_key, _review(notes)) == (
                REF,
                flag.raised_at + WAIT,
            )

    asyncio.run(run())


class _Gated(InMemoryKnowledgeStore):
    """Holds the first entry read until released."""

    def __init__(self) -> None:
        super().__init__()
        self.waiting, self.release = asyncio.Event(), asyncio.Event()

    async def get_entry(self, *args, **kwargs):
        if not self.waiting.is_set():
            self.waiting.set()
            await self.release.wait()
        return await super().get_entry(*args, **kwargs)


class _Listing(InMemoryNoticeStore):
    def __init__(self) -> None:
        super().__init__()
        self.lists = 0

    async def list_notices_with_prefixes(self, *args, **kwargs):
        self.lists += 1
        return await super().list_notices_with_prefixes(*args, **kwargs)


def test_a_use_whose_recheck_another_use_held_and_asked_is_withheld() -> None:
    async def run() -> None:
        knowledge, notices = _Gated(), InMemoryNoticeStore()
        knowledge.waiting.set()
        await knowledge.create_entry(_entry(), access_scope=SCOPE)
        app = _checker_app(_cannot_tell(2))
        checks = _registry(app, ask_wait=WAIT)
        try:
            # A reads no flags, then waits on the store while B rechecks, holds and asks.
            knowledge.waiting.clear()
            first = asyncio.create_task(_use(checks, knowledge, notices, "a"))
            await knowledge.waiting.wait()
            assert REF in (await _use(checks, knowledge, notices, "b")).awaiting
            knowledge.release.set()
            assert REF in (await first).awaiting
            # Or its recheck found no free slot while another process asked.
            await notices.resolve_notice(await _asked_key(notices))
            full = _registry(app, ask_wait=WAIT, max_concurrency=1)
            assert full._scheduled_slots.try_acquire() and full._slots.try_acquire()
            knowledge.waiting.clear()
            knowledge.release.clear()
            first = asyncio.create_task(_use(full, knowledge, notices, "c"))
            await knowledge.waiting.wait()
            await notices.raise_notice(KEY, "Asked", text=EVIDENCE)
            knowledge.release.set()
            assert REF in (await first).awaiting
        finally:
            await app.aclose()

    asyncio.run(run())


def test_nothing_is_read_again_unless_a_revision_is_left_unjudged() -> None:
    async def run() -> None:
        knowledge, notices = await _memory(_Listing())
        clock = _Clock(datetime.now(UTC))
        # Judged still correct last: its confirmation spares the plain check after it.
        for verdict, ask_wait, again in (
            (CANNOT_TELL, None, 0),
            (CANNOT_TELL, WAIT, 1),
            (None, WAIT, 0),
        ):
            lists = notices.lists
            main = await _use(_checks(clock, verdict), knowledge, notices)
            once, notices.lists = notices.lists - lists, lists
            notes = await _use(_checks(clock, verdict, ask_wait=ask_wait), knowledge, notices)
            assert notices.lists - lists == once + again and _view(notes) == _view(main)

    asyncio.run(run())


def test_uses_that_run_no_check_or_show_no_flags_go_by_the_checks_own_store(
    monkeypatch,
) -> None:
    async def run() -> None:
        knowledge, notices = await _memory()
        flag = await _ask(notices)
        checks = _checks(_Clock(flag.notice.raised_at), ask_wait=WAIT)
        binding = KnowledgeCheckBinding(checks, notices=notices)
        # No check run: no flags shown, another store shown, the checks' own store shown.
        for flags in (None, InMemoryNoticeStore(), notices):
            notes = await knowledge_use_notes([REF], flags=flags, checks=binding)
            assert REF in notes.awaiting, flags
        # A tool that runs no check and shows no flag.
        ctx = ToolContext(session_id="s", knowledge_store=knowledge, knowledge_access_scope=SCOPE)
        with knowledge_flags_scope(None), knowledge_checks_scope(binding):
            read = await ReadKnowledgeTool(checks=False, flags=False).run(
                ctx, {"entry_id": "parse-note"}
            )
        assert KNOWLEDGE_REVIEW_PREFIX in read.content and "customer id" not in read.content

        # Recall that neither checks nor shows flags.
        atlas = KnowledgeRevisionRef(entry_id="atlas-release", revision=1)
        await _ask(notices, atlas)
        policy = recall._policy

        def quiet(*args, **kwargs):
            made = policy(*args, **kwargs)
            made.show_knowledge_flags = made.check_knowledge = False
            return made

        monkeypatch.setattr(recall, "_policy", quiet)
        [result] = await _recall(binding, None)
        assert _j(KNOWLEDGE_REVIEW_PREFIX) in _manifest(result)

    asyncio.run(run())


def test_recall_withholds_with_the_review_and_freezes_it() -> None:
    async def run() -> None:
        notices = InMemoryNoticeStore()
        atlas = KnowledgeRevisionRef(entry_id="atlas-release", revision=1)
        await _ask(notices, atlas)
        checks = Plan(KnowledgeCheckVerdict.still_correct()).checks(
            ask_on_cannot_tell=True, ask_wait=WAIT
        )
        binding = KnowledgeCheckBinding(checks, notices=notices)
        first, second = await _recall(binding, notices, steps=2)
        manifest = _manifest(first)
        assert "Atlas release evidence says Friday." not in manifest
        assert _manifest(second) == manifest
        [review] = _REVIEW.findall(manifest)
        assert read_review_token(checks._review_key, review)[0] == atlas

    asyncio.run(run())


def test_narrowed_and_withheld_only_keep_the_review() -> None:
    other = KnowledgeRevisionRef(entry_id="other", revision=1)
    notes = KnowledgeUseNotes(withheld=frozenset({REF, other}), awaiting={REF: "r", other: "o"})
    assert dict(notes.narrowed([REF]).awaiting) == {REF: "r"}
    assert notes.withheld_only().check_lines(REF) == [KNOWLEDGE_REVIEW_PREFIX + "r"]
    assert notes.withheld_only(quiet=True).check_lines(REF) == []


def test_the_wake_is_the_windows_end_whatever_the_model_passes() -> None:
    async def run() -> None:
        knowledge, notices = await _memory()
        flag = await _ask(notices)
        start, end = flag.notice.raised_at, flag.notice.raised_at + WAIT
        clock = _Clock(start)
        checks = _checks(clock, ask_wait=WAIT)
        tool = KnowledgeReviewWaitTool(checks)
        review = _review(await _use(checks, knowledge, notices))

        plan = tool.plan_wake({"reviews": [review]}, now=start)
        assert (plan.deadline, plan.requested) == (end, {"until": end.isoformat()[:-6] + "Z"})
        # Called again later, however often: the same end, never a new window from now.
        for later in (start + WAIT / 2, end - timedelta(seconds=1)):
            assert tool.plan_wake({"reviews": [review]}, now=later).deadline == end
        assert tool.plan_wake({"reviews": [review]}, now=end).reached
        # Several: the latest end, within the bound.
        other = KnowledgeRevisionRef(entry_id="other-note", revision=2)
        early = review_token(checks._review_key, other, start + WAIT / 4)
        assert tool.plan_wake({"reviews": [early, review]}, now=start).deadline == end
        most = {"reviews": [early] * MAX_KNOWLEDGE_REVIEWS_PER_WAIT}
        assert tool.plan_wake(most, now=start).deadline == start + WAIT / 4
        # A sealed end beyond one window from now (another clock's stamp): one window.
        far = review_token(checks._review_key, REF, start + 10 * WAIT)
        assert tool.plan_wake({"reviews": [far]}, now=start).deadline == start + WAIT

        # Not a review it sealed: moved later, made up, under another key, or malformed.
        entry, revision, micros, seal = review.split(".")
        refused = [
            f"{entry}.{revision}.{int(micros) + 10**9}.{seal}",
            f"{entry}.{revision}.{micros}.{seal[:-1]}é",
            f"{entry}.{revision}.{micros}.{seal[:-1]}",
            f"{entry}.{revision}.{micros}.{seal[:-1]}G",
            f"{entry}.{revision}.0{micros}.{seal}",
            f"{entry}.{'9' * 40}.{micros}.{seal}",
            f"{entry}..{micros}.{seal}",
            f"{entry}=.{revision}.{micros}.{seal}",
            f"A.{revision}.{micros}.{seal}",
            "made-up",
            "x" * 10_000,
            None,
            7,
            review_token(_checks(clock, ask_wait=WAIT)._review_key, REF, end),
        ]
        for bad in refused:
            for reviews in ([bad], [review, bad]):
                with pytest.raises(ValueError, match="not one this application gave"):
                    tool.plan_wake({"reviews": reviews}, now=start)
        for arguments in ({**most, "reviews": [*most["reviews"], early]}, {"reviews": []}, {}):
            with pytest.raises(ValueError):
                tool.plan_wake(arguments, now=start)

    asyncio.run(run())


def test_one_keyring_seals_alike_and_the_tool_must_use_the_apps_checks() -> None:
    clock = _Clock(datetime.now(UTC))
    one, two, own = (_checks(clock, ask_wait=WAIT) for _ in range(3))
    one._bind_application(_keyring(1), clock)
    two._bind_application(_keyring(1), clock)
    review = review_token(one._review_key, REF, clock.now + WAIT)
    # Two processes sharing a keyring read each other's reviews; nothing else does.
    assert KnowledgeReviewWaitTool(two).plan_wake({"reviews": [review]}, now=clock.now)
    for other in (own, _checks(clock, ask_wait=WAIT)):
        if other is not own:
            other._bind_application(_keyring(2), clock)
        with pytest.raises(ValueError):
            KnowledgeReviewWaitTool(other).plan_wake({"reviews": [review]}, now=clock.now)
    with pytest.raises(ValueError, match="another app's keyring"):
        one._bind_application(_keyring(2), clock)
    with pytest.raises(ValueError, match="application's clock"):
        one._bind_application(None, None)
    # A registry with no clock of its own judges windows by the app's.
    adopting = _checks(None, ask_wait=WAIT)
    adopting._bind_application(None, _Clock(clock.now - WAIT))
    assert adopting.now() == clock.now - WAIT
    app = CayuApp(task_store=InMemoryTaskStore(), knowledge_checks=own, clock=clock)
    with pytest.raises(ValueError, match="application's knowledge_checks"):
        app.register_agent(AgentSpec(name="a", model="m"), tools=[KnowledgeReviewWaitTool(two)])


def test_run_says_what_happened_when_the_call_did_not_park() -> None:
    async def run() -> None:
        checks = _checks(None, ask_wait=WAIT)
        tool, ctx, now = (
            KnowledgeReviewWaitTool(checks),
            ToolContext(session_id="s"),
            datetime.now(UTC),
        )
        texts = [
            (await tool.run(ctx, {"reviews": [review_token(checks._review_key, REF, at)]})).content
            for at in (now + WAIT, now)
        ]
        texts.append((await tool.run(ctx, {"reviews": ["made-up"]})).content)
        assert [text.split(":")[0] for text in texts] == [
            "await_knowledge_review did not pause",
            "No wait",
            "Invalid await_knowledge_review arguments",
        ]

    asyncio.run(run())


def _read_wait_read(garbage: bool):
    """Read the entry, wait on its review, read it again, answer."""

    def respond(request):
        results = _tool_results(request)
        if not results:
            call = ("read_1", "read_knowledge", {"entry_id": "parse-note"})
        elif results[-1].tool_call_id == "read_1":
            reviews = _REVIEW.findall(results[-1].content)
            call = ("wait", "await_knowledge_review", {"reviews": ["é"] if garbage else reviews})
        elif results[-1].tool_call_id == "wait" and not garbage:
            call = ("read_2", "read_knowledge", {"entry_id": "parse-note"})
        else:
            return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        return [
            ModelStreamEvent.tool_call(id=call[0], name=call[1], arguments=call[2]),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    return respond


@pytest.mark.parametrize("outcome", ["answered", "unanswered", "garbage"])
def test_a_session_waits_on_the_question_and_reads_the_entry_again(outcome) -> None:
    async def run() -> None:
        knowledge, notices = await _memory()
        flag = await _ask(notices)
        end = flag.notice.raised_at + WAIT
        clock = _Clock(flag.notice.raised_at)
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore(clock=clock)
        checks = _checks(clock, ask_wait=WAIT)
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            notice_store=notices,
            knowledge_checks=checks,
            enable_logging=False,
            clock=clock,
        )
        app.register_provider(
            _StableScriptedProvider(response_factory=_read_wait_read(outcome == "garbage")),
            default=True,
        )
        environment = EnvironmentSpec(name="local")
        app.register_environment(
            Environment(environment, knowledge_store=knowledge, knowledge_access_scope=SCOPE),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="reader", model="scripted-model"),
            tools=[ReadKnowledgeTool(), KnowledgeReviewWaitTool(checks)],
        )
        request = RunRequest(
            agent_name="reader", session_id="s", messages=[Message.text("user", "check")]
        )
        try:
            events = [event async for event in app.run(request)]
            if outcome == "garbage":
                # Refused as arguments: the session goes on, nothing sleeps.
                assert (await sessions.load("s")).status is SessionStatus.COMPLETED
                [refused] = _results(await sessions.load_transcript("s"), "wait")
                assert refused.is_error and await tasks.list_tasks() == []
                return
            assert events[-1].payload["interruption_type"] == "wake_scheduled"
            [wake] = await tasks.list_tasks()
            assert wake.type == SESSION_WAKE_TASK_TYPE and wake.available_at == end
            if outcome == "answered":
                await notices.acknowledge_notice(KEY, 1, by="person")
            clock.now = end
            assert await run_task_worker(
                app, tasks, _no_tasks, worker_id="w", max_tasks=1, poll_interval_s=0.01
            )
            assert (await sessions.load("s")).status is SessionStatus.COMPLETED
            [again] = _results(await sessions.load_transcript("s"), "read_2")
            assert "rejects an order without a customer id" in again.content
            assert KNOWLEDGE_REVIEW_PREFIX not in again.content
            assert ("May be out of date" in again.content) is (outcome == "unanswered")
        finally:
            await app.aclose()

    asyncio.run(run())


async def _no_tasks(app, task, worker_id):
    raise AssertionError(f"Unexpected application task {task.type}.")


def test_the_tool_is_exported_opt_in_and_not_replayable() -> None:
    import cayu.tools

    assert "KnowledgeReviewWaitTool" in cayu.tools.__all__
    checks = _checks(None, ask_wait=WAIT)
    app = CayuApp(task_store=InMemoryTaskStore(), knowledge_checks=checks, enable_logging=False)
    app.register_provider(_StableScriptedProvider(events=[]), default=True)
    app.register_agent(AgentSpec(name="plain", model="scripted-model"))
    assert "await_knowledge_review" not in app._agent_registry.registrations["plain"].tools
    app.register_agent(
        AgentSpec(name="reader", model="scripted-model"), tools=[KnowledgeReviewWaitTool(checks)]
    )
    with pytest.raises(_ReplayUnavailable) as refused:
        _require_candidate_boundary(app, "reader", provider_name="scripted")
    assert refused.value.reason is RuntimeReplayReason.CANDIDATE_TOOL_LIFECYCLE_UNSUPPORTED


async def _asked_key(notices) -> str:
    """The key of the question asked about ``REF``, in whichever store it names."""

    [asked] = [
        flag
        for flag in await list_knowledge_flags(notices, statuses=("open", "acknowledged"))
        if flag.ref == REF and flag.reason == RECHECK_CANNOT_TELL_REASON
    ]
    return asked.notice.key
