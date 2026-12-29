"""A session waiting in ``await_knowledge_review`` wakes as soon as its questions are
answered, through the same wake delivery as its deadline."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from tests.core.test_foreground_subagent_recovery import _identity
from tests.core.test_knowledge_cannot_tell_flags import KEY, REF, SCOPE, Counting, _entry, _plain
from tests.core.test_knowledge_review_wait import _REVIEW, EVIDENCE, _ask
from tests.core.test_sleep_until import _Clock, _StableScriptedProvider, _tool_results
from tests.core.test_sleep_until_children import _child, _results, _sleep, _spawn, _text

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.knowledge import at_use as at_use_module
from cayu.knowledge import checks as checks_module
from cayu.knowledge._flag_settlement import confirm_knowledge_entry
from cayu.knowledge._review_wait import review_token
from cayu.knowledge.checks import RECHECK_CANNOT_TELL_REASON, KnowledgeChecks
from cayu.knowledge.flags import knowledge_flag_key
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._tool_round_executor import ToolRoundExecutor
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import (
    InMemoryKnowledgeStore,
    SQLiteKnowledgeStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
)
from cayu.storage.notices_sqlite import SQLiteNoticeStore
from cayu.tasks import (
    SESSION_WAKE_TASK_TYPE,
    InMemoryTaskStore,
    TaskCreate,
    TaskHandlerOutcome,
    TaskStatus,
    run_task_worker_until_idle,
    session_wakes,
)
from cayu.tools import KnowledgeReviewWaitTool, ReadKnowledgeTool, SleepUntilTool
from cayu.tools.subagents import SubagentSpec, SubagentTool

WAIT = timedelta(hours=1)
OTHER = KnowledgeRevisionRef(entry_id="other-note", revision=1)
OTHER_KEY = knowledge_flag_key(OTHER, RECHECK_CANNOT_TELL_REASON)
_EARLY_ID = f"{session_wakes._EARLY + 1}"


def _reader(calls: list, extra: tuple[str, ...] = ()):
    """Read the entry, wait on its review (and ``extra``), read it again; a parent
    (asked to delegate) spawns the reader and reports."""

    def respond(request):
        results = _tool_results(request)
        user = next(m.content[0].text for m in request.messages if m.role == "user")
        if user == "delegate":
            return _text("parent done") if results else _spawn()
        if user == "sleep":
            return _text("slept") if results else _sleep(3600)
        calls.append(request)
        if not results:
            call = ("read_1", "read_knowledge", {"entry_id": "parse-note"})
        elif results[-1].tool_call_id == "read_1":
            reviews = [*_REVIEW.findall(results[-1].content), *extra]
            call = ("wait", "await_knowledge_review", {"reviews": reviews})
        elif results[-1].tool_call_id == "wait":
            call = ("read_2", "read_knowledge", {"entry_id": "parse-note"})
        else:
            return _text("done")
        return [
            ModelStreamEvent.tool_call(id=call[0], name=call[1], arguments=call[2]),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    return respond


class _World:
    """An app whose sessions read knowledge and wait on its questions, on one clock."""

    def __init__(self, backend, tmp_path, *, extra=False, sleeper=False) -> None:
        self.backend, self.tmp_path, self.extra, self.sleeper = backend, tmp_path, extra, sleeper
        self.calls: list = []
        if backend == "memory":
            self.sessions, self.knowledge = InMemorySessionStore(), InMemoryKnowledgeStore()
            self.notices = Counting()
        else:
            path = tmp_path / "cayu.sqlite"
            self.sessions, self.knowledge = SQLiteSessionStore(path), SQLiteKnowledgeStore(path)
            self.notices = SQLiteNoticeStore(str(path))

    async def __aenter__(self) -> _World:
        await self.knowledge.create_entry(_entry(), access_scope=SCOPE)
        self.flag = await _ask(self.notices)
        self.clock = _Clock(self.flag.notice.raised_at)
        self.end = self.flag.notice.raised_at + WAIT
        if self.backend == "memory":
            self.tasks = InMemoryTaskStore(clock=self.clock)
        else:
            self.tasks = SQLiteTaskStore(self.tmp_path / "tasks.db", clock=self.clock)
        self.checks = KnowledgeChecks(
            [_plain()], ask_on_cannot_tell=True, ask_wait=WAIT, clock=self.clock
        )
        app = self.app = CayuApp(
            session_store=self.sessions,
            task_store=self.tasks,
            notice_store=self.notices,
            knowledge_checks=self.checks,
            enable_logging=False,
            clock=self.clock,
        )
        extra = ()
        if self.extra:
            # A second question, asked a little later, waited on in the same call.
            other = (await _ask(self.notices, OTHER)).notice.raised_at + WAIT
            extra = (review_token(self.checks._review_key, OTHER, other),)
        app.register_provider(
            _StableScriptedProvider(response_factory=_reader(self.calls, extra)), default=True
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                knowledge_store=self.knowledge,
                knowledge_access_scope=SCOPE,
            ),
            default=True,
        )
        tools = [ReadKnowledgeTool(), KnowledgeReviewWaitTool(self.checks)]
        app.register_agent(AgentSpec(name="reader", model="m"), tools=tools)
        app.register_agent(
            AgentSpec(name="parent", model="m"),
            tools=[
                SubagentTool(
                    app,
                    agents={"child": SubagentSpec(agent_name="reader")},
                    execution_profile_identity=_identity("knowledge-review-parent"),
                )
            ],
        )
        if self.sleeper:
            app.register_agent(AgentSpec(name="sleeper", model="m"), tools=[SleepUntilTool()])
        return self

    async def __aexit__(self, *exc) -> None:
        await self.app.aclose()
        close = getattr(self.knowledge, "close", None)
        if close is not None:
            await close()
        await self.notices.close()

    async def run(self, session_id: str = "s", agent: str = "reader") -> None:
        await _run(self.app, agent, session_id)

    async def ack(self, key: str = KEY) -> None:
        """A person answers in this app; its sweep (in the background) is waited for."""

        await self.app.acknowledge_notice(key, 1, by="person")
        await _swept(self.app)

    async def work(self) -> int:
        idle = await run_task_worker_until_idle(
            self.app, self.tasks, _job, worker_id="w", recovered_interrupted_task_handler=_never
        )
        return idle.handled

    async def wake_ids(self, session_id: str = "s") -> list[str]:
        wakes = [
            t
            for t in await self.tasks.list_tasks()
            if t.input.get("session_id") == session_id and t.type == SESSION_WAKE_TASK_TYPE
        ]
        return sorted(t.id.rsplit(".", 1)[-1] if "." in t.id else "1" for t in wakes)

    async def woke(self, session_id: str = "s") -> None:
        """The session completed, having waited and read again exactly once."""

        assert (await self.sessions.load(session_id)).status is SessionStatus.COMPLETED
        transcript = await self.sessions.load_transcript(session_id)
        [waited], [again] = _results(transcript, "wait"), _results(transcript, "read_2")
        assert not waited.is_error and EVIDENCE not in again.content


async def _run(app, agent: str, session_id: str, **task) -> None:
    text = {"parent": "delegate", "sleeper": "sleep"}.get(agent, "check")
    messages = [Message.text("user", text)]
    request = RunRequest(agent_name=agent, session_id=session_id, messages=messages, **task)
    async for _ in app.run(request):
        pass


async def _job(app, task, worker_id):
    """Run the reader (or its parent) under the task."""

    session_id = task.input["session_id"]
    await _run(
        app,
        task.input["agent"],
        session_id,
        task_id=task.id,
        task_worker_id=worker_id,
        task_lease_expires_at=task.lease_expires_at,
    )
    if (await app.session_store.load(session_id)).status is SessionStatus.INTERRUPTED:
        return TaskHandlerOutcome.SESSION_INTERRUPTED
    return None


async def _never(app, task, worker_id):
    raise AssertionError(f"A generic continuation claimed parked task {task.id}.")


async def _swept(app) -> None:
    while (sweep := app._early_wakes.sweep) is not None and not sweep.done():
        await sweep


async def _settle(world: _World, how: str) -> None:
    if how == "acknowledge":
        await world.ack()
    elif how == "resolve":
        await world.app.resolve_notice(KEY)
    elif how == "confirm":
        entry = await world.knowledge.get_entry("parse-note", access_scope=SCOPE)
        knowledge, notices = world.knowledge, world.notices
        options = {"by": "person", "expected_revision": 1, "access_scope": SCOPE}
        await confirm_knowledge_entry(knowledge, notices, world.app, entry, **options)
    else:
        # Elsewhere, as by another process: no fast path, the worker's pass finds it.
        await world.notices.acknowledge_notice(KEY, 1, by="person")
    await _swept(world.app)


# When a person answers a question that was open before the session read the entry.
_ANSWERED = (
    "before the first read",
    "during a check",
    "during a held recheck",
    "after the last look",
    "before the wait is stored",
    "before its wake is",
)


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("how", ["acknowledge", "resolve", "elsewhere"])
@pytest.mark.parametrize("when", _ANSWERED)
def test_no_session_stays_asleep_on_an_answered_question(
    when, how, owned, tmp_path, monkeypatch
) -> None:
    async def run() -> None:
        async with _World("sqlite" if owned else "memory", tmp_path) as world:
            answered = []

            def answers_around(target, name, *, after=False):
                """A person answers just before the first call of ``name``, or after it."""

                original = getattr(target, name)

                async def answering(*args, **kwargs):
                    if after:
                        result = await original(*args, **kwargs)
                    if not answered:
                        answered.append(when)
                        await _settle(world, how)
                    return result if after else await original(*args, **kwargs)

                monkeypatch.setattr(target, name, answering)

            if when == "before the first read":
                answered.append(when)
                await _settle(world, how)
            elif when == "during a check":
                answers_around(checks_module, "_run_checks")
            elif when == "during a held recheck":
                monkeypatch.setattr(KnowledgeChecks, "_recheck_held", lambda *_: not answered)
                answers_around(checks_module, "_validity")
            elif when == "after the last look":
                answers_around(at_use_module, "_last_look", after=True)
            elif when == "before the wait is stored":
                answers_around(ToolRoundExecutor, "checkpoint_pending_user_input")
            else:
                answers_around(session_wakes, "_publish_session_wake")
            if owned:
                job = {"session_id": "s", "agent": "reader"}
                await world.tasks.create_task(TaskCreate(task_id="own", type="job", input=job))
                await world.work()
            else:
                await world.run()
            assert answered == [when]
            offered = when in _ANSWERED[3:]
            transcript = await world.sessions.load_transcript("s")
            assert bool(_REVIEW.findall(_results(transcript, "read_1")[0].content)) is offered
            if offered:
                if not owned:
                    # Nothing swept or reconciled since: storing the wait found the answer.
                    assert await world.wake_ids() == ["1", _EARLY_ID]
                    assert await world.work() == 1
                await world.woke()
            assert (await world.sessions.load("s")).status is SessionStatus.COMPLETED
            assert world.clock.now < world.end

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("how", ["acknowledge", "confirm", "resolve", "elsewhere"])
def test_a_session_wakes_once_its_question_settles_and_its_deadline_finds_it_woken(
    backend, how, tmp_path
) -> None:
    async def run() -> None:
        async with _World(backend, tmp_path) as world:
            await world.run()
            assert await world.wake_ids() == ["1"]
            # Before the question settles nothing is due, and the pass makes nothing.
            assert await world.work() == 0 and await world.wake_ids() == ["1"]
            await _settle(world, how)
            # The fast path made the early attempt as the app settled the question.
            fast = ["1", _EARLY_ID] if how != "elsewhere" else ["1"]
            assert await world.wake_ids() == fast
            assert await world.work() == 1 and world.clock.now < world.end
            await world.woke()
            assert len(world.calls) == 4
            # The attempt for the deadline finds the wake delivered and does nothing.
            world.clock.now = world.end
            assert await world.work() == 1 and len(world.calls) == 4
            outcomes = {t.result["outcome"] for t in await world.tasks.list_tasks()}
            assert outcomes == {"continued", "already_delivered"}

    asyncio.run(run())


def test_an_unanswered_or_unverifiable_wait_wakes_at_its_deadline_as_before(tmp_path) -> None:
    async def run() -> None:
        async with _World("memory", tmp_path) as world:
            await world.run()
            # The registry's key changed (a restart without a keyring): the stored
            # review can't be verified, so the session waits for its deadline.
            world.checks._review_key = b"another key".ljust(32, b"-")
            await world.ack()
            assert await world.work() == 0 and await world.wake_ids() == ["1"]
            world.clock.now = world.end
            assert await world.work() == 1 and await world.wake_ids() == ["1"]
            await world.woke()

    asyncio.run(run())


def test_several_reviews_wake_only_once_every_question_settles(tmp_path) -> None:
    async def run() -> None:
        async with _World("memory", tmp_path, extra=True) as world:
            await world.run()
            await world.ack()
            assert await session_wakes.reconcile_session_wakes(world.app) == 0
            assert await world.wake_ids() == ["1"]
            stored = (await world.sessions.load_checkpoint("s"))["pending_wake"]["continuation"]
            await world.ack(OTHER_KEY)
            # Settled with an early attempt live: the pass reads no notice for it.
            reads = world.notices.reads
            await session_wakes.reconcile_session_wakes(world.app)
            assert world.notices.reads == reads
            # One read for every question the stored call names: their flags, in any store.
            listed = world.notices.list_notices_with_prefixes
            queries: list[list[str]] = []

            async def counted(prefixes, **options):
                queries.append(list(prefixes))
                return await listed(prefixes, **options)

            world.notices.list_notices_with_prefixes = counted
            reads, tool = world.notices.reads, KnowledgeReviewWaitTool(world.checks)
            assert await tool.may_wake_early(stored["arguments"], app=world.app)
            assert world.notices.reads == reads and len(queries) == 1
            world.notices.list_notices_with_prefixes = listed
            assert await world.wake_ids() == ["1", _EARLY_ID]
            assert await world.work() == 1
            await world.woke()

    asyncio.run(run())


def test_a_question_is_waited_on_while_open_and_raised_before_its_reviews_end(tmp_path) -> None:
    async def run() -> None:
        async with _World("memory", tmp_path) as world:
            tool, raised = KnowledgeReviewWaitTool(world.checks), world.flag.notice.raised_at

            async def settled(end) -> bool:
                review = review_token(world.checks._review_key, REF, end)
                return await tool.may_wake_early({"reviews": [review]}, app=world.app)

            # Open: waited on, also for a review sealed under another ask_wait.
            assert not await settled(world.end) and not await settled(raised + 2 * WAIT)
            # Open but raised after the review's window: a newer question replaced it.
            assert await settled(raised)
            await world.notices.resolve_notice(KEY)
            assert await settled(world.end)
            for arguments in ({}, {"reviews": "x"}, {"reviews": ["made-up"]}, {"reviews": []}):
                assert not await tool.may_wake_early(arguments, app=world.app)

    asyncio.run(run())


@pytest.mark.parametrize("step", ["before_close", "after_close", "after_delivery"])
def test_a_crash_at_each_step_of_an_early_wake_continues_the_session_once(
    step, tmp_path, monkeypatch
) -> None:
    from cayu.runtime import _session_wake_publication as publication
    from cayu.tasks import worker

    async def run() -> None:
        async with _World("memory", tmp_path) as world:
            await world.run()
            await world.notices.acknowledge_notice(KEY, 1, by="person")
            crashed = []

            def dying(call, before: str, after: str):
                async def step_(*args, **kwargs):
                    if step == before and not crashed:
                        crashed.append(step)
                        raise RuntimeError(step)
                    result = await call(*args, **kwargs)
                    if step == after and not crashed:
                        crashed.append(step)
                        raise RuntimeError(step)
                    return result

                return step_

            close = dying(publication.close_pending_wake, "before_close", "after_close")
            monkeypatch.setattr(publication, "close_pending_wake", close)
            complete = dying(worker.complete_managed_task, "after_delivery", "")
            monkeypatch.setattr(worker, "complete_managed_task", complete)
            # The process dies: no successor is made by the attempt itself.
            monkeypatch.setattr(session_wakes, "_successor", lambda task: None)
            await world.work()
            assert crashed == [step]
            monkeypatch.undo()
            asleep = "pending_wake" in await world.sessions.load_checkpoint("s")
            assert asleep is (step == "before_close")
            # The next pass gives the early wake another attempt, still before its deadline.
            world.clock.advance(60)
            await world.work()
            await world.woke()
            assert len(world.calls) == 4
            world.clock.now = world.end
            await world.work()
            assert len(world.calls) == 4

    asyncio.run(run())


def test_an_early_wake_racing_its_deadline_and_two_reconcilers_deliver_once(tmp_path) -> None:
    async def run() -> None:
        async with _World("sqlite", tmp_path) as world:
            await world.run()
            await world.notices.acknowledge_notice(KEY, 1, by="person")
            created = await asyncio.gather(
                *(session_wakes.reconcile_session_wakes(world.app) for _ in range(2))
            )
            assert sum(created) >= 1 and await world.wake_ids() == ["1", _EARLY_ID]
            # Both due at once, claimed by two workers.
            world.clock.now = world.end
            handled = await asyncio.gather(
                *(
                    run_task_worker_until_idle(world.app, world.tasks, _job, worker_id=f"w{n}")
                    for n in range(2)
                )
            )
            # The one that lost fails as a competing delivery does, and its successors
            # find the call answered.
            assert sum(idle.handled for idle in handled) >= 2
            world.clock.advance(7200)
            await world.work()
            await world.woke()
            assert len(world.calls) == 4
            assert all(
                t.status.value in {"completed", "failed"} for t in await world.tasks.list_tasks()
            )

    asyncio.run(run())


def test_a_task_owned_session_and_a_subagent_wake_early_under_their_task(tmp_path) -> None:
    async def run() -> None:
        async with _World("memory", tmp_path) as world:
            for name, agent in (("own", "reader"), ("fam", "parent")):
                job = {"session_id": f"s-{name}", "agent": agent}
                await world.tasks.create_task(TaskCreate(task_id=name, type="job", input=job))
            assert await world.work() == 2
            child = await _child(world.sessions, "s-fam")
            for job in ("own", "fam"):
                assert (await world.tasks.load_task(job)).worker_id is None
            await world.ack()
            assert await world.work() == 2 and world.clock.now < world.end
            await world.woke("s-own")
            await world.woke(child.id)
            [spawned] = _results(await world.sessions.load_transcript("s-fam"), "spawn")
            assert "done" in spawned.content
            for job in ("own", "fam"):
                assert (await world.tasks.load_task(job)).status is TaskStatus.COMPLETED
            world.clock.now = world.end
            await world.work()
            assert len(world.calls) == 8

    asyncio.run(run())


def test_an_interrupted_wait_is_not_woken_by_its_early_attempt(tmp_path) -> None:
    async def run() -> None:
        async with _World("memory", tmp_path) as world:
            await world.run()
            await world.ack()
            async for _ in world.app.interrupt_session(
                InterruptSessionRequest(session_id="s", reason="stop")
            ):
                pass
            await world.work()
            assert (await world.sessions.load("s")).status is SessionStatus.INTERRUPTED
            assert not _results(await world.sessions.load_transcript("s"), "read_2")
            assert len(world.calls) == 2

    asyncio.run(run())


def test_sleep_until_and_apps_without_the_tool_read_nothing_more(tmp_path, monkeypatch) -> None:
    async def run() -> None:
        async with _World("memory", tmp_path, sleeper=True) as world:
            loaded: list = []

            def spy(read):
                async def reading(key, **kwargs):
                    loaded.append(key)
                    return await read(key, **kwargs)

                return reading

            assert session_wakes._early_waker(world.app, "sleeper", "sleep_until") is None
            # A session asleep in sleep_until: no notice read, no early attempt looked up,
            # and the fast path doesn't even load it.
            await world.run("z", "sleeper")
            reads = world.notices.reads
            monkeypatch.setattr(world.tasks, "load_task", spy(world.tasks.load_task))
            await session_wakes.reconcile_session_wakes(world.app)
            assert world.notices.reads == reads and loaded
            assert not [key for key in loaded if key.endswith(f".{_EARLY_ID}")]
            loaded.clear()
            monkeypatch.setattr(world.sessions, "load", spy(world.sessions.load))
            await session_wakes._wake_early_sleepers(world.app)
            assert world.notices.reads == reads and loaded == []

        # Without the tool (ask_wait unset), a settled notice starts no sweep.
        app = CayuApp(notice_store=Counting(), task_store=InMemoryTaskStore(), enable_logging=False)
        assert app._early_wakes is None
        await app.raise_notice("k", "t")
        await app.acknowledge_notice("k", 1)
        await app.aclose()

    asyncio.run(run())


def _forge(first, attempt: int = session_wakes._EARLY + 1) -> TaskCreate:
    """An early attempt made by hand, as anything able to write tasks could."""

    deadline = first.input["deadline"]
    return TaskCreate(
        task_id=f"{first.id}.{attempt}",
        type=first.type,
        input={**first.input, "attempt": attempt, "retry_until": deadline},
    )


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("agent", ["sleeper", "reader"])
def test_an_early_attempt_its_tool_does_not_allow_now_leaves_the_call_asleep(
    agent, owned, tmp_path
) -> None:
    async def run() -> None:
        async with _World("memory", tmp_path, sleeper=True) as world:
            if owned:
                job = {"session_id": "s", "agent": agent}
                await world.tasks.create_task(TaskCreate(task_id="own", type="job", input=job))
                assert await world.work() == 1
            else:
                await world.run(agent=agent)
            tasks = await world.tasks.list_tasks()
            [first] = [task for task in tasks if task.type == SESSION_WAKE_TASK_TYPE]
            # sleep_until has no hook; the reader's question is still open.
            await world.tasks.create_task(_forge(first))
            assert await world.work() == 1
            forged = await world.tasks.load_task(f"{first.id}.{_EARLY_ID}")
            assert forged.status.value == "failed" and "NotDue" in str(forged.error)
            assert "pending_wake" in await world.sessions.load_checkpoint("s")
            assert await world.wake_ids() == ["1", _EARLY_ID]
            if agent == "reader":
                # Once answered, the next pass makes the next early attempt.
                await world.notices.acknowledge_notice(KEY, 1, by="person")
                world.clock.advance(60)
                assert await world.work() == 1 and world.clock.now < world.end
                await world.woke()
            else:
                world.clock.advance(3600)
                assert await world.work() == 1
                assert (await world.sessions.load("s")).status is SessionStatus.COMPLETED

    asyncio.run(run())


def test_settling_many_notices_sweeps_at_most_twice_and_others_not_at_all(
    tmp_path, monkeypatch
) -> None:
    async def run() -> None:
        async with _World("memory", tmp_path) as world:
            for n in range(3):
                await world.run(f"s{n}")
            queries = []
            query = world.sessions.query_pending_actions

            async def counting(request):
                queries.append(request)
                return await query(request)

            monkeypatch.setattr(world.sessions, "query_pending_actions", counting)
            await world.app.raise_notice("unrelated", "t")
            await world.app.acknowledge_notice("unrelated", 1)
            await _swept(world.app)
            assert queries == []
            for n in range(10):
                other = KnowledgeRevisionRef(entry_id=f"note-{n}", revision=1)
                await _ask(world.notices, other)
                await world.app.resolve_notice(
                    knowledge_flag_key(other, RECHECK_CANNOT_TELL_REASON)
                )
            await world.ack()
            assert 1 <= len(queries) <= 2
            # Every waiter on the question wakes once, through the worker.
            assert await world.work() == 3
            for n in range(3):
                await world.woke(f"s{n}")
            assert len(world.calls) == 12

    asyncio.run(run())


def test_a_question_settled_during_a_sweep_gets_a_sweep_after_it(tmp_path, monkeypatch) -> None:
    async def run() -> None:
        async with _World("memory", tmp_path) as world:
            await world.run()
            sweep, during = session_wakes._wake_early_sleepers, []

            async def sweeping(app):
                await sweep(app)
                if not during:
                    # Answered while this sweep runs, after it read the question.
                    during.append(await app.acknowledge_notice(KEY, 1, by="person"))

            monkeypatch.setattr(session_wakes, "_wake_early_sleepers", sweeping)
            other = KnowledgeRevisionRef(entry_id="note", revision=1)
            await _ask(world.notices, other)
            await world.app.resolve_notice(knowledge_flag_key(other, RECHECK_CANNOT_TELL_REASON))
            await _swept(world.app)
            # Before any worker pass: the sweep ran again and made the early attempt.
            assert during and await world.wake_ids() == ["1", _EARLY_ID]

    asyncio.run(run())


def test_the_wake_authority_lets_only_a_tool_with_the_hook_skip_the_deadline(tmp_path) -> None:
    from cayu.approvals.user_input import (
        PendingUserInput,
        UserInputResponse,
        session_wake_tool_result,
    )
    from cayu.runtime._recovery_coordinator import _require_wake_authority
    from cayu.sessions._checkpoint_mutations import SessionRuntimePublicationConflict

    async def run() -> None:
        async with _World("memory", tmp_path) as world:
            await world.run()
            checkpoint = await world.sessions.load_checkpoint("s")
            pending = PendingUserInput.model_validate(checkpoint["pending_wake"]["continuation"])
            answer = session_wake_tool_result(pending)
            response = UserInputResponse(session_id="s", input_id=pending.input_id, answer=answer)
            options = {"wake_delivery": True, "claimed": False, "now": world.clock.now}
            with pytest.raises(SessionRuntimePublicationConflict, match="not due"):
                _require_wake_authority(pending, response, **options, early=False)
            _require_wake_authority(pending, response, **options, early=True)

    asyncio.run(run())


def test_interrupting_a_sleep_until_session_reads_no_early_attempt(monkeypatch) -> None:
    from tests.core.test_sleep_until import _app as _sleep_app
    from tests.core.test_sleep_until import _run as _sleep

    async def run() -> None:
        clock = _Clock()
        tasks = InMemoryTaskStore(clock=clock)
        app = _sleep_app(InMemorySessionStore(), tasks, clock, arguments={"duration_seconds": 60})
        try:
            await _sleep(app, "z")
            loaded, load = [], tasks.load_task

            async def loading(task_id, **kwargs):
                loaded.append(task_id)
                return await load(task_id, **kwargs)

            monkeypatch.setattr(tasks, "load_task", loading)
            request = InterruptSessionRequest(session_id="z", reason="stop")
            async for _ in app.interrupt_session(request):
                pass
            assert app._early_wakes is None and loaded
            assert not [task_id for task_id in loaded if task_id.endswith(f".{_EARLY_ID}")]
        finally:
            await app.aclose()

    asyncio.run(run())
