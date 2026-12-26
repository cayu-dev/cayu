"""Exercise standing peer delivery through real model turns and task claims."""

import asyncio
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu._resource_access_binding import ResourceExecutionBinding
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.evals import ScriptedModelProvider
from cayu.knowledge.access import session_knowledge_labels
from cayu.messages import ToolResultPart
from cayu.providers import ModelStreamEvent
from cayu.resource_access import ResourceAccessPolicy, encode_grant, execution_access
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope
from cayu.standing import StandingScope, register_standing_agent
from cayu.standing_deployment import _load_session_no_write
from cayu.storage import SQLiteSessionStore, SQLiteTaskStepStore, SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStepStore,
    InMemoryTaskStore,
    TaskQuery,
    TaskStatus,
    run_task_worker_until_idle,
)
from cayu.tasks._managed_delivery import _TaskStepDeliveryOwner
from cayu.tasks.session_wakes import SESSION_WAKE_TASK_TYPE
from cayu.tasks.steps import TaskSteps
from cayu.tools import SleepUntilTool
from cayu.tools.base import ToolContext
from cayu.tools.peer import peer_message_tool

SCOPE = StandingScope("tasks", "sessions", "operator", "team")
THREAD = "reviews"
ARGS = {"text": "Please check the result."}
DONE = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]


class _Script(ScriptedModelProvider):
    @property
    def execution_profile_identity(self):
        return ExecutionProfileBehaviorIdentity(
            name=self.name, behavior_version="1", implementation_version="1"
        )


def _send():
    return [
        ModelStreamEvent.tool_call(name="send_peer_message", arguments=ARGS, id="send"),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


class Team:
    def __init__(self, batches, db=None, *, sleep=False):
        if db is None:
            sessions, self.tasks, steps = (
                InMemorySessionStore(),
                InMemoryTaskStore(),
                InMemoryTaskStepStore(),
            )
            owned = ()
        else:
            sessions, self.tasks, steps = (
                SQLiteSessionStore(db),
                SQLiteTaskStore(db),
                SQLiteTaskStepStore(db),
            )
            owned = (sessions, self.tasks, steps)
        self.app = CayuApp(
            session_store=sessions,
            task_store=self.tasks,
            task_step_store=steps,
            owned_resources=owned,
            enable_logging=False,
        )
        self.app.register_provider(_Script(batches), default=True)
        self.tool = peer_message_tool(
            self.app, scope=SCOPE, sender="writer", recipient="reader", thread_key=THREAD
        )
        self.app.register_agent(
            AgentSpec(name="writer", model="local"),
            tools=[self.tool, *([SleepUntilTool()] if sleep else [])],
        )
        self.app.register_agent(AgentSpec(name="reader", model="local"))
        self.sender, self.peer = (
            register_standing_agent(self.app, name, scope=SCOPE, defer_seconds=1)
            for name in ("writer", "reader")
        )
        self.tool.bind(sender=self.sender, recipient=self.peer)

    async def work(self, agent):
        await run_task_worker_until_idle(
            self.app,
            self.tasks,
            agent.handler,
            worker_id=agent.agent_name,
            query=agent.query,
            max_tasks=1,
        )

    async def send(self, event="start", *, labels=None, thread=THREAD):
        sid = self.sender.session_id(thread)
        sessions = self.app.session_store
        cursor = (
            0 if await sessions.load(sid) is None else await sessions.load_transcript_cursor(sid)
        )
        with session_knowledge_labels(labels or {}):
            task = await self.sender.enqueue(
                self.app, thread_key=thread, event_id=event, text="start"
            )
        await self.work(self.sender)
        transcript = await sessions.load_transcript_snapshot(sid)
        fresh = [
            (record.interaction_id, part)
            for record in transcript.records
            if record.index >= cursor
            for part in record.message.content
            if isinstance(part, ToolResultPart) and part.tool_name == self.tool.name
        ]
        assert len(fresh) == 1, "expected one new peer result"
        [(interaction_id, result)] = fresh
        if not result.is_error:
            row = await self.tasks.load_task(task.id)
            assert row and row.status == TaskStatus.COMPLETED
            assert row.result and row.result["interaction_id"] == interaction_id
        return result


def test_reader_opens_between_absent_snapshot_and_first_task_page():
    async def scenario():
        team = Team([_send(), DONE, DONE])
        async with team.app:
            initial = await team.peer.enqueue(
                team.app, thread_key=THREAD, event_id="initial", text="start"
            )
            reader_context = copy_context()
            listed = team.tasks.list_tasks
            opened = False

            async def interleave(query):
                nonlocal opened
                if query.type == team.peer.task_type.name and not opened:
                    assert await team.app.session_store.load(team.peer.session_id(THREAD)) is None
                    opened = True
                    # Run the reader independently of the writer's tool invocation.
                    await asyncio.create_task(team.work(team.peer), context=reader_context)
                return await listed(query)

            with patch.object(team.tasks, "list_tasks", interleave):
                receipt = await team.send()
            assert opened and not receipt.is_error, receipt.content
            assert receipt.structured["status"] == "accepted"
            [writer] = await listed(team.sender.query)
            assert writer.status == TaskStatus.COMPLETED
            rows = {row.id: row for row in await listed(team.peer.query)}
            assert set(rows) == {initial.id, receipt.structured["task_id"]}
            assert rows[initial.id].status == TaskStatus.COMPLETED
            message = rows[receipt.structured["task_id"]]
            assert message.status == TaskStatus.PENDING
            assert message.input["event_id"] == receipt.structured["event_id"]
            assert message.input["text"] == ARGS["text"]

    asyncio.run(scenario())


@asynccontextmanager
async def _reader_between_turns(team):
    await team.peer.enqueue(team.app, thread_key=THREAD, event_id="initial", text="start")
    await team.work(team.peer)
    second = await team.peer.enqueue(team.app, thread_key=THREAD, event_id="second", text="next")
    pending_page = await team.tasks.list_tasks(team.peer.query)
    paused = asyncio.get_running_loop().create_future()
    release = asyncio.Event()
    acknowledge = _TaskStepDeliveryOwner.acknowledge_preparation

    async def hold(owner, election, preparation):
        claim = owner.step_claim
        if claim and claim.task_id == second.id:
            paused.set_result(claim)
            await release.wait()
        return await acknowledge(owner, election, preparation)

    with patch.object(_TaskStepDeliveryOwner, "acknowledge_preparation", hold):
        reader = asyncio.create_task(team.work(team.peer))

        async def finish():
            release.set()
            await reader

        try:
            await asyncio.wait({paused, reader}, return_when=asyncio.FIRST_COMPLETED)
            assert paused.done()
            claim = paused.result()
            steps = TaskSteps(team.app.task_step_store, second.id)
            stored = await steps.claim(claim.step)
            assert stored and stored.token == claim.token
            assert await steps.load(claim.step) is None
            live = await team.tasks.load_task(second.id)
            assert live and live.status == TaskStatus.CLAIMED
            yield live, pending_page, finish
        finally:
            await finish()


@pytest.mark.parametrize("window", ["claimed", "stale_pending", "published_during_lookup"])
def test_reader_election_still_requires_the_previous_turn(window):
    async def scenario():
        team = Team([DONE, _send(), DONE, DONE, DONE])
        async with team.app:
            async with _reader_between_turns(team) as (live, pending_page, finish):
                listed = team.tasks.list_tasks
                preparing = team.tool._reader_preparing
                scans = []

                async def observe(*args):
                    if window == "published_during_lookup":
                        await finish()
                    return await preparing(*args)

                async def pages(query):
                    page = await listed(query)
                    if query.type == team.peer.task_type.name:
                        if window == "stale_pending" and not scans:
                            page = pending_page
                        assert page[0].id == live.id
                        scans.append(page[0].status)
                    return page

                with (
                    patch.object(team.tasks, "list_tasks", pages),
                    patch.object(team.tool, "_reader_preparing", observe),
                ):
                    receipt = await team.send()
                assert not receipt.is_error, receipt.content
                assert receipt.structured["status"] == "accepted"
                assert scans == [
                    TaskStatus.PENDING if window == "stale_pending" else TaskStatus.CLAIMED,
                    TaskStatus.COMPLETED
                    if window == "published_during_lookup"
                    else TaskStatus.CLAIMED,
                ]
                prior_ids = {task.id for task in pending_page}
                [message] = [
                    row for row in await listed(team.peer.query) if row.id not in prior_ids
                ]
                assert message.id == receipt.structured["task_id"]
                assert message.input["event_id"] == receipt.structured["event_id"]
                assert message.status == TaskStatus.PENDING
            second = await team.tasks.load_task(live.id)
            assert second and second.status == TaskStatus.COMPLETED and second.result
            await team.work(team.peer)
            delivered = await team.tasks.load_task(message.id)
            assert delivered and delivered.status == TaskStatus.COMPLETED and delivered.result
            assert delivered.result["admitted_run_epoch"] > second.result["released_run_epoch"]

    asyncio.run(scenario())


def test_incomplete_reader_election_cannot_authorize_delivery():
    async def scenario():
        team = Team([DONE, _send(), DONE, DONE])
        async with team.app, _reader_between_turns(team) as (live, pending_page, _):

            async def check():
                return await team.tool._turn(team.peer, {}, sending=False)

            snapshot = await team.tool._interaction(team.peer, {})
            assert snapshot is not None
            instance, interaction, epoch = snapshot
            assert epoch is not None
            assert await check() == instance
            with pytest.raises(ResourceAccessDenied):
                await team.tool._turn(team.peer, {}, sending=True)
            original_claim = TaskSteps.claim
            observed = False

            async def lost_claim(steps, key):
                nonlocal observed
                claim = await original_claim(steps, key)
                if claim and claim.task_id == live.id:
                    if observed:
                        return None
                    observed = True
                return claim

            with patch.object(TaskSteps, "claim", lost_claim), pytest.raises(ResourceAccessDenied):
                await check()
            assert observed
            for change in (
                {"status": TaskStatus.PENDING, "worker_id": None},
                {"status": TaskStatus.COMPLETED},
                {"status_reason": "cancellation_requested"},
                {"lease_expires_at": live.created_at},
                {"worker_id": "replacement"},
                {"claim_generation": live.claim_generation + 1},
                {"assigned_agent_name": "other"},
            ):
                with (
                    patch.object(
                        team.tasks, "load_task", return_value=live.model_copy(update=change)
                    ),
                    pytest.raises(ResourceAccessDenied),
                ):
                    await check()
            for snapshot in (
                ("replacement", interaction, epoch),
                (instance, "unrelated", epoch),
                (instance, interaction, epoch + 1),
                (instance, interaction, None),
            ):
                with (
                    patch.object(team.tool, "_interaction", return_value=snapshot),
                    pytest.raises(ResourceAccessDenied),
                ):
                    await check()

            listed = team.tasks.list_tasks

            async def without_predecessor(query):
                if query.type == team.peer.task_type.name:
                    return [live]
                return await listed(query)

            with patch.object(team.tasks, "list_tasks", without_predecessor):
                assert (await team.send()).is_error
            assert {row.id for row in await listed(team.peer.query)} == {
                row.id for row in pending_page
            }

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["missing", "instance", "labels", "root", "checkpoint"])
def test_reader_refresh_requires_the_elected_standing_interaction(change):
    async def scenario():
        team = Team([DONE, _send(), DONE])
        async with team.app:
            initial = await team.peer.enqueue(
                team.app, thread_key=THREAD, event_id="initial", text="start"
            )
            await team.work(team.peer)
            reads = 0

            async def snapshot(app, sid):
                nonlocal reads
                current = await _load_session_no_write(app, sid)
                if sid != team.peer.session_id(THREAD):
                    return current
                reads += 1
                if reads == 1 or change == "missing":
                    return None
                session, checkpoint = current
                if change == "checkpoint":
                    return session, None
                updates = {
                    "instance": {"instance_id": "replacement"},
                    "labels": {"labels": {"project": "other"}},
                    "root": {"parent_session_id": "other"},
                }
                return session.model_copy(update=updates[change]), checkpoint

            with patch("cayu.tools.peer._load_session_no_write", snapshot):
                assert (await team.send()).is_error
            assert reads == 2
            [reader] = await team.tasks.list_tasks(team.peer.query)
            assert reader.id == initial.id and reader.status == TaskStatus.COMPLETED

    asyncio.run(scenario())


def test_send_cannot_reuse_a_prior_receipt_when_the_writer_did_not_run():
    async def scenario():
        team = Team([_send(), DONE])
        async with team.app:
            assert not (await team.send()).is_error
            with (
                patch.object(team, "work"),
                pytest.raises(AssertionError, match="one new peer result"),
            ):
                await team.send("again")

    asyncio.run(scenario())


def test_lost_reply_exact_retry_and_distinct_identical_messages():
    async def scenario():
        team = Team([_send(), DONE, DONE, _send(), DONE, DONE])
        async with team.app:
            create = team.app.create_task_operation
            run = team.tool.run
            replies, retries = [], []

            async def lose_one(request, operation):
                row = await create(request, operation)
                if row.type == team.peer.task_type.name:
                    replies.append(row.id)
                    if len(replies) == 1:
                        raise ConnectionError("lost reply")
                return row

            async def replay(ctx, args):
                result = await run(ctx, args)
                with pytest.raises(ResourceAccessDenied):
                    await run(ctx, {"text": "different"})
                retries.append(await run(ctx, args))
                assert result == retries[-1]
                return result

            labels = {"project": "blue"}
            with (
                patch.object(team.app, "create_task_operation", lose_one),
                patch.object(team.tool, "run", replay),
            ):
                first = await team.send(labels=labels)
                assert not first.is_error, first.content
                assert first.structured["status"] == "accepted"
                [row] = await team.tasks.list_tasks(team.peer.query)
                assert row.status == TaskStatus.PENDING
                assert (
                    row.id
                    == first.structured["task_id"]
                    == team.peer.task_id(first.structured["event_id"])
                )
                assert row.invocation.access_labels == labels
                assert replies == [row.id] * 3
                await team.work(team.peer)
                second = await team.send("again", labels=labels)
                assert not second.is_error, second.content
                assert second.structured["event_id"] != first.structured["event_id"]
                assert len(retries) == 2
                await team.work(team.peer)
            rows = await team.tasks.list_tasks(team.peer.query)
            assert len(rows) == 2 and all(t.status == TaskStatus.COMPLETED for t in rows)
            assert {t.input["text"] for t in rows} == {ARGS["text"]}
            assert len({t.result["completion_event_id"] for t in rows if t.result}) == 2
            assert len({t.result["session_instance_id"] for t in rows if t.result}) == 1
            recipient = await team.app.session_store.load(team.peer.session_id(THREAD))
            assert recipient and recipient.labels == labels

    asyncio.run(scenario())


def test_fixed_registration_and_no_fabricated_or_misdirected_sends():
    async def scenario():
        team = Team([_send(), DONE])
        async with team.app:
            with pytest.raises(ValueError):
                team.tool.bind(sender=team.sender, recipient=team.peer)
            ctx = ToolContext(session_id=team.sender.session_id(THREAD))
            with pytest.raises(ResourceAccessDenied):
                await team.tool.run(ctx, ARGS)
            for args in (
                {"text": " "},
                {**ARGS, "recipient": "other"},
                {**ARGS, "thread": "other"},
            ):
                assert (await team.tool.run(ctx, args)).is_error
            other = peer_message_tool(
                team.app, scope=SCOPE, sender="writer", recipient="reader", thread_key=THREAD
            )
            with pytest.raises(ResourceAccessDenied):
                other.bind(
                    sender=team.sender,
                    recipient=replace(team.peer, scope=replace(SCOPE, caller_scope="elsewhere")),
                )
            assert (await team.send(thread="other")).is_error
            assert not await team.tasks.list_tasks(team.peer.query)

    asyncio.run(scenario())


@pytest.mark.parametrize("direct", ["writer", "reader"])
def test_canonical_session_id_does_not_prove_standing_admission(direct):
    async def scenario():
        team = Team([_send(), DONE] if direct == "writer" else [DONE, _send(), DONE])
        async with team.app:
            agent = team.sender if direct == "writer" else team.peer
            request = RunRequest(
                agent_name=direct,
                session_id=agent.session_id(THREAD),
                messages=[Message.text("user", "start")],
            )
            async for _ in team.app.run(request):
                pass
            if direct == "reader":
                assert (await team.send()).is_error
            transcript = await team.app.session_store.load_transcript(
                team.sender.session_id(THREAD)
            )
            [result] = [p for m in transcript for p in m.content if isinstance(p, ToolResultPart)]
            assert result.is_error
            assert not await team.tasks.list_tasks(team.peer.query)

    asyncio.run(scenario())


def test_delivery_survives_sqlite_reopen(tmp_path):
    async def scenario():
        db = tmp_path / "team.db"
        team = Team([_send(), DONE], db)
        async with team.app:
            receipt = await team.send()
            assert not receipt.is_error, receipt.content
        reopened = Team([DONE], db)
        async with reopened.app:
            await reopened.work(reopened.peer)
            [row] = await reopened.tasks.list_tasks(reopened.peer.query)
            assert row.status == TaskStatus.COMPLETED and row.result
            assert row.result["event_id"] == receipt.structured["event_id"]
            assert row.result["session_id"] == reopened.peer.session_id(THREAD)

    asyncio.run(scenario())


def test_live_invocation_cannot_switch_access_or_stores():
    class Policy(ResourceAccessPolicy):
        authority = "example"

        async def resolve(self, subject):
            rules = (SessionAccessRule(allow_all=True),)
            return SessionAccessScope(
                read=rules, create=rules, execute=rules, inspect_state=rules, modify=rules
            )

    async def scenario():
        team = Team([_send(), DONE])
        policy = Policy()
        async with team.app:
            binding = ResourceExecutionBinding(
                authority=policy.authority,
                subject="member",
                admitted_json=encode_grant(await policy.resolve("member")),
            )
            run = team.tool.run
            refused = []

            async def check(ctx, args):
                async with execution_access(binding, policy, {}):
                    with pytest.raises(ResourceAccessDenied):
                        await run(ctx, args)
                with (
                    session_knowledge_labels({"extra": "label"}),
                    pytest.raises(ResourceAccessDenied),
                ):
                    await run(ctx, args)
                with (
                    patch.object(team.app, "_task_step_store", InMemoryTaskStepStore()),
                    pytest.raises(ResourceAccessDenied),
                ):
                    await run(ctx, args)
                assert not await team.tasks.list_tasks(team.peer.query)
                refused.append(True)
                return await run(ctx, args)

            with patch.object(team.tool, "run", check):
                result = await team.send()
                assert not result.is_error and refused == [True]

    asyncio.run(scenario())


def test_preflight_failure_after_a_send_is_not_an_acknowledgement():
    async def scenario():
        team = Team([_send(), DONE])
        async with team.app:
            run = team.tool.run
            checked = []

            async def retry(ctx, args):
                result = await run(ctx, args)
                listed = team.tasks.list_tasks
                failed = False

                async def refuse_once(query):
                    nonlocal failed
                    if query.type == team.peer.task_type.name and not failed:
                        failed = True
                        raise ConnectionError("recipient preflight failed")
                    return await listed(query)

                with (
                    patch.object(team.tasks, "list_tasks", refuse_once),
                    patch.object(team.app, "create_task_operation") as create,
                ):
                    with pytest.raises(ConnectionError):
                        await run(ctx, args)
                    assert failed
                    create.assert_not_called()
                checked.append(True)
                return result

            with patch.object(team.tool, "run", retry):
                result = await team.send()
                assert not result.is_error and checked == [True]
            assert len(await team.tasks.list_tasks(team.peer.query)) == 1

    asyncio.run(scenario())


def test_pending_recipient_with_different_labels_is_not_a_route():
    async def scenario():
        team = Team([_send(), DONE])
        async with team.app:
            with session_knowledge_labels({"project": "other"}):
                old = await team.peer.enqueue(
                    team.app, thread_key=THREAD, event_id="old", text="pending"
                )
            assert (await team.send(labels={"project": "blue"})).is_error
            assert await team.tasks.list_tasks(team.peer.query) == [old]

    asyncio.run(scenario())


def test_woken_sender_keeps_original_standing_authority():
    async def scenario():
        pause = [
            ModelStreamEvent.tool_call(
                name="sleep_until", arguments={"duration_seconds": 1}, id="wait"
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        team = Team([pause, _send(), DONE], sleep=True)
        async with team.app:
            await team.sender.enqueue(team.app, thread_key=THREAD, event_id="start", text="start")
            await team.work(team.sender)
            assert not await team.tasks.list_tasks(team.peer.query)
            query = TaskQuery(type=SESSION_WAKE_TASK_TYPE)
            [wake] = await team.tasks.list_tasks(query)
            assert wake.available_at
            await asyncio.sleep(max(0, (wake.available_at - datetime.now(UTC)).total_seconds()))
            await run_task_worker_until_idle(
                team.app,
                team.tasks,
                team.sender.handler,
                worker_id="wake",
                query=query,
                max_tasks=1,
            )
            [message] = await team.tasks.list_tasks(team.peer.query)
            assert message.input["text"] == ARGS["text"]

    asyncio.run(scenario())
