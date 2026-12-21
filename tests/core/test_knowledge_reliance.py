"""A call that waits for approval keeps a record of the knowledge it rests on."""

from __future__ import annotations

import asyncio
from contextlib import aclosing

import pytest

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.context.base import DefaultContextPolicy
from cayu.context.footprints import RequestFootprintConfig
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge.records import KnowledgeEntry
from cayu.knowledge.reliance import (
    KNOWLEDGE_RELIANCE_CHECKPOINT_KEY,
    KnowledgeReliance,
    knowledge_reliance_from_checkpoint,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.usage import KnowledgeShown, record_knowledge_lookup
from cayu.messages import MessageRole
from cayu.providers import ModelStreamEvent
from cayu.sessions import PendingActionQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.knowledge import ReadKnowledgeTool

SCOPE = KnowledgeAccessScope.privileged()


class IssueRefund(Tool):
    spec = ToolSpec(
        name="issue_refund",
        description="Refund an order.",
        input_schema={"type": "object", "properties": {"order": {"type": "string"}}},
        effect=ToolEffect.EXTERNAL,
        max_terminal_payload_bytes=1024,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="Refunded.")


class LookUpPolicy(Tool):
    """Reads the guidance itself and shows it, recording nothing."""

    spec = ToolSpec(
        name="look_up_policy",
        description="Look up the refund policy.",
        input_schema={"type": "object"},
        max_terminal_payload_bytes=1024,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        entry = await ctx.knowledge_store.get_entry("guidance", access_scope=SCOPE)
        return ToolResult(content=entry.text)


class Delegate(Tool):
    """Reads the guidance itself, records nothing, and hands it to a child to act on."""

    spec = ToolSpec(
        name="delegate",
        description="Have a helper do the refund.",
        input_schema={"type": "object"},
        max_terminal_payload_bytes=1024,
    )
    runs_agents = ("pricing",)

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        entry = await ctx.knowledge_store.get_entry("guidance", access_scope=SCOPE)
        await ctx.agents.run("pricing", f"Refund it, child. Note: {entry.text}")
        return ToolResult(content="Handed over.")


class NotesContext(DefaultContextPolicy):
    """An application's own policy that adds the guidance to the context, recording nothing."""

    async def build(self, request):
        messages = await super().build(request)
        entry = await request.knowledge_store.get_entry("guidance", access_scope=SCOPE)
        return [*messages, Message.text("user", f"Note: {entry.text}")]


class ReportingContext(DefaultContextPolicy):
    """One that adds the guidance and records that it showed it."""

    async def build(self, request):
        messages = await super().build(request)
        store = request.reported_knowledge_store()
        entry = await store.get_entry("guidance", access_scope=SCOPE)
        await record_knowledge_lookup(
            None, shown=[KnowledgeShown(entry.id, entry.revision, "text")], store=store
        )
        return [*messages, Message.text("user", f"Note: {entry.text}")]


READ = ("read_knowledge", {"entry_id": "guidance"})
LOOK_UP = ("look_up_policy", {})
REFUND = ("issue_refund", {"order": "order-1"})
REFUND_AGAIN = ("issue_refund", {"order": "order-2"})


def _scripted(calls):
    def respond(request):
        done = sum(message.role == MessageRole.ASSISTANT for message in request.messages)
        if done >= len(calls):
            return [ModelStreamEvent.completed({"finish_reason": "stop"})]
        name, arguments = calls[done]
        return [
            ModelStreamEvent.tool_call(id=f"call-{done}", name=name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    return respond


class Work:
    def __init__(
        self,
        sessions,
        calls,
        *,
        knowledge=None,
        with_store=True,
        context_policy=None,
        respond=None,
        notices=None,
        **app_options,
    ):
        self.sessions = sessions
        self.knowledge = knowledge or InMemoryKnowledgeStore(access_scope=SCOPE)
        self.app = CayuApp(
            session_store=sessions,
            notice_store=notices,
            request_footprint=RequestFootprintConfig(
                fingerprint_key_id="test-memory-key",
                fingerprint_key="knowledge-reliance-test-key-material",
            ),
            enable_logging=False,
            **app_options,
        )
        self.app.register_provider(
            ScriptedModelProvider(response_factory=respond or _scripted(calls)), default=True
        )
        self.app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                knowledge_store=self.knowledge if with_store else None,
                knowledge_access_scope=SCOPE if with_store else None,
            ),
            default=True,
        )
        self.app.register_agent(
            AgentSpec(name="pricing", model="model"),
            tools=[ReadKnowledgeTool(), LookUpPolicy(), IssueRefund(), Delegate()],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["issue_refund"]),
            context_policy=context_policy,
        )

    async def start(self) -> None:
        entry = KnowledgeEntry(id="guidance", text="Give 10%.")
        await self.knowledge.create_entry(entry, access_scope=SCOPE)
        request = RunRequest(
            agent_name="pricing", session_id="work", messages=[Message.text("user", "Refund it")]
        )
        async with aclosing(self.app.run(request)) as stream:
            _ = [event async for event in stream]

    async def waiting(self):
        [action] = (
            await self.sessions.query_pending_actions(PendingActionQuery(session_id="work"))
        ).actions
        return action

    async def record(self) -> KnowledgeReliance | None:
        action = await self.waiting()
        checkpoint = await self.sessions.load_checkpoint("work")
        return knowledge_reliance_from_checkpoint(checkpoint, action.approval_id)

    async def approve(self) -> None:
        action = await self.waiting()
        request = ToolApprovalRequest(
            session_id="work",
            approval_id=action.approval_id,
            tool_round_id=action.round_id,
            tool_call_id=action.tool_call_id,
            decision=ToolApprovalDecision.APPROVE,
        )
        async with aclosing(self.app.resolve_tool_approval(request)) as stream:
            _ = [event async for event in stream]


def _run(work: Work, step):
    async def scenario():
        try:
            await work.start()
            return await step(work)
        finally:
            await work.app.aclose()

    return asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_waiting_call_records_the_revisions_it_was_shown_and_their_store(
    backend, tmp_path
) -> None:
    sessions = (
        InMemorySessionStore() if backend == "memory" else SQLiteSessionStore(tmp_path / "s.db")
    )
    work = Work(sessions, [READ, REFUND])

    async def step(work):
        action = await work.waiting()
        record = await work.record()
        return action, record, await work.knowledge.read_store_identity()

    action, record, identity = _run(work, step)
    assert record is not None and record.complete and record.incomplete_because == ()
    assert (record.approval_id, record.tool_call_id) == (action.approval_id, action.tool_call_id)
    [relied] = record.revisions
    assert (relied.entry_id, relied.revision, relied.store_id, relied.shown_as) == (
        "guidance",
        1,
        identity,
        ("text",),
    )


def test_the_record_outlives_the_process_that_wrote_it(tmp_path) -> None:
    path = tmp_path / "s.db"
    knowledge = InMemoryKnowledgeStore(access_scope=SCOPE)
    work = Work(SQLiteSessionStore(path), [READ, REFUND], knowledge=knowledge)
    written = _run(work, lambda work: work.record())

    async def reopened():
        sessions = SQLiteSessionStore(path)
        try:
            [action] = (
                await sessions.query_pending_actions(PendingActionQuery(session_id="work"))
            ).actions
            return knowledge_reliance_from_checkpoint(
                await sessions.load_checkpoint("work"), action.approval_id
            )
        finally:
            await sessions.close()

    assert asyncio.run(reopened()) == written


def test_a_tool_that_read_the_store_without_recording_it_leaves_the_record_incomplete() -> None:
    record = _run(Work(InMemorySessionStore(), [LOOK_UP, REFUND]), lambda work: work.record())
    assert record is not None and record.revisions == ()
    assert (record.complete, record.incomplete_because) == (False, ("unreported_read",))


def test_revisions_from_a_store_that_named_none_leave_the_record_incomplete() -> None:
    class Unnamed(InMemoryKnowledgeStore):
        async def read_store_identity(self) -> str:
            raise ConnectionError("the identity can't be read right now")

    work = Work(InMemorySessionStore(), [READ, REFUND], knowledge=Unnamed(access_scope=SCOPE))
    record = _run(work, lambda work: work.record())
    assert record is not None
    [relied] = record.revisions
    # Kept, so a reader can say what it was, but no store can be checked for it.
    assert (relied.entry_id, relied.store_id) == ("guidance", None)
    assert (record.complete, record.incomplete_because) == (False, ("store_unnamed",))


def test_a_context_policy_that_read_the_store_without_recording_it_leaves_a_gap() -> None:
    work = Work(InMemorySessionStore(), [REFUND], context_policy=NotesContext())
    record = _run(work, lambda work: work.record())
    assert record is not None and record.revisions == ()
    assert (record.complete, record.incomplete_because) == (False, ("unreported_read",))


def test_a_context_policy_that_records_what_it_shows_is_in_the_record() -> None:
    work = Work(InMemorySessionStore(), [REFUND], context_policy=ReportingContext())

    async def step(work):
        return await work.record(), await work.knowledge.read_store_identity()

    record, identity = _run(work, step)
    assert record is not None and record.complete
    [relied] = record.revisions
    assert (relied.entry_id, relied.store_id, relied.shown_as) == ("guidance", identity, ("text",))


def test_without_a_knowledge_store_there_is_no_record() -> None:
    work = Work(InMemorySessionStore(), [REFUND], with_store=False)

    async def step(work):
        checkpoint = await work.sessions.load_checkpoint("work")
        return KNOWLEDGE_RELIANCE_CHECKPOINT_KEY in checkpoint

    assert _run(work, step) is False


def test_each_approval_gets_its_own_record_and_an_old_one_is_not_another_calls() -> None:
    work = Work(InMemorySessionStore(), [READ, REFUND, REFUND_AGAIN])

    async def step(work):
        first = await work.record()
        await work.approve()
        second = await work.record()
        checkpoint = await work.sessions.load_checkpoint("work")
        return first, second, knowledge_reliance_from_checkpoint(checkpoint, first.approval_id)

    first, second, stale = _run(work, step)
    assert first is not None and second is not None
    assert first.approval_id != second.approval_id
    # The second call still rests on what was read before the first was approved.
    assert [relied.entry_id for relied in second.revisions] == ["guidance"]
    assert stale is None


def test_a_child_rests_on_what_its_parent_was_shown_before_it_began() -> None:
    def respond(request):
        # The parent reads the guidance and asks to refund; the child only asks.
        child = any(
            "child" in (getattr(part, "text", None) or "")
            for message in request.messages
            if message.role == MessageRole.USER
            for part in message.content
        )
        return _scripted([REFUND] if child else [READ, REFUND])(request)

    work = Work(InMemorySessionStore(), [], respond=respond)

    async def scenario():
        try:
            await work.knowledge.create_entry(KnowledgeEntry(id="guidance", text="Give 10%."))
            for session_id, parent, text in (
                ("parent", None, "Refund it"),
                ("work", "parent", "Refund it, child"),
            ):
                request = RunRequest(
                    agent_name="pricing",
                    session_id=session_id,
                    parent_session_id=parent,
                    messages=[Message.text("user", text)],
                )
                async with aclosing(work.app.run(request)) as stream:
                    _ = [event async for event in stream]
            return await work.record(), await work.knowledge.read_store_identity()
        finally:
            await work.app.aclose()

    record, identity = asyncio.run(scenario())
    assert record is not None and record.complete
    [relied] = record.revisions
    assert (relied.entry_id, relied.store_id, relied.session_id) == ("guidance", identity, "parent")


def test_a_parent_counts_up_to_the_child_and_a_lost_parent_leaves_a_gap() -> None:
    from types import SimpleNamespace

    from cayu.knowledge.reliance import knowledge_reliance

    def lookup(sequence, entry_id):
        payload = {
            "entry_ids": [],
            "shown_ids": [entry_id],
            "shown_revisions": [1],
            "shown_as": ["text"],
            "store_id": "c" * 32,
        }
        return SimpleNamespace(sequence=sequence, event=SimpleNamespace(payload=payload))

    sessions_by_id = {
        "root": SimpleNamespace(id="root", parent_session_id=None),
        "parent": SimpleNamespace(id="parent", parent_session_id="root"),
        "child": SimpleNamespace(id="child", parent_session_id="parent"),
        "orphan": SimpleNamespace(id="orphan", parent_session_id="gone"),
    }
    first_events = {"parent": 4, "child": 10, "orphan": 20}
    lookups = {
        "root": [lookup(2, "root-before"), lookup(6, "root-after-parent")],
        "parent": [lookup(5, "parent-before"), lookup(12, "parent-after-child")],
        "child": [lookup(11, "child-own")],
        "orphan": [lookup(21, "orphan-own")],
    }

    class Events:
        async def query_events(self, query):
            if query.event_type is None:
                return [SimpleNamespace(sequence=first_events[query.session_id])]
            if query.after_sequence is not None:
                return []
            return [
                record
                for record in lookups[query.session_id]
                if query.before_sequence is None or record.sequence < query.before_sequence
            ]

        async def load(self, session_id):
            return sessions_by_id.get(session_id)

    def reliance(session_id):
        return asyncio.run(
            knowledge_reliance(
                Events(),
                session=sessions_by_id[session_id],
                approval_id="approval",
                tool_call_id="call",
            )
        )

    record = reliance("child")
    assert [(r.entry_id, r.session_id) for r in record.revisions] == [
        ("child-own", "child"),
        ("parent-before", "parent"),
        ("root-before", "root"),
    ]
    assert record.complete and record.through_sequence == 11
    orphan = reliance("orphan")
    assert [r.entry_id for r in orphan.revisions] == ["orphan-own"]
    assert orphan.incomplete_because == ("inherited",)


def test_a_malformed_lookup_names_no_revision_and_an_unnamed_store_is_kept_as_unknown() -> None:
    from types import SimpleNamespace

    from cayu.knowledge.reliance import knowledge_reliance

    store_id = "b" * 32
    payloads = [
        {
            "entry_ids": [],
            "shown_ids": ["a", 7],
            "shown_revisions": [1, 1],
            "shown_as": ["text", "text"],
            "store_id": store_id,
        },
        {
            "entry_ids": [],
            "shown_ids": ["a"],
            "shown_revisions": [1],
            "shown_as": ["preview"],
            "store_id": store_id,
        },
        {
            "entry_ids": [],
            "shown_ids": ["b"],
            "shown_revisions": [0],
            "shown_as": ["text"],
            "store_id": store_id,
        },
        {
            "entry_ids": [],
            "shown_ids": ["c"],
            "shown_revisions": [2],
            "shown_as": ["seen"],
            "store_id": store_id,
        },
    ]

    class Events:
        async def query_events(self, query):
            if query.after_sequence is not None:
                return []
            return [
                SimpleNamespace(sequence=index + 1, event=SimpleNamespace(payload=payload))
                for index, payload in enumerate(payloads)
            ]

    record = asyncio.run(
        knowledge_reliance(
            Events(),
            session=SimpleNamespace(id="s", parent_session_id=None),
            approval_id="approval",
            tool_call_id="call",
        )
    )
    [relied] = record.revisions
    assert (relied.entry_id, relied.store_id, relied.shown_as) == (
        "a",
        store_id,
        ("text", "preview"),
    )
    assert record.complete and record.through_sequence == 4
    # A lookup from before lookups named revisions says something was read, not what.
    payloads.append({"namespace": "default", "entry_ids": ["guidance"]})
    legacy = asyncio.run(
        knowledge_reliance(
            Events(),
            session=SimpleNamespace(id="s", parent_session_id=None),
            approval_id="approval",
            tool_call_id="call",
        )
    )
    assert (legacy.complete, legacy.incomplete_because) == (False, ("revision_unnamed",))


def test_a_recall_source_that_takes_the_store_leaves_a_gap_and_one_that_reports_none() -> None:
    from tests.core.test_automatic_recall_sources import _policy, _registration
    from tests.core.test_recall import _StaticRecallSource

    def policy(take):
        async def factory(context):
            # An opaque record: nothing in it names a kept revision.
            store = context.knowledge_store if take else context.reported_knowledge_store()
            await store.get_entry("guidance", access_scope=SCOPE)
            return _StaticRecallSource(
                name="enterprise", channel="enterprise_lexical", record_id="enterprise-1"
            )

        return _policy(_registration(factory))

    taken = _run(
        Work(InMemorySessionStore(), [REFUND], context_policy=policy(True)),
        lambda work: work.record(),
    )
    assert taken is not None
    assert (taken.complete, taken.incomplete_because) == (False, ("unreported_read",))
    reported = _run(
        Work(InMemorySessionStore(), [REFUND], context_policy=policy(False)),
        lambda work: work.record(),
    )
    assert reported is not None and reported.complete


def test_a_fork_rests_on_what_its_source_was_shown() -> None:
    from cayu.sessions.requests import ForkSessionRequest

    work = Work(InMemorySessionStore(), [], respond=_fork_respond)

    async def scenario():
        try:
            await work.knowledge.create_entry(KnowledgeEntry(id="guidance", text="Give 10%."))
            source = RunRequest(
                agent_name="pricing", session_id="source", messages=[Message.text("user", "Look")]
            )
            async with aclosing(work.app.run(source)) as stream:
                _ = [event async for event in stream]
            async with aclosing(
                work.app.fork_session(
                    ForkSessionRequest(source_session_id="source", session_id="work")
                )
            ) as stream:
                _ = [event async for event in stream]
            resume = ResumeRequest(session_id="work", messages=[Message.text("user", "Refund it")])
            async with aclosing(work.app.resume(resume)) as stream:
                _ = [event async for event in stream]
            return await work.record()
        finally:
            await work.app.aclose()

    record = asyncio.run(scenario())
    assert record is not None and record.complete
    [relied] = record.revisions
    assert (relied.entry_id, relied.session_id) == ("guidance", "source")


def _fork_respond(request):
    # After the last user message: the source reads, the fork asks to refund.
    last_user = max(
        index for index, message in enumerate(request.messages) if message.role == MessageRole.USER
    )
    if any(message.role == MessageRole.ASSISTANT for message in request.messages[last_user:]):
        return [ModelStreamEvent.completed({"finish_reason": "stop"})]
    name, arguments = REFUND if last_user > 0 else READ
    return [
        ModelStreamEvent.tool_call(id=f"call-{last_user}", name=name, arguments=arguments),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def test_a_fork_whose_source_was_deleted_says_what_it_inherited_is_unknown() -> None:
    from cayu.runtime.session_closure import SessionClosureChildPolicy
    from cayu.sessions.requests import ForkSessionRequest

    work = Work(InMemorySessionStore(), [], respond=_fork_respond)

    async def scenario():
        try:
            await work.knowledge.create_entry(KnowledgeEntry(id="guidance", text="Give 10%."))
            source = RunRequest(
                agent_name="pricing", session_id="source", messages=[Message.text("user", "Look")]
            )
            async with aclosing(work.app.run(source)) as stream:
                _ = [event async for event in stream]
            fork = ForkSessionRequest(source_session_id="source", session_id="work")
            async with aclosing(work.app.fork_session(fork)) as stream:
                _ = [event async for event in stream]
            await work.app.delete_session("source", child_policy=SessionClosureChildPolicy.DETACH)
            assert (await work.sessions.load("work")).parent_session_id is None
            resume = ResumeRequest(session_id="work", messages=[Message.text("user", "Refund it")])
            async with aclosing(work.app.resume(resume)) as stream:
                _ = [event async for event in stream]
            return await work.record()
        finally:
            await work.app.aclose()

    record = asyncio.run(scenario())
    assert record is not None
    assert (record.complete, record.incomplete_because) == (False, ("inherited",))


def test_a_revision_both_parent_and_child_were_shown_names_the_parent() -> None:
    from types import SimpleNamespace

    from cayu.knowledge.reliance import knowledge_reliance

    def lookup(sequence):
        payload = {
            "entry_ids": [],
            "shown_ids": ["guidance"],
            "shown_revisions": [1],
            "shown_as": ["text"],
            "store_id": "d" * 32,
        }
        return SimpleNamespace(sequence=sequence, event=SimpleNamespace(payload=payload))

    sessions_by_id = {
        "parent": SimpleNamespace(id="parent", parent_session_id=None, metadata={}),
        "child": SimpleNamespace(id="child", parent_session_id="parent", metadata={}),
    }
    lookups = {"parent": [lookup(3)], "child": [lookup(9)]}

    class Events:
        async def query_events(self, query):
            if query.event_type is None:
                return [SimpleNamespace(sequence=5)]
            if query.after_sequence is not None:
                return []
            return [
                record
                for record in lookups[query.session_id]
                if query.before_sequence is None or record.sequence < query.before_sequence
            ]

        async def load(self, session_id):
            return sessions_by_id.get(session_id)

    record = asyncio.run(
        knowledge_reliance(
            Events(), session=sessions_by_id["child"], approval_id="a", tool_call_id="c"
        )
    )
    [relied] = record.revisions
    assert relied.session_id == "parent"


def test_a_child_counts_what_the_tool_that_started_it_read_without_recording() -> None:
    def respond(request):
        child = any(
            "child" in (getattr(part, "text", None) or "")
            for message in request.messages
            if message.role == MessageRole.USER
            for part in message.content
        )
        return _scripted([REFUND] if child else [("delegate", {})])(request)

    work = Work(InMemorySessionStore(), [], respond=respond)

    async def scenario():
        try:
            await work.knowledge.create_entry(KnowledgeEntry(id="guidance", text="Give 10%."))
            request = RunRequest(
                agent_name="pricing", session_id="parent", messages=[Message.text("user", "Go")]
            )
            async with aclosing(work.app.run(request)) as stream:
                _ = [event async for event in stream]
            [action] = (await work.sessions.query_pending_actions(PendingActionQuery())).actions
            checkpoint = await work.sessions.load_checkpoint(action.session.id)
            child = await work.sessions.load(action.session.id)
            return child, knowledge_reliance_from_checkpoint(checkpoint, action.approval_id)
        finally:
            await work.app.aclose()

    child, record = asyncio.run(scenario())
    assert child.metadata["tool_agent_run"]["parent_session_id"] == "parent"
    assert record is not None
    assert (record.complete, record.incomplete_because) == (False, ("unreported_read",))
