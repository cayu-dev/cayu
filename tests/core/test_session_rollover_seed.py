"""A rollover's successor is created together with the context it was started for."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from hashlib import sha256

import pytest
from tests.core.test_session_rollover import (
    _answer,
    _app,
    _compacted_source,
    _drain,
    _summary_checkpoint,
    _SummaryCompactor,
    _text,
)

from cayu import AgentSpec, CayuApp, Event, EventType, Message, RunRequest
from cayu._validation import canonical_durable_json_bytes
from cayu.context.base import CheckpointCompactionContextPolicy
from cayu.evals import ScriptedModelProvider
from cayu.sessions._successor_seed import SuccessorSeed, is_successor_seed
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.forks import ForkRequestConflict
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import (
    CompactSessionRequest,
    ForkSessionRequest,
    ResumeRequest,
)
from cayu.storage import _event_chain as event_chain
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteSessionStore

_BACKENDS = ("memory", "sqlite", "postgres")


class _ProcessLost(BaseException):
    """Stands for a process that ends where it is raised."""


def _provider(*answers: str) -> ScriptedModelProvider:
    days = ("monday ok", "tuesday ok", "wednesday ok", *answers)
    return ScriptedModelProvider([_answer(text) for text in days], name="fake")


@pytest.fixture(params=_BACKENDS)
def store_factory(request, tmp_path):
    """Open the same store again and again, as another process would."""

    if request.param == "memory":
        store = InMemorySessionStore()
        return lambda: store
    if request.param == "sqlite":
        return lambda: SQLiteSessionStore(tmp_path / "sessions.db")
    from cayu.storage.postgres import PostgresSessionStore

    dsn = request.getfixturevalue("postgres_test_dsn")
    return lambda: PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)


async def _close(*stores) -> None:
    for store in stores:
        if not isinstance(store, InMemorySessionStore):
            await store.close()


async def _seed_events(store, session_id: str) -> list:
    records = await store.query_events(EventQuery(session_id=session_id))
    return [r.event for r in records if r.event.type is EventType.SESSION_CHECKPOINTED]


async def _assert_seeded_once(store, session_id: str) -> None:
    checkpoint = await store.load_checkpoint(session_id)
    assert "summary of: check monday" in checkpoint["context_compaction"]["summary"]
    records = await store.query_events(EventQuery(session_id=session_id))
    assert [record.event.type for record in records[:3]] == [
        EventType.SESSION_FORKED,
        EventType.TARGETED_TOOL_GRANT_FORK_RESET,
        EventType.SESSION_CHECKPOINTED,
    ]
    assert len(await _seed_events(store, session_id)) == 1


@pytest.mark.parametrize("step", ["before", "inside", "after"])
def test_a_rollover_cut_off_at_any_step_leaves_no_successor_or_a_seeded_one(
    store_factory, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    async def scenario() -> None:
        store = store_factory()
        app = _app(_provider(), session_store=store)
        source_id = await _compacted_source(app)
        create = type(store).create_profiled_fork

        async def cut_off(self, **arguments):
            if step == "after":
                await create(self, **arguments)
            raise _ProcessLost

        def lose_process(*_args, **_kwargs):
            raise _ProcessLost

        with monkeypatch.context() as patched:
            if step != "inside":
                patched.setattr(type(store), "create_profiled_fork", cut_off)
            elif isinstance(store, InMemorySessionStore):
                patched.setattr(
                    "cayu.sessions._memory_session_creation."
                    "_prepare_initial_session_operation_records",
                    lose_process,
                )
            else:
                # The session, its transcript and its checkpoint are already written.
                name = (
                    "sqlite_chain_hashes"
                    if isinstance(store, SQLiteSessionStore)
                    else "postgres_chain_hashes"
                )
                patched.setattr(event_chain, name, lose_process)
            with pytest.raises(BaseException) as lost:
                await app.roll_over_session(source_id, successor_session_id="next")
            assert isinstance(lost.value, _ProcessLost) or lost.group_contains(_ProcessLost)

        await _close(store)
        reopened = store_factory()
        if step == "after":
            await _assert_seeded_once(reopened, "next")
        else:
            assert await reopened.load("next") is None

        again = _app(_provider(), session_store=reopened)
        rollover = await again.roll_over_session(source_id, successor_session_id="next")
        assert rollover.successor_session_id == "next"
        await _assert_seeded_once(reopened, "next")
        await _close(reopened)

    asyncio.run(scenario())


def test_two_callers_at_once_get_one_seeded_successor(store_factory) -> None:
    async def scenario() -> None:
        stores = store_factory(), store_factory()
        first, second = (_app(_provider(), session_store=store) for store in stores)
        source_id = await _compacted_source(first)

        results = await asyncio.gather(
            first.roll_over_session(source_id), second.roll_over_session(source_id)
        )

        assert results[0] == results[1]
        await _assert_seeded_once(stores[0], results[0].successor_session_id)
        await _close(*stores)

    asyncio.run(scenario())


async def _fork_without_seed(app: CayuApp, source_id: str, successor_id: str | None) -> str:
    """The first of the two writes a rollover used to make."""

    planned = await _plan(app, source_id)
    source, transcript, seed = planned.source, planned.transcript, planned.context
    digest = sha256(canonical_durable_json_bytes(seed.checkpoint, "seed")).hexdigest()
    events = await _drain(
        app.fork_session(
            ForkSessionRequest(
                source_session_id=source_id,
                session_id=successor_id,
                transcript_cursor=seed.transcript_cursor,
                copy_checkpoint=False,
                metadata={
                    "cayu:session_rollover": {
                        "source_run_epoch": source.run_epoch,
                        "source_transcript_cursor": transcript.cursor,
                        "seed_sha256": digest,
                    }
                },
            )
        )
    )
    return events[0].session_id


async def _plan(app: CayuApp, source_id: str):
    return await app._plan_rollover(
        source_id,
        public_source_id=source_id,
        store_resolved_id=None,
        successor_session_id=None,
        seed=None,
        metadata={},
    )


async def _write_seed_as_before(app: CayuApp, source_id: str, successor_id: str) -> None:
    """The second of the two writes, whose event had an id of its own."""

    planned = await _plan(app, source_id)
    transcript, seed = planned.transcript, planned.context
    compaction = seed.checkpoint["context_compaction"]
    event = Event(
        type=EventType.SESSION_CHECKPOINTED,
        session_id=successor_id,
        agent_name="agent",
        payload={
            "checkpoint": "context_compaction",
            "reason": "session_rollover",
            "compacted_transcript_cursor": compaction["compacted_transcript_cursor"],
            "source_transcript_cursor": transcript.cursor,
        },
    )
    await app.session_store.publish_checkpoint_and_events(
        successor_id,
        checkpoint_transform=lambda _session, current: {**(current or {}), **seed.checkpoint},
        events=[event],
    )


@pytest.mark.parametrize("seeded", [False, True])
def test_an_earlier_releases_successor_is_refused_to_a_repeat_and_works_on(
    store_factory, seeded: bool
) -> None:
    async def scenario() -> None:
        store = store_factory()
        app = _app(_provider(*(f"answer {n}" for n in range(6))), session_store=store)
        source_id = await _compacted_source(app)
        await _fork_without_seed(app, source_id, "next")
        if seeded:
            await _write_seed_as_before(app, source_id, "next")

        async def refused() -> None:
            async def stored():
                events = await store.query_events(EventQuery(session_id="next", limit=5000))
                checkpoint = await store.load_checkpoint("next")
                return await store.load("next"), checkpoint, [r.event.id for r in events]

            before = await stored()
            for seed in (None, "Checked: A. Next: B."):
                with pytest.raises(ForkRequestConflict, match="rollover of an earlier release"):
                    await app.roll_over_session(source_id, successor_session_id="next", seed=seed)
            assert await stored() == before

        await refused()
        fork = ForkSessionRequest(source_session_id="next", session_id="child")
        await _drain(app.fork_session(fork))
        await refused()
        for day in ("thursday", "friday", "saturday"):
            resume = ResumeRequest(session_id="next", messages=[Message.text("user", day)])
            assert (await _drain(app.resume(resume)))[-1].type is EventType.SESSION_COMPLETED
            await refused()
        # Its turns compacted it, and it can be rolled over itself.
        compaction = (await store.load_checkpoint("next"))["context_compaction"]
        assert compaction["metadata"].get("compactor") != "session_rollover"
        third = await app.roll_over_session("next", successor_session_id="third")
        assert await app.roll_over_session("next", successor_session_id="third") == third

        # Another id, or its own after it was deleted, gets a complete successor.
        await app.roll_over_session(source_id, successor_session_id="another")
        await _assert_seeded_once(store, "another")
        await store.delete_session("third")
        await store.delete_session("child")
        await store.delete_session("next")
        await app.roll_over_session(source_id, successor_session_id="next")
        await _assert_seeded_once(store, "next")
        await _close(store)

    asyncio.run(scenario())


@pytest.mark.parametrize("scoped", [True, False])
def test_forks_are_replayed_whatever_was_pruned_of_them(tmp_path, scoped: bool) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        app = _app(_provider(), session_store=store)
        source_id = await _compacted_source(app)
        fork = ForkSessionRequest(source_session_id=source_id, session_id="fork")

        async def replay(name: str):
            if name == "fork":
                return [event.id for event in await _drain(app.fork_session(fork))]
            seed = "Checked: A. Next: B." if name == "own" else None
            return await app.roll_over_session(source_id, successor_session_id=name, seed=seed)

        answers = {name: await replay(name) for name in ("fork", "next", "own")}
        for name, answer in answers.items():
            # Its turn fails, for want of an answer: a completed one would leave a receipt,
            # which keeps every event of its session.
            resume = ResumeRequest(session_id=name, messages=[Message.text("user", "thu")])
            events = await _drain(app.resume(resume))
            assert events[-1].type is EventType.SESSION_FAILED
            records = await store.query_events(EventQuery(session_id=name, limit=5000))
            for record in records:
                await store.prune_events(
                    before=record.event.timestamp + timedelta(microseconds=1),
                    session_id=name if scoped else None,
                )
                assert await replay(name) == answer, record.event.type
            left = await store.query_events(EventQuery(session_id=name, limit=5000))
            assert len(left) < len(records)
        await _close(store)

    asyncio.run(scenario())


def test_a_generated_successor_left_without_its_seed_is_replaced_by_a_seeded_one() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _app(_provider(), session_store=store)
        source_id = await _compacted_source(app)
        unseeded = await _fork_without_seed(app, source_id, None)

        rollover = await app.roll_over_session(source_id)

        assert rollover.successor_session_id != unseeded
        await _assert_seeded_once(store, rollover.successor_session_id)

    asyncio.run(scenario())


def test_a_source_recreated_under_its_id_gets_a_successor_of_its_own() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        source_id = await _compacted_source(_app(_provider(), session_store=store))
        app = _app(_provider(), session_store=store)
        original = await store.load(source_id)
        first = await app.roll_over_session(source_id)

        await store.delete_session(source_id)
        # The same work under the same id: same epoch, transcript length and summary.
        await _compacted_source(app)
        recreated = await store.load(source_id)
        assert recreated.run_epoch == original.run_epoch
        assert recreated.instance_id != original.instance_id

        second = await app.roll_over_session(source_id)
        assert second.successor_session_id != first.successor_session_id
        with pytest.raises(ForkRequestConflict):
            await app.roll_over_session(source_id, successor_session_id=first.successor_session_id)

        seed = SuccessorSeed.build(original, _summary_checkpoint("s", 1), transcript_cursor=4)
        seed.require_source(original)
        with pytest.raises(SessionRunFenced, match="no successor was created"):
            seed.require_source(recreated)

    asyncio.run(scenario())


def test_a_source_that_runs_while_it_is_rolled_over_gets_no_successor(
    store_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        store = store_factory()
        app = _app(_provider("thursday ok"), session_store=store)
        source_id = await _compacted_source(app)
        create = type(store).create_profiled_fork

        async def run_first(self, **arguments):
            await _drain(
                app.resume(
                    ResumeRequest(session_id=source_id, messages=[Message.text("user", "thu")])
                )
            )
            return await create(self, **arguments)

        with monkeypatch.context() as patched:
            patched.setattr(type(store), "create_profiled_fork", run_first)
            with pytest.raises(ValueError, match="Source session changed"):
                await app.roll_over_session(source_id, successor_session_id="next")
        assert await store.load("next") is None
        await _close(store)

    asyncio.run(scenario())


def test_a_fork_starts_only_with_the_seed_its_metadata_names() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        source_id = await _compacted_source(_app(_provider(), session_store=store))
        source = await store.load(source_id)
        checkpoint = _summary_checkpoint("the summary", 1)
        seed = SuccessorSeed.build(source, checkpoint, transcript_cursor=4)
        fork = source.model_copy(update={"metadata": {"cayu:session_rollover": seed.position()}})

        assert is_successor_seed(fork, checkpoint)
        assert not is_successor_seed(source, checkpoint)
        assert not is_successor_seed(fork, _summary_checkpoint("another summary", 1))
        assert not is_successor_seed(fork, {**checkpoint, "pending_tool_approval": {}})

    asyncio.run(scenario())


def test_a_size_based_successor_shows_its_seed_because_it_keeps_the_original_task() -> None:
    """With the system prompt alone, size-based selection would leave the summary out."""

    async def scenario() -> None:
        provider = _provider("thursday ok")
        app = CayuApp(enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="agent", model="small", system_prompt="You check things daily."),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=_SummaryCompactor(),
                compact_after_estimated_context_tokens=5000,
                max_recent_context_tokens=1,
            ),
        )
        await _drain(
            app.run(
                RunRequest(
                    session_id="source",
                    agent_name="agent",
                    messages=[Message.text("user", "check the service")],
                )
            )
        )
        for day in ("tuesday", "wednesday"):
            await _drain(
                app.resume(ResumeRequest(session_id="source", messages=[Message.text("user", day)]))
            )
        source = await app.session_store.load("source")
        await _drain(
            app.compact_session(
                CompactSessionRequest(
                    session_id="source",
                    idempotency_key="now",
                    expected_run_epoch=source.run_epoch,
                    expected_transcript_cursor=await app.session_store.load_transcript_cursor(
                        "source"
                    ),
                )
            )
        )

        rollover = await app.roll_over_session("source", successor_session_id="next")
        kept = await app.session_store.load_transcript("next")
        assert [_text(message) for message in kept] == [
            "You check things daily.",
            "check the service",
        ]
        assert rollover.transcript_cursor == 2

        await _drain(
            app.resume(
                ResumeRequest(session_id="next", messages=[Message.text("user", "thursday")])
            )
        )
        sent = [_text(message) for message in provider.requests[-1].messages]
        assert sent[:2] == ["You check things daily.", "check the service"]
        assert "tuesday ok" in sent[2]
        assert sent[-1] == "thursday"

    asyncio.run(scenario())
