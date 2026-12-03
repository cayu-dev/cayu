"""Each session's stored events are chain-hashed, and verification finds a changed record."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.cli import main
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.server import ServerConfig, create_server
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import ForkSessionRequest, ResumeRequest, RunRequest
from cayu.storage._event_chain import CHAIN_GENESIS, UNCHAINED_EVENT_TYPES
from cayu.storage.retention import RetentionMode, SessionCompactionLevel, SessionRetentionPolicy
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

_BIG = "x" * 8192


class _Read(Tool):
    spec = ToolSpec(
        name="read",
        description="Read a file.",
        input_schema={"type": "object", "properties": {}},
        max_terminal_payload_bytes=64 * 1024,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content=_BIG)


def _steps(final: str) -> list[list[ModelStreamEvent]]:
    return [
        [
            ModelStreamEvent.tool_call(name="read", arguments={}, id=f"call-{uuid4().hex[:8]}"),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ],
        [
            ModelStreamEvent.text_delta(final),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ],
    ]


class _Backend:
    def __init__(self, name: str, tmp_path, request) -> None:
        self.name = name
        if name == "sqlite":
            from cayu.storage.sqlite import SQLiteSessionStore

            self.path = tmp_path / "sessions.sqlite"
            self.store: Any = SQLiteSessionStore(self.path)
        else:
            from cayu.storage.migrations import SchemaMode
            from cayu.storage.postgres import PostgresSessionStore

            self.dsn = request.getfixturevalue("postgres_dsn")
            self.store = PostgresSessionStore(self.dsn, schema_mode=SchemaMode.CREATE)

    @property
    def payload(self) -> str:
        return "payload_json" if self.name == "sqlite" else "event"

    async def rows(self, sql: str, parameters: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        if self.name == "sqlite":
            connection = sqlite3.connect(self.path)
            try:
                return connection.execute(sql, parameters).fetchall()
            finally:
                connection.close()
        import psycopg

        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            cursor = await conn.execute(sql.replace("?", "%s"), parameters)
            return await cursor.fetchall()

    async def run(self, *statements: tuple[str, tuple[Any, ...]]) -> None:
        if self.name == "sqlite":
            # The store's connection has the functions its triggers call.
            def write(connection: sqlite3.Connection) -> None:
                for sql, parameters in statements:
                    connection.execute(sql, parameters)
                connection.commit()

            await self.store._run_write(write)
            return
        import psycopg

        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            for sql, parameters in statements:
                await conn.execute(sql.replace("?", "%s"), parameters)
            await conn.commit()

    async def events(self, session_id: str) -> list[tuple[int, str, str | None]]:
        return [
            (int(row[0]), row[1], row[2])
            for row in await self.rows(
                "SELECT sequence, event_type, chain_hash FROM cayu_events "
                "WHERE session_id = ? ORDER BY sequence",
                (session_id,),
            )
        ]

    async def deliver(self) -> None:
        """Settle event side effects so rows may be deleted."""

        while (claim := await self.store.claim_persisted_event_side_effect()) is not None:
            await self.store.mark_persisted_event_side_effect_delivered(claim)


@pytest.fixture(params=["sqlite", "postgres"])
async def backend(request, tmp_path):
    selected = _Backend(request.param, tmp_path, request)
    try:
        yield selected
    finally:
        await selected.store.close()


async def _session(backend: _Backend, *, turns: int = 1) -> tuple[CayuApp, str]:
    session_id = "chain-" + uuid4().hex
    steps = [step for turn in range(turns + 1) for step in _steps(f"turn {turn}")]
    app = CayuApp(session_store=backend.store, enable_logging=False)
    app.register_provider(ScriptedModelProvider(steps), default=True)
    app.register_agent(AgentSpec(name="reader", model="scripted"), tools=[_Read()])
    events = [
        event
        async for event in app.run(
            RunRequest(
                agent_name="reader",
                session_id=session_id,
                messages=[Message.text("user", "Read it.")],
            )
        )
    ]
    assert events[-1].type == EventType.SESSION_COMPLETED, events[-1]
    for _ in range(turns - 1):
        await _resume(app, session_id)
    return app, session_id


async def _resume(app: CayuApp, session_id: str) -> None:
    events = [
        event
        async for event in app.resume(
            ResumeRequest(session_id=session_id, messages=[Message.text("user", "Again.")])
        )
    ]
    assert events[-1].type == EventType.SESSION_COMPLETED, events[-1]


async def test_an_untouched_session_verifies_and_its_head_is_the_latest_hash(backend) -> None:
    _, session_id = await _session(backend, turns=2)
    rows = await backend.events(session_id)
    chained = [row for row in rows if row[1] not in UNCHAINED_EVENT_TYPES]
    assert all(row[2] is None for row in rows if row[1] in UNCHAINED_EVENT_TYPES)
    assert len({row[2] for row in chained}) == len(chained)

    result = await backend.store.verify_event_chain(session_id)

    assert result.holds, result
    assert result.checked == len(chained)
    assert result.uncovered == 0
    assert result.start_hash == CHAIN_GENESIS
    assert result.starts_after_sequence is None
    assert (result.sequence, result.chain_hash) == (chained[-1][0], chained[-1][2])
    middle = chained[len(chained) // 2]
    partial = await backend.store.verify_event_chain(session_id, through_sequence=middle[0])
    assert partial.holds
    assert (partial.sequence, partial.chain_hash) == (middle[0], middle[2])
    with pytest.raises(KeyError):
        await backend.store.verify_event_chain("missing-" + uuid4().hex)


@pytest.mark.parametrize("change", ["edit", "remove", "reorder", "remove-latest"])
async def test_a_hand_change_names_the_first_broken_sequence(backend, change: str) -> None:
    _, session_id = await _session(backend)
    await backend.deliver()
    chained = [row for row in await backend.events(session_id) if row[2] is not None]
    target, following = chained[3], chained[4]
    if change == "edit":
        path = "json_set(payload_json, '$.forged', 1)"
        if backend.name == "postgres":
            path = "jsonb_set(event, '{payload,forged}', '1')"
        await backend.run(
            (f"UPDATE cayu_events SET {backend.payload} = {path} WHERE sequence = ?", (target[0],))
        )
        expected = (target[0], "changed")
    elif change == "remove":
        await backend.run(("DELETE FROM cayu_events WHERE sequence = ?", (target[0],)))
        expected = (following[0], "changed")
    elif change == "remove-latest":
        await backend.run(("DELETE FROM cayu_events WHERE sequence = ?", (chained[-1][0],)))
        expected = (chained[-1][0], "missing")
    else:
        # Swap two stored events, their hashes included.
        columns = ["event_type", "timestamp", backend.payload, "chain_hash"]
        if backend.name == "postgres":
            columns.append("payload")
        assignments = ", ".join(f"{column} = other.{column}" for column in columns)
        swap = (
            f"UPDATE cayu_events SET {assignments} FROM "
            f"(SELECT sequence AS other_sequence, {', '.join(columns)} FROM cayu_events "
            "WHERE sequence IN (?, ?)) AS other "
            "WHERE cayu_events.sequence IN (?, ?) AND other.other_sequence <> cayu_events.sequence"
        )
        await backend.run((swap, (target[0], following[0], target[0], following[0])))
        expected = (target[0], "changed")

    result = await backend.store.verify_event_chain(session_id)

    assert not result.holds
    assert result.broken is not None
    assert (result.broken.sequence, result.broken.reason) == expected


async def test_compaction_keeps_the_chain(backend) -> None:
    _, session_id = await _session(backend)
    before = await backend.store.verify_event_chain(session_id)
    await backend.deliver()
    report = await backend.store.apply_retention_policy(
        SessionRetentionPolicy(
            mode=RetentionMode.COMPACT,
            older_than=timedelta(microseconds=1),
            compaction_level=SessionCompactionLevel.TRANSCRIPT,
            compact_tool_output_min_bytes=4096,
            dry_run=False,
        )
    )
    [item] = [item for item in report.items if item.item_id == session_id]
    assert item.counts["tool_outputs_compacted"] == 1
    assert item.counts["delta_events_removed"] == 1
    events = await backend.store.load_events(session_id)
    assert not any(event.type in UNCHAINED_EVENT_TYPES for event in events)

    after = await backend.store.verify_event_chain(session_id)

    assert after.holds, after
    assert (after.checked, after.chain_hash) == (before.checked, before.chain_hash)


async def test_a_fork_starts_its_own_chain_from_its_parents_hash(backend) -> None:
    app, session_id = await _session(backend, turns=2)
    parent = await backend.store.verify_event_chain(session_id)
    fork_id = session_id + "-fork"
    async for _event in app.fork_session(
        ForkSessionRequest(source_session_id=session_id, session_id=fork_id)
    ):
        pass

    fork = await backend.store.verify_event_chain(fork_id)

    assert fork.holds, fork
    assert fork.checked > 0
    assert fork.start_hash == parent.chain_hash
    assert (fork.fork_parent_session_id, fork.fork_parent_sequence) == (
        session_id,
        parent.sequence,
    )
    assert (await backend.store.verify_event_chain(session_id)).chain_hash == parent.chain_hash


async def test_events_written_before_chaining_are_reported_before_the_start(backend) -> None:
    app, session_id = await _session(backend)
    rows = await backend.events(session_id)
    await backend.run(
        ("UPDATE cayu_events SET chain_hash = NULL WHERE session_id = ?", (session_id,)),
        ("DELETE FROM cayu_event_chains WHERE session_id = ?", (session_id,)),
    )
    old = [row for row in rows if row[1] not in UNCHAINED_EVENT_TYPES]

    unchained = await backend.store.verify_event_chain(session_id)
    assert unchained.holds
    assert (unchained.checked, unchained.uncovered, unchained.sequence) == (0, len(old), None)

    await _resume(app, session_id)
    resumed = await backend.store.verify_event_chain(session_id)

    assert resumed.holds, resumed
    assert resumed.uncovered == len(old)
    assert resumed.starts_after_sequence == rows[-1][0]
    assert resumed.checked == len(
        [row for row in await backend.events(session_id) if row[2] is not None]
    )


async def test_pruned_events_leave_a_chain_that_verifies(tmp_path, request) -> None:
    backend = _Backend("sqlite", tmp_path, request)
    try:
        session = await backend.store.create(
            RunRequest(agent_name="reader", session_id="chain-pruned", messages=[]),
            identity=SessionIdentity(provider_name="scripted", model="scripted"),
        )
        await backend.store.append_events(
            session.id,
            [
                Event(
                    type=EventType.TOOL_CALL_COMPLETED,
                    session_id=session.id,
                    tool_name="read",
                    timestamp=datetime(2026, month, 1, tzinfo=UTC),
                    payload={"n": month},
                )
                for month in (1, 2, 3, 4)
            ],
        )
        await backend.deliver()
        rows = await backend.events(session.id)

        pruned = await backend.store.prune_events(
            before=datetime(2026, 3, 1, tzinfo=UTC), session_id=session.id
        )

        assert pruned == 2
        result = await backend.store.verify_event_chain(session.id)
        assert result.holds, result
        assert (result.starts_after_sequence, result.start_hash) == rows[1][:1] + rows[1][2:]
        assert (result.checked, result.uncovered, result.sequence) == (2, 0, rows[-1][0])
    finally:
        await backend.store.close()


async def test_the_route_and_the_command_report_the_chain(tmp_path, request) -> None:
    backend = _Backend("sqlite", tmp_path, request)
    try:
        app, session_id = await _session(backend)
        expected = await backend.store.verify_event_chain(session_id)
        server = create_server(app, config=ServerConfig.local_development())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server), base_url="http://test"
        ) as client:
            body = (await client.get(f"/api/sessions/{session_id}/chain")).json()
            partial = await client.get(
                f"/api/sessions/{session_id}/chain", params={"through_sequence": 2}
            )
            missing = await client.get("/api/sessions/missing-session/chain")
        assert body["holds"] is True
        assert (body["session_id"], body["chain_hash"]) == (session_id, expected.chain_hash)
        assert partial.json()["sequence"] <= 2
        assert missing.status_code == 404
        await backend.deliver()
        await backend.run(
            (
                "UPDATE cayu_events SET payload_json = json_set(payload_json, '$.forged', 1) "
                "WHERE sequence = ?",
                (expected.sequence,),
            )
        )
    finally:
        await backend.store.close()

    def command(capsys_output: list[str]) -> int:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["session", "verify-chain", session_id, "--sqlite", str(backend.path)])
        capsys_output.append(out.getvalue())
        return code

    printed: list[str] = []
    code = await asyncio.to_thread(command, printed)
    result = json.loads(printed[0])
    assert code == 5
    assert result["broken"] == {"sequence": expected.sequence, "reason": "changed"}


async def test_heads_read_and_list_sessions_whose_hash_changed(backend) -> None:
    app, first = await _session(backend)
    start = await backend.store.list_event_chain_heads(limit=1)
    # Page to the end, then only what changes afterwards is listed.
    cursor = start.next_cursor
    while (page := await backend.store.list_event_chain_heads(after=cursor, limit=50)).heads:
        cursor = page.next_cursor
    assert page.next_cursor == cursor
    _, second = await _session(backend)
    await _resume(app, first)

    changed = await backend.store.list_event_chain_heads(after=cursor, limit=1)
    rest = await backend.store.list_event_chain_heads(after=changed.next_cursor, limit=50)

    listed = [*changed.heads, *rest.heads]
    assert changed.has_more and not rest.has_more
    assert [head.session_id for head in listed] == [second, first]
    for head in listed:
        verified = await backend.store.verify_event_chain(head.session_id)
        assert (head.sequence, head.chain_hash) == (verified.sequence, verified.chain_hash)
        read = await backend.store.read_event_chain_head(head.session_id)
        assert (read.sequence, read.chain_hash) == (head.sequence, head.chain_hash)
    with pytest.raises(ValueError, match="cursor"):
        await backend.store.list_event_chain_heads(after="not-a-cursor", limit=1)
    with pytest.raises(KeyError):
        await backend.store.read_event_chain_head("missing-" + uuid4().hex)


async def test_an_export_names_the_chain_hash_it_was_taken_at(backend) -> None:
    _, session_id = await _session(backend)
    verified = await backend.store.verify_event_chain(session_id)

    snapshot = await backend.store.load_session_export_snapshot(session_id)

    assert snapshot is not None
    boundary = snapshot.document()["snapshot"]
    assert (boundary["chain_sequence"], boundary["chain_hash"]) == (
        verified.sequence,
        verified.chain_hash,
    )


async def test_the_heads_route_and_commands(tmp_path, request) -> None:
    backend = _Backend("sqlite", tmp_path, request)
    try:
        app, session_id = await _session(backend)
        head = await backend.store.read_event_chain_head(session_id)
        server = create_server(app, config=ServerConfig.local_development())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server), base_url="http://test"
        ) as client:
            one = (await client.get(f"/api/sessions/{session_id}/chain/head")).json()
            listed = (await client.get("/api/event-chains", params={"limit": 10})).json()
            bad = await client.get("/api/event-chains", params={"after": "nope"})
        assert (one["session_id"], one["chain_hash"]) == (session_id, head.chain_hash)
        assert listed["heads"] == [
            {"session_id": session_id, "sequence": head.sequence, "chain_hash": head.chain_hash}
        ]
        assert listed["has_more"] is False
        assert bad.status_code == 422
    finally:
        await backend.store.close()

    def command(argv: list[str]) -> dict[str, Any]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert main(argv) == 0
        return json.loads(out.getvalue())

    target = ["--sqlite", str(backend.path)]
    shown = await asyncio.to_thread(command, ["session", "chain-head", session_id, *target])
    page = await asyncio.to_thread(command, ["session", "chain-heads", *target])
    assert shown["chain_hash"] == head.chain_hash
    assert [item["session_id"] for item in page["heads"]] == [session_id]


async def test_a_naive_timestamp_is_hashed_as_utc_as_the_stores_write_it(backend) -> None:
    session = await backend.store.create(
        RunRequest(agent_name="reader", session_id="naive-" + uuid4().hex, messages=[]),
        identity=SessionIdentity(provider_name="scripted", model="scripted"),
    )
    event = Event(type="custom.naive", session_id=session.id, timestamp=datetime(2026, 1, 1, 12))
    await backend.store.append_events(session.id, [event])

    result = await backend.store.verify_event_chain(session.id)

    assert result.holds, result
