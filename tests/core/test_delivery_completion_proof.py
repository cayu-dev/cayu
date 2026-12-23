"""Tests for private shared original-turn completion proof across managed deliveries."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.resource_access import ResourceAccessPolicy, admit_access, execution_access
from cayu.runtime._delivery_outcome import _CompletedDeliveryProof
from cayu.runtime._first_delivery import (
    _deliver_first_text_run,
    _FirstDeliveryElection,
    _FirstDeliveryPin,
    _FirstDeliveryPreparation,
    _FirstDeliveryProbeResult,
    _FirstDeliveryProbeStatus,
    _FirstDeliveryUncertain,
    _probe_first_text_delivery,
)
from cayu.runtime._settled_delivery import (
    _deliver_settled_text_resume,
    _SettledDeliveryConflict,
    _SettledDeliveryElection,
    _SettledDeliveryPin,
    _SettledDeliveryPreparation,
    _SettledDeliveryProbeResult,
    _SettledDeliveryProbeStatus,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, SessionStatus
from cayu.sessions import _invocation_lifecycle as invocation_contracts
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope
from cayu.sessions._invocation_lifecycle import InvocationCreationExpectation
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.storage import SQLiteSessionStore


class _PortableTestProvider(ModelProvider):
    """Offline model provider with stable identity across reopened apps."""

    name = "portable-test"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="portable-test", behavior_version="1", implementation_version="1"
        )

    def __init__(
        self,
        calls: list[int],
        *,
        gate_call: int | None = None,
        entered: asyncio.Event | None = None,
        release: asyncio.Event | None = None,
    ) -> None:
        self._calls = calls
        self._gate_call = gate_call
        self._entered = entered
        self._release = release

    async def stream(self, request):
        num = len(self._calls) + 1
        self._calls.append(num)
        if self._gate_call == num and self._entered is not None and self._release is not None:
            self._entered.set()
            await self._release.wait()
        yield ModelStreamEvent.text_delta(f"reply-secret-{num}")
        yield ModelStreamEvent.completed()


class _SQLiteOwner:
    """Minimal durable SQLite owner supporting either first or settled delivery."""

    def __init__(
        self,
        db_path: Path,
        *,
        kind: str,
        key: tuple[str, str, str],
        lose_prep_ack: bool = False,
    ) -> None:
        self.db_path = db_path
        self.kind = kind
        self.key = key
        self.lose_prep_ack = lose_prep_ack
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS deliveries ("
                "kind TEXT NOT NULL, store_id TEXT NOT NULL, scope TEXT NOT NULL, "
                "event_key TEXT NOT NULL, res_id TEXT NOT NULL, nonce TEXT NOT NULL, "
                "intent TEXT NOT NULL, prep_json TEXT, "
                "PRIMARY KEY (kind, store_id, scope, event_key))"
            )

    def _dump(self, prep) -> str:
        if self.kind == "first":
            return json.dumps(
                {
                    "session_id": prep.session_id,
                    "intent_sha256": prep.intent_sha256,
                    "reservation_id": prep.reservation_id,
                    "attempt_nonce": prep.attempt_nonce,
                    "expectation": prep.expectation.model_dump(mode="json"),
                },
                sort_keys=True,
            )
        return json.dumps(
            {
                "session_id": prep.session_id,
                "session_instance_id": prep.session_instance_id,
                "expected_run_epoch": prep.expected_run_epoch,
                "intent_sha256": prep.intent_sha256,
                "reservation_id": prep.reservation_id,
                "command_sha256": prep.command_sha256,
                "profile_sha256": prep.profile_sha256,
                "adoption_request_fingerprint": prep.adoption_request_fingerprint,
                "interaction_id": prep.interaction_id,
                "attempt_nonce": prep.attempt_nonce,
            },
            sort_keys=True,
        )

    def _load(self, raw: str | None):
        if raw is None:
            return None
        data = json.loads(raw)
        if self.kind == "first":
            return _FirstDeliveryPreparation(
                session_id=data["session_id"],
                intent_sha256=data["intent_sha256"],
                reservation_id=data["reservation_id"],
                attempt_nonce=data["attempt_nonce"],
                expectation=InvocationCreationExpectation.model_validate(data["expectation"]),
            )
        return _SettledDeliveryPreparation(**data)

    async def lookup_delivery(self, pin):
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT res_id, intent, prep_json, nonce FROM deliveries "
                "WHERE kind = ? AND store_id = ? AND scope = ? AND event_key = ?",
                (self.kind, *self.key),
            ).fetchone()
        if row is None:
            return None
        prep = self._load(row[2])
        if row[1] != pin.intent_sha256 or (prep is not None and prep.attempt_nonce != row[3]):
            raise _SettledDeliveryConflict("Stored delivery conflicts with caller pin.")
        return _SettledDeliveryElection(False, row[0], preparation=prep)

    async def elect_delivery(self, pin):
        cls = _FirstDeliveryElection if self.kind == "first" else _SettledDeliveryElection
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT res_id, intent, prep_json FROM deliveries "
                "WHERE kind = ? AND store_id = ? AND scope = ? AND event_key = ?",
                (self.kind, *self.key),
            ).fetchone()
            if row is not None:
                return cls(elected=False, reservation_id=row[0], preparation=self._load(row[2]))
            res_id, nonce = f"res_{uuid4().hex}", f"nonce_{uuid4().hex}"
            conn.execute(
                "INSERT INTO deliveries VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                (self.kind, *self.key, res_id, nonce, pin.intent_sha256),
            )
            conn.commit()
        return cls(elected=True, reservation_id=res_id, attempt_nonce=nonce)

    async def acknowledge_preparation(self, election, preparation):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE deliveries SET prep_json = ? "
                "WHERE kind = ? AND store_id = ? AND scope = ? AND event_key = ? "
                "AND res_id = ? AND nonce = ? AND prep_json IS NULL",
                (
                    self._dump(preparation),
                    self.kind,
                    *self.key,
                    election.reservation_id,
                    election.attempt_nonce,
                ),
            )
            conn.commit()
        if self.lose_prep_ack:
            raise RuntimeError("simulated lost ack")
        return preparation

    def stored_preparation(self):
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT prep_json FROM deliveries "
                "WHERE kind = ? AND store_id = ? AND scope = ? AND event_key = ?",
                (self.kind, *self.key),
            ).fetchone()
        return None if row is None else self._load(row[0])


def _make_store(backend: str, tmp_path: Path, name: str):
    return InMemorySessionStore() if backend == "memory" else SQLiteSessionStore(tmp_path / name)


def _make_app(
    store,
    calls: list[int],
    *,
    policy: ResourceAccessPolicy | None = None,
    gate_call: int | None = None,
    entered: asyncio.Event | None = None,
    release: asyncio.Event | None = None,
) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False, resource_access_policy=policy)
    app.register_provider(
        _PortableTestProvider(calls, gate_call=gate_call, entered=entered, release=release),
        default=True,
    )
    app.register_agent(AgentSpec(name="plain", model="plain"))
    return app


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_two_ordinary_completed_turns_and_historical_reopen(backend: str, tmp_path: Path) -> None:
    async def scenario() -> None:
        db_name = f"two-turns-{backend}.db"
        store = _make_store(backend, tmp_path, db_name)
        calls: list[int] = []
        owner_db = tmp_path / "owners.db"
        sid = f"two-{backend}"
        pin1 = _FirstDeliveryPin(sid, "plain", "prompt-turn-1-secret")
        o1 = _SQLiteOwner(owner_db, kind="first", key=(backend, "default", "turn-1"))
        try:
            async with _make_app(store, calls) as app:
                # Turn 1: fresh managed root delivery completes at epoch 1 -> released at epoch 2.
                assert await _deliver_first_text_run(app, o1, pin=pin1) is None
                assert len(calls) == 1
                s1 = await store.load(sid)
                assert s1 is not None and s1.status is SessionStatus.COMPLETED and s1.run_epoch == 2

                # Verify runtime store wrapper supports the private historical receipt lookup
                # on the real completed turn (which carries its native owed-outcome mutation).
                prep1 = o1.stored_preparation()
                assert prep1 is not None
                t1_events = await store.query_events(
                    EventQuery(
                        session_id=sid,
                        interaction_id=prep1.expectation.interaction_id,
                        event_type=EventType.INTERACTION_COMPLETED,
                        order_by=EventOrder.SEQUENCE_DESC,
                        limit=2,
                    )
                )
                assert len(t1_events) == 1
                cp1 = await store.load_checkpoint(sid)
                assert cp1 is not None
                # Repeat Turn 1 immediately: ADMITTED + exact content-free completion proof.
                rep1 = await _deliver_first_text_run(
                    app,
                    _SQLiteOwner(owner_db, kind="first", key=(backend, "default", "turn-1")),
                    pin=pin1,
                )
                assert isinstance(rep1, _FirstDeliveryProbeResult)
                assert rep1.status is _FirstDeliveryProbeStatus.ADMITTED
                assert type(rep1.completion) is _CompletedDeliveryProof
                assert rep1.completion == _CompletedDeliveryProof(
                    session_id=sid,
                    session_instance_id=s1.instance_id,
                    interaction_id=prep1.expectation.interaction_id,
                    admitted_run_epoch=1,
                    released_run_epoch=2,
                    completion_event_id=t1_events[0].event.id,
                )
                assert "prompt-turn-1-secret" not in repr(rep1.completion)
                assert "reply-secret-1" not in repr(rep1.completion)
                assert len(calls) == 1

                # Turn 2: settled managed delivery on the same session completes at epoch 3 -> 4.
                pin2 = _SettledDeliveryPin(
                    session_id=sid,
                    session_instance_id=s1.instance_id,
                    expected_run_epoch=2,
                    agent_name="plain",
                    text="prompt-turn-2-secret",
                )
                o2 = _SQLiteOwner(owner_db, kind="settled", key=(backend, "default", "turn-2"))
                assert await _deliver_settled_text_resume(app, o2, pin=pin2) is None
                assert len(calls) == 2
                s2 = await store.load(sid)
                assert s2 is not None and s2.status is SessionStatus.COMPLETED and s2.run_epoch == 4
                prep2 = o2.stored_preparation()
                assert prep2 is not None
                t2_events = await store.query_events(
                    EventQuery(
                        session_id=sid,
                        interaction_id=prep2.interaction_id,
                        event_type=EventType.INTERACTION_COMPLETED,
                        order_by=EventOrder.SEQUENCE_DESC,
                        limit=2,
                    )
                )
                assert len(t2_events) == 1

                # Ordinary unkeyed run control still behaves identically.
                unkeyed = [
                    ev
                    async for ev in app.run(
                        RunRequest(agent_name="plain", messages=[Message.text("user", "plain")])
                    )
                ]
                assert unkeyed[-1].type is EventType.SESSION_COMPLETED and len(calls) == 3

            # Reopen SQLite (or fresh app on memory): BOTH Turn 1 and Turn 2 remain provably
            # completed with zero writes and zero extra model calls.
            if backend == "sqlite":
                await store.close()
                store = SQLiteSessionStore(tmp_path / db_name)
            tx_before = await store.load_transcript(sid)
            ev_before = await store.load_events(sid)
            cp_before = await store.load_checkpoint(sid)
            async with _make_app(store, calls) as reopened:
                r1 = await _deliver_first_text_run(
                    reopened,
                    _SQLiteOwner(owner_db, kind="first", key=(backend, "default", "turn-1")),
                    pin=pin1,
                )
                r2 = await _deliver_settled_text_resume(
                    reopened,
                    _SQLiteOwner(owner_db, kind="settled", key=(backend, "default", "turn-2")),
                    pin=pin2,
                )
                assert (
                    isinstance(r1, _FirstDeliveryProbeResult) and r1.completion == rep1.completion
                )
                assert isinstance(r2, _SettledDeliveryProbeResult)
                assert r2.status is _SettledDeliveryProbeStatus.ADMITTED
                assert r2.completion == _CompletedDeliveryProof(
                    session_id=sid,
                    session_instance_id=s1.instance_id,
                    interaction_id=prep2.interaction_id,
                    admitted_run_epoch=3,
                    released_run_epoch=4,
                    completion_event_id=t2_events[0].event.id,
                )
                assert len(calls) == 3
                assert await store.load_transcript(sid) == tx_before
                assert await store.load_events(sid) == ev_before
                assert await store.load_checkpoint(sid) == cp_before
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_no_completion_before_during_interrupted_or_competing_turn(
    backend: str, tmp_path: Path
) -> None:
    async def scenario() -> None:
        store = _make_store(backend, tmp_path, f"no-proof-{backend}.db")
        calls: list[int] = []
        entered = asyncio.Event()
        release = asyncio.Event()
        owner_db = tmp_path / "no-proof-owners.db"
        try:
            async with _make_app(
                store, calls, gate_call=1, entered=entered, release=release
            ) as app:
                # 1. Before submit (lost prep ack): UNKNOWN and completion is None.
                unsub_pin = _FirstDeliveryPin(f"unsub-{backend}", "plain", "hi")
                with pytest.raises(_FirstDeliveryUncertain):
                    await _deliver_first_text_run(
                        app,
                        _SQLiteOwner(
                            owner_db,
                            kind="first",
                            key=(backend, "default", "u"),
                            lose_prep_ack=True,
                        ),
                        pin=unsub_pin,
                    )
                u_rep = await _deliver_first_text_run(
                    app,
                    _SQLiteOwner(owner_db, kind="first", key=(backend, "default", "u")),
                    pin=unsub_pin,
                )
                assert isinstance(u_rep, _FirstDeliveryProbeResult)
                assert (
                    u_rep.status is _FirstDeliveryProbeStatus.UNKNOWN and u_rep.completion is None
                )

                # 2. During gated execution: repeat observes ADMITTED with completion=None;
                # cancelling leaves session interrupted, and a later COMPLETED turn still does
                # not confer completion on the interrupted original turn.
                int_sid = f"int-{backend}"
                int_pin = _FirstDeliveryPin(int_sid, "plain", "slow")
                o_int = _SQLiteOwner(owner_db, kind="first", key=(backend, "default", "int"))
                task = asyncio.create_task(_deliver_first_text_run(app, o_int, pin=int_pin))
                try:
                    await asyncio.wait_for(entered.wait(), timeout=5)
                    in_flight = await _deliver_first_text_run(
                        app,
                        _SQLiteOwner(owner_db, kind="first", key=(backend, "default", "int")),
                        pin=int_pin,
                    )
                    assert isinstance(in_flight, _FirstDeliveryProbeResult)
                    assert (
                        in_flight.status is _FirstDeliveryProbeStatus.ADMITTED
                        and in_flight.completion is None
                    )
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                finally:
                    release.set()
                    await asyncio.gather(task, return_exceptions=True)
                assert len(calls) == 1 and app._admission.in_flight == 0

                # Run an unrelated ordinary turn to completion so session.status is COMPLETED.
                async for _ in app.resume(
                    ResumeRequest(session_id=int_sid, messages=[Message.text("user", "later")])
                ):
                    pass
                later_sess = await store.load(int_sid)
                assert later_sess is not None and later_sess.status is SessionStatus.COMPLETED
                assert len(calls) == 2

                after_later = await _deliver_first_text_run(
                    app,
                    _SQLiteOwner(owner_db, kind="first", key=(backend, "default", "int")),
                    pin=int_pin,
                )
                assert isinstance(after_later, _FirstDeliveryProbeResult)
                assert (
                    after_later.status is _FirstDeliveryProbeStatus.ADMITTED
                    and after_later.completion is None
                )
                assert len(calls) == 2
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())


def test_excludes_recovery_queued_deferred_ambiguous_pruned_and_revoked(
    tmp_path: Path, monkeypatch
) -> None:
    rules = (SessionAccessRule(allow_all=True),)
    full_scope = SessionAccessScope(
        read=rules, inspect_state=rules, create=rules, execute=rules, modify=rules, delete=rules
    )

    class _Policy(ResourceAccessPolicy):
        authority = "auth-proof"

        def __init__(self) -> None:
            self.grant = full_scope

        async def resolve(self, subject: str) -> SessionAccessScope:
            return self.grant if subject == "t-a" else SessionAccessScope()

    async def scenario() -> None:
        policy = _Policy()
        store = InMemorySessionStore()
        calls: list[int] = []
        owner_db = tmp_path / "edge-owners.db"
        async with _make_app(store, calls, policy=policy) as app:
            scoped = await admit_access(app, "t-a")
            async for _ in scoped.run(
                RunRequest(
                    agent_name="plain", session_id="seed", messages=[Message.text("user", "s")]
                )
            ):
                pass
            seeded = await store.load("seed")
            assert seeded is not None and seeded.invocation.resource_access is not None
            binding = seeded.invocation.resource_access

            sid = "edge-1"
            pin = _FirstDeliveryPin(sid, "plain", "go")
            o1 = _SQLiteOwner(owner_db, kind="first", key=("mem", "t-a", "edge-1"))
            async with execution_access(binding, policy, {}, store=store, session_id=sid):
                assert await _deliver_first_text_run(app, o1, pin=pin) is None
                prep = o1.stored_preparation()
                assert prep is not None
                baseline = await _probe_first_text_delivery(app, pin=pin, preparation=prep)
                assert baseline.completion is not None

                # 1. Recovery claim, queued handoff (status_changed=False), and deferred RUNNING
                # settlement must all suppress completion proof while keeping ADMITTED.
                orig_load = store._load_historical_interaction_settlement_receipt

                async def make_variant(update: dict):
                    async def fake_load(*args, **kwargs):
                        real = await orig_load(*args, **kwargs)
                        return real.model_copy(update=update)

                    with patch.object(
                        store, "_load_historical_interaction_settlement_receipt", fake_load
                    ):
                        return await _probe_first_text_delivery(app, pin=pin, preparation=prep)

                for update in (
                    {"recovery_claim_id": "claim-1"},
                    {"status_changed": False},
                    {"to_status": SessionStatus.RUNNING},
                ):
                    res = await make_variant(update)
                    assert res.status is _FirstDeliveryProbeStatus.ADMITTED
                    assert res.completion is None

                # 2. Ambiguous duplicate INTERACTION_COMPLETED events suppress proof.
                orig_query = store.query_events

                async def dup_query(*args, **kwargs):
                    rows = await orig_query(*args, **kwargs)
                    return [*rows, *rows] if rows else rows

                with patch.object(store, "query_events", dup_query):
                    dup_res = await _probe_first_text_delivery(app, pin=pin, preparation=prep)
                assert dup_res.status is _FirstDeliveryProbeStatus.ADMITTED
                assert dup_res.completion is None

                # 3. Mid-read revocation and cancellation propagate without disclosing proof.
                async def revoking_query(*args, **kwargs):
                    rows = await orig_query(*args, **kwargs)
                    policy.grant = replace(full_scope, inspect_state=())
                    return rows

                with (
                    patch.object(store, "query_events", revoking_query),
                    pytest.raises(ResourceAccessDenied),
                ):
                    await _probe_first_text_delivery(app, pin=pin, preparation=prep)
                policy.grant = full_scope

                async def cancelling_query(*args, **kwargs):
                    raise asyncio.CancelledError()

                with (
                    patch.object(store, "query_events", cancelling_query),
                    pytest.raises(asyncio.CancelledError),
                ):
                    await _probe_first_text_delivery(app, pin=pin, preparation=prep)

                # 4. Mid-read replacement drops completion proof.
                async def replacing_query(*args, **kwargs):
                    rows = await orig_query(*args, **kwargs)
                    await store.delete_session(sid)
                    return rows

                with patch.object(store, "query_events", replacing_query):
                    rep_res = await _probe_first_text_delivery(app, pin=pin, preparation=prep)
                assert rep_res.status is _FirstDeliveryProbeStatus.ADMITTED
                assert rep_res.completion is None

            # 5. Pruned RELEASE/CREATE ledger leaves no completion proof.
            pr_sid = "pruned-1"
            pr_pin = _FirstDeliveryPin(pr_sid, "plain", "go")
            o_pr = _SQLiteOwner(owner_db, kind="first", key=("mem", "default", "pr"))
            assert await _deliver_first_text_run(app, o_pr, pin=pr_pin) is None
            monkeypatch.setattr(
                invocation_contracts, "INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_ITEMS", 2
            )
            async for _ in app.resume(
                ResumeRequest(session_id=pr_sid, messages=[Message.text("user", "t2")])
            ):
                pass
            pr_res = await _probe_first_text_delivery(
                app, pin=pr_pin, preparation=o_pr.stored_preparation()
            )
            assert pr_res.status is _FirstDeliveryProbeStatus.UNKNOWN and pr_res.completion is None

    asyncio.run(scenario())


def test_redaction_preserves_original_delivery_intent_across_reopen(tmp_path: Path) -> None:
    from pydantic import SecretStr

    from cayu.runtime._delivery_support import _matches_delivery_source
    from cayu.runtime._first_delivery import _FirstDeliveryConflict
    from cayu.runtime._settled_delivery import _SettledDeliveryConflict
    from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
    from cayu.vaults.redaction import SecretRedactor

    async def scenario():
        db = tmp_path / "redaction.db"
        owner_db = tmp_path / "owners.db"
        left, right = "example-marker-left", "example-marker-right"
        redactor = SecretRedactor([left, right])
        seen = []
        calls = []

        class RecordingProvider(_PortableTestProvider):
            async def stream(self, request):
                seen.append(request.messages)
                async for event in super().stream(request):
                    yield event

        codec = PublicAuthorityAliasCodec(
            PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr("A" * 43)})
        )

        def make_app(redaction):
            store = SQLiteSessionStore(db, public_authority_alias_codec=codec)
            app = CayuApp(
                session_store=store,
                owned_resources=(store,),
                enable_logging=False,
                secret_redactor=redaction,
            )
            app.register_provider(RecordingProvider(calls), default=True)
            app.register_agent(AgentSpec(name="plain", model="plain"))
            return app

        def owner(kind):
            return _SQLiteOwner(owner_db, kind=kind, key=("sqlite", "reader", kind))

        sid = "redaction"
        first = _FirstDeliveryPin(sid, "plain", "start " + left)
        async with make_app(redactor) as app:
            assert await _deliver_first_text_run(app, owner("first"), pin=first) is None
            session = await app.session_store.load(sid)
            assert session is not None
            settled = _SettledDeliveryPin(
                sid, session.instance_id, session.run_epoch, "plain", "continue " + left
            )
            assert await _deliver_settled_text_resume(app, owner("settled"), pin=settled) is None
            transcript = await app.session_store.load_transcript(sid)
            for index, (kind, pin) in enumerate((("first", first), ("settled", settled))):
                projected = Message.text("user", redactor.redact_text(pin.text))
                assert projected in seen[index] and projected in transcript
                prep = owner(kind).stored_preparation()
                assert prep is not None and prep.intent_sha256 == pin.intent_sha256
                assert left not in owner(kind)._dump(prep)
                other = replace(pin, text=pin.text.replace(left, right), intent_sha256="")
                assert redactor.redact_text(pin.text) == redactor.redact_text(other.text)
                assert pin.intent_sha256 != other.intent_sha256
                original = Message.text("user", pin.text)
                assert not _matches_delivery_source(
                    app, pin.text, Message.text("user", other.text), (projected,)
                )
                assert not _matches_delivery_source(app, pin.text, original, (original,))
                assert not _matches_delivery_source(app, pin.text, original, (projected, projected))
                if isinstance(other, _FirstDeliveryPin):
                    with pytest.raises(_FirstDeliveryConflict):
                        await _deliver_first_text_run(app, owner(kind), pin=other)
                else:
                    with pytest.raises(_SettledDeliveryConflict):
                        await _deliver_settled_text_resume(app, owner(kind), pin=other)
            assert left not in repr(seen) and left not in repr(transcript)

        # A reader uses the saved command identity even if the redactor changed.
        async with make_app(SecretRedactor()) as app:
            one = await _deliver_first_text_run(app, owner("first"), pin=first)
            two = await _deliver_settled_text_resume(app, owner("settled"), pin=settled)
            assert one and one.completion and one.completion.released_run_epoch == 2
            assert two and two.completion and two.completion.released_run_epoch == 4
            assert await app.session_store.load_transcript(sid) == transcript
            assert calls == [1, 2]

    asyncio.run(scenario())


def test_known_refusals_leave_delivery_elections_available(tmp_path: Path) -> None:
    from cayu.deadlines import (
        ExecutionDeadline,
        ExecutionDeadlineExceeded,
        HandlerTimeLimit,
        bind_execution_deadline,
        default_run_deadline,
    )
    from cayu.tasks.handler_cancellation import TaskCancellationRequested, TaskCancellationSignal

    async def scenario():
        store = InMemorySessionStore()
        calls = []
        pin = _FirstDeliveryPin("refused", "plain", "start")
        owner = _SQLiteOwner(
            tmp_path / "events.db", kind="first", key=("memory", "reader", "initial")
        )
        expired = ExecutionDeadline.after(0)
        async with _make_app(store, calls) as app:

            async def deliver():
                return await _deliver_first_text_run(app, owner, pin=pin)

            with patch.object(owner, "elect_delivery", wraps=owner.elect_delivery) as election:
                with bind_execution_deadline(expired), pytest.raises(ExecutionDeadlineExceeded):
                    await deliver()
                with default_run_deadline(expired), pytest.raises(ExecutionDeadlineExceeded):
                    await deliver()
                async with HandlerTimeLimit(60) as outer, HandlerTimeLimit(60) as inner:
                    outer._deadline = ExecutionDeadline.after(0, scope="task_handler")
                    with pytest.raises(ExecutionDeadlineExceeded):
                        await deliver()
                    assert outer.sessions_started == inner.sessions_started == 0
                signal = TaskCancellationSignal()
                signal.request()
                with (
                    signal.bind(),
                    TaskCancellationSignal().bind(),
                    pytest.raises(TaskCancellationRequested),
                ):
                    await deliver()

                async def cancelled():
                    task = asyncio.current_task()
                    assert task is not None
                    task.cancel()
                    await deliver()

                with pytest.raises(asyncio.CancelledError):
                    await asyncio.create_task(cancelled())
                election.assert_not_awaited()
            assert not calls and await store.load(pin.session_id) is None
            # No reservation exists, so a healthy caller can win this event.
            assert await deliver() is None
            prep = owner.stored_preparation()
            with signal.bind():
                result = await _probe_first_text_delivery(app, pin=pin, preparation=prep)
            assert result.completion and calls == [1]

            completed = await store.load(pin.session_id)
            assert completed is not None
            next_pin = _SettledDeliveryPin(
                completed.id, completed.instance_id, completed.run_epoch, "plain", "follow-up"
            )
            next_owner = _SQLiteOwner(
                tmp_path / "events.db", kind="settled", key=("memory", "reader", "next")
            )
            with (
                patch.object(
                    next_owner, "elect_delivery", wraps=next_owner.elect_delivery
                ) as resume,
                bind_execution_deadline(expired),
                pytest.raises(ExecutionDeadlineExceeded),
            ):
                await _deliver_settled_text_resume(app, next_owner, pin=next_pin)
            resume.assert_not_awaited()
            assert await store.load(completed.id) == completed and calls == [1]
            assert await _deliver_settled_text_resume(app, next_owner, pin=next_pin) is None
            assert calls == [1, 2]

    asyncio.run(scenario())


@pytest.mark.parametrize("settled", [False, True])
def test_managed_interruption_restores_worker_cancellation_state(
    tmp_path: Path, settled: bool
) -> None:
    from cayu._task_wait import cancellation_in_progress, note_consumed_cancellation
    from cayu.sessions.requests import InterruptSessionRequest

    async def scenario():
        store = InMemorySessionStore()
        calls = []
        entered, release = asyncio.Event(), asyncio.Event()
        sid = "interrupt"
        owner_db = tmp_path / "events.db"

        def owner(kind):
            return _SQLiteOwner(owner_db, kind=kind, key=("memory", "reader", kind))

        async with _make_app(
            store, calls, gate_call=2 if settled else 1, entered=entered, release=release
        ) as app:
            first = _FirstDeliveryPin(sid, "plain", "first")
            if settled:
                await _deliver_first_text_run(app, owner("first"), pin=first)
                session = await store.load(sid)
                assert session is not None
                pin = _SettledDeliveryPin(
                    sid, session.instance_id, session.run_epoch, "plain", "next"
                )

            async def worker():
                if settled:
                    await _deliver_settled_text_resume(app, owner("settled"), pin=pin)
                else:
                    await _deliver_first_text_run(app, owner("first"), pin=first)
                task = asyncio.current_task()
                assert task is not None and not task.cancelling()
                assert not cancellation_in_progress()
                # A later drain must also restore any state the caller brought into it.
                note_consumed_cancellation()
                other = _FirstDeliveryPin("another", "plain", "new")
                assert (
                    await _deliver_first_text_run(
                        app,
                        _SQLiteOwner(owner_db, kind="first", key=("memory", "reader", "another")),
                        pin=other,
                    )
                    is None
                )
                assert cancellation_in_progress()

            work = asyncio.create_task(worker())
            try:
                await asyncio.wait_for(entered.wait(), 10)
                async for _ in app.interrupt_session(InterruptSessionRequest(session_id=sid)):
                    pass
                await asyncio.wait_for(work, 20)
            finally:
                release.set()
                if not work.done():
                    work.cancel()
                await asyncio.gather(work, return_exceptions=True)
            interrupted = await store.load(sid)
            assert interrupted is not None and interrupted.status is SessionStatus.INTERRUPTED
            if settled:
                probe = await _deliver_settled_text_resume(app, owner("settled"), pin=pin)
            else:
                probe = await _deliver_first_text_run(app, owner("first"), pin=first)
            assert probe and probe.completion is None
            assert len(calls) == (3 if settled else 2)

    asyncio.run(scenario())


def test_cancellation_during_election_keeps_uncertain_reservation(tmp_path: Path) -> None:
    from cayu.tasks.handler_cancellation import TaskCancellationRequested, TaskCancellationSignal

    async def scenario():
        store = InMemorySessionStore()
        calls = []
        pin = _FirstDeliveryPin("during-election", "plain", "start")
        signal = TaskCancellationSignal()

        class CancellingOwner(_SQLiteOwner):
            async def elect_delivery(self, pin):
                election = await super().elect_delivery(pin)
                signal.request()
                return election

        path = tmp_path / "owner.db"
        key = ("memory", "reader", "first")
        async with _make_app(store, calls) as app:
            owner = CancellingOwner(path, kind="first", key=key)
            with signal.bind(), pytest.raises(TaskCancellationRequested):
                await _deliver_first_text_run(app, owner, pin=pin)
            assert owner.stored_preparation() is None
            duplicate = _SQLiteOwner(path, kind="first", key=key)
            result = await _deliver_first_text_run(app, duplicate, pin=pin)
            assert result and result.status is _FirstDeliveryProbeStatus.UNKNOWN
            assert result.proof is None and result.completion is None
            assert not calls and await store.load(pin.session_id) is None

    asyncio.run(scenario())
