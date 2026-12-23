"""Tests for private opt-in first-message root creation delivery and no-write probe."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    execution_deadline_scope,
)
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.resource_access import ResourceAccessPolicy, admit_access, execution_access
from cayu.runtime._checkpoint_store import (
    _RuntimeCheckpointSessionStore,
    load_runtime_session_checkpoint_snapshot,
)
from cayu.runtime._first_delivery import (
    _deliver_first_text_run,
    _FirstDeliveryConflict,
    _FirstDeliveryElection,
    _FirstDeliveryHandoff,
    _FirstDeliveryPin,
    _FirstDeliveryPreparation,
    _FirstDeliveryProbeResult,
    _FirstDeliveryProbeStatus,
    _FirstDeliveryUncertain,
    _probe_first_text_delivery,
)
from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed
from cayu.runtime.public_authority import PUBLIC_AUTHORITY_ALIAS_PREFIX
from cayu.sessions import InMemorySessionStore, SessionStatus
from cayu.sessions import _checkpoint_preservation as checkpoint_preservation
from cayu.sessions import _invocation_lifecycle as invocation_contracts
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope
from cayu.sessions._invocation_lifecycle import (
    CreateInvocationCommand,
    InvocationCreationExpectation,
    InvocationCreationProof,
    InvocationMutationResult,
)
from cayu.sessions._invocation_scope import (
    _activate_session_run_fence,
    _deactivate_session_run_fence,
)
from cayu.sessions.checkpoints import CHECKPOINT_SCHEMA_VERSION_KEY
from cayu.storage import SQLiteSessionStore


class _SQLiteTestFirstDeliveryOwner:
    """Durable SQLite application owner for one scoped first-delivery event."""

    def __init__(
        self,
        db_path: Path,
        *,
        store_identity: str,
        access_scope: str,
        event_key: str,
        lose_reservation_ack: bool = False,
        lose_preparation_ack: bool = False,
        corrupt_preparation_ack: bool = False,
    ) -> None:
        self.db_path = db_path
        self.key = (store_identity, access_scope, event_key)
        self.lose_reservation_ack = lose_reservation_ack
        self.lose_preparation_ack = lose_preparation_ack
        self.corrupt_preparation_ack = corrupt_preparation_ack
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS first_deliveries ("
                "store_identity TEXT NOT NULL, access_scope TEXT NOT NULL, event_key TEXT NOT NULL, "
                "reservation_id TEXT NOT NULL, attempt_nonce TEXT NOT NULL, "
                "intent_sha256 TEXT NOT NULL, preparation_json TEXT, "
                "PRIMARY KEY (store_identity, access_scope, event_key))"
            )

    @staticmethod
    def _dump_prep(prep: _FirstDeliveryPreparation) -> str:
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

    @staticmethod
    def _load_prep(raw: str | None) -> _FirstDeliveryPreparation | None:
        if raw is None:
            return None
        data = json.loads(raw)
        return _FirstDeliveryPreparation(
            session_id=data["session_id"],
            intent_sha256=data["intent_sha256"],
            reservation_id=data["reservation_id"],
            attempt_nonce=data["attempt_nonce"],
            expectation=InvocationCreationExpectation.model_validate(data["expectation"]),
        )

    async def elect_delivery(self, pin: _FirstDeliveryPin) -> _FirstDeliveryElection:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT reservation_id, intent_sha256, preparation_json FROM first_deliveries "
                "WHERE store_identity = ? AND access_scope = ? AND event_key = ?",
                self.key,
            ).fetchone()
            if row is not None:
                res_id, stored_intent, prep_raw = row
                if stored_intent != pin.intent_sha256:
                    raise _FirstDeliveryConflict("Stored delivery pin conflicts with caller pin.")
                return _FirstDeliveryElection(
                    elected=False, reservation_id=res_id, preparation=self._load_prep(prep_raw)
                )
            res_id, nonce = f"res_{uuid4().hex}", f"nonce_{uuid4().hex}"
            conn.execute(
                "INSERT INTO first_deliveries VALUES (?, ?, ?, ?, ?, ?, NULL)",
                (*self.key, res_id, nonce, pin.intent_sha256),
            )
            conn.commit()
        if self.lose_reservation_ack:
            raise RuntimeError("simulated lost reservation acknowledgement")
        return _FirstDeliveryElection(elected=True, reservation_id=res_id, attempt_nonce=nonce)

    async def acknowledge_preparation(
        self,
        election: _FirstDeliveryElection,
        preparation: _FirstDeliveryPreparation,
    ) -> _FirstDeliveryPreparation:
        prep_json = self._dump_prep(preparation)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "UPDATE first_deliveries SET preparation_json = ? "
                "WHERE store_identity = ? AND access_scope = ? AND event_key = ? "
                "AND reservation_id = ? AND attempt_nonce = ? AND intent_sha256 = ? "
                "AND preparation_json IS NULL",
                (
                    prep_json,
                    *self.key,
                    election.reservation_id,
                    election.attempt_nonce,
                    preparation.intent_sha256,
                ),
            )
            if cur.rowcount != 1:
                raise _FirstDeliveryUncertain("Preparation slot was not available.")
            conn.commit()
        if self.lose_preparation_ack:
            raise RuntimeError("simulated lost preparation acknowledgement")
        if self.corrupt_preparation_ack:
            bad = preparation.expectation.model_copy(update={"command_sha256": "0" * 64})
            return replace(preparation, expectation=bad)
        return preparation

    def stored_preparation(self) -> _FirstDeliveryPreparation | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT preparation_json FROM first_deliveries "
                "WHERE store_identity = ? AND access_scope = ? AND event_key = ?",
                self.key,
            ).fetchone()
        return None if row is None else self._load_prep(row[0])

    def has_reservation(self) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT 1 FROM first_deliveries "
                "WHERE store_identity = ? AND access_scope = ? AND event_key = ?",
                self.key,
            ).fetchone()
        return row is not None


def _make_store(backend: str, tmp_path: Path, name: str = "s.db"):
    return InMemorySessionStore() if backend == "memory" else SQLiteSessionStore(tmp_path / name)


def _make_app(
    store, *, on_model=None, policy: ResourceAccessPolicy | None = None, owned_resources=()
) -> CayuApp:
    calls = 0

    def respond(_req):
        nonlocal calls
        calls += 1
        if on_model is not None:
            on_model(calls)
        return [ModelStreamEvent.text_delta(f"ok-{calls}"), ModelStreamEvent.completed()]

    app = CayuApp(
        session_store=store,
        enable_logging=False,
        resource_access_policy=policy,
        owned_resources=owned_resources,
    )
    app.register_provider(ScriptedModelProvider(response_factory=respond), default=True)
    app.register_agent(AgentSpec(name="plain", model="plain"))
    return app


async def _drain_first(app: CayuApp, owner, pin: _FirstDeliveryPin):
    outcome = await _deliver_first_text_run(app, owner, pin=pin)
    if isinstance(outcome, _FirstDeliveryProbeResult):
        return False, outcome
    assert outcome is None
    return True, None


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_first_delivery_ordinary_repeat_interrupted_and_lifecycle(
    backend: str, tmp_path: Path
) -> None:
    async def scenario() -> None:
        db_name = f"first-{backend}.db"
        store = _make_store(backend, tmp_path, db_name)
        provider_calls: list[int] = []
        entered_provider = asyncio.Event()
        block_provider = asyncio.Event()

        class _GatedProvider(ModelProvider):
            name = "gated"

            async def stream(self, request):
                call_num = len(provider_calls) + 1
                provider_calls.append(call_num)
                if call_num == 3:
                    entered_provider.set()
                    await block_provider.wait()
                yield ModelStreamEvent.text_delta(f"ok-{call_num}")
                yield ModelStreamEvent.completed()

        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(_GatedProvider(), default=True)
        app.register_agent(AgentSpec(name="plain", model="plain"))
        try:
            async with app:
                # 1. Ordinary unkeyed app.run keeps working unchanged.
                unkeyed_events = [
                    ev
                    async for ev in app.run(
                        RunRequest(agent_name="plain", messages=[Message.text("user", "unkeyed")])
                    )
                ]
                assert unkeyed_events[-1].type is EventType.SESSION_COMPLETED
                assert len(provider_calls) == 1

                # 2. First delivery succeeds once; real projection runs; secret stays out of owner DB.
                secret = f"secret-first-prompt-{uuid4().hex}"
                sid = f"first-ok-{backend}"
                pin = _FirstDeliveryPin(session_id=sid, agent_name="plain", text=secret)
                assert secret not in repr(pin)
                owner_db = tmp_path / "owner.db"
                o1 = _SQLiteTestFirstDeliveryOwner(
                    owner_db, store_identity=backend, access_scope="default", event_key="ev-ok"
                )
                projected_ok: list[str] = []
                orig_project = app._project_emitted_event_for_public_api

                async def spy_project(ev):
                    out = await orig_project(ev)
                    projected_ok.append(out.type)
                    return out

                with patch.object(app, "_project_emitted_event_for_public_api", spy_project):
                    entered, probe = await _drain_first(app, o1, pin)
                assert entered and probe is None and projected_ok[-1] is EventType.SESSION_COMPLETED
                loaded_ok = await store.load(sid)
                assert loaded_ok is not None and loaded_ok.status is SessionStatus.COMPLETED
                assert len(provider_calls) == 2
                assert secret.encode() not in owner_db.read_bytes()

                # Repeated caller observes ADMITTED read-only with zero writes and zero model calls.
                tx_before = await store.load_transcript(sid)
                ev_before = await store.load_events(sid)
                o2 = _SQLiteTestFirstDeliveryOwner(
                    owner_db, store_identity=backend, access_scope="default", event_key="ev-ok"
                )
                rep_entered, rep_probe = await _drain_first(app, o2, pin)
                assert not rep_entered and rep_probe is not None
                assert rep_probe.status is _FirstDeliveryProbeStatus.ADMITTED
                assert type(rep_probe.proof) is InvocationCreationProof
                assert rep_probe.proof.admitted_run_epoch == 1
                assert len(provider_calls) == 2
                assert await store.load_transcript(sid) == tx_before
                assert await store.load_events(sid) == ev_before

                # 3. Interrupted mid-provider execution is positively observed by restarted worker.
                int_sid = f"first-int-{backend}"
                int_pin = _FirstDeliveryPin(session_id=int_sid, agent_name="plain", text="slow")
                o_int1 = _SQLiteTestFirstDeliveryOwner(
                    owner_db, store_identity=backend, access_scope="default", event_key="ev-int"
                )
                w1 = asyncio.create_task(_drain_first(app, o_int1, int_pin))
                try:
                    await asyncio.wait_for(entered_provider.wait(), timeout=5)
                    w1.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await w1
                finally:
                    block_provider.set()
                    if not w1.done():
                        w1.cancel()
                    await asyncio.gather(w1, return_exceptions=True)
                assert len(provider_calls) == 3

                int_tx_before = await store.load_transcript(int_sid)
                int_ev_before = await store.load_events(int_sid)
                o_int2 = _SQLiteTestFirstDeliveryOwner(
                    owner_db, store_identity=backend, access_scope="default", event_key="ev-int"
                )
                int_entered, int_probe = await _drain_first(app, o_int2, int_pin)
                assert not int_entered and int_probe is not None
                assert int_probe.status is _FirstDeliveryProbeStatus.ADMITTED
                assert len(provider_calls) == 3
                assert await store.load_transcript(int_sid) == int_tx_before
                assert await store.load_events(int_sid) == int_ev_before

                # 4. Cancellation during real projection closes stream and releases app count cleanly.
                close_sid = f"first-close-{backend}"
                close_pin = _FirstDeliveryPin(session_id=close_sid, agent_name="plain", text="c")
                o_close = _SQLiteTestFirstDeliveryOwner(
                    owner_db, store_identity=backend, access_scope="default", event_key="ev-close"
                )
                seen_first = asyncio.Event()
                hold_project = asyncio.Event()

                async def pause_on_first_projection(ev):
                    out = await orig_project(ev)
                    seen_first.set()
                    await hold_project.wait()
                    return out

                with patch.object(
                    app, "_project_emitted_event_for_public_api", pause_on_first_projection
                ):
                    c_task = asyncio.create_task(
                        _deliver_first_text_run(app, o_close, pin=close_pin)
                    )
                    try:
                        await asyncio.wait_for(seen_first.wait(), timeout=5)
                        c_task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await c_task
                    finally:
                        hold_project.set()
                        await asyncio.gather(c_task, return_exceptions=True)
                o_close_rep = _SQLiteTestFirstDeliveryOwner(
                    owner_db, store_identity=backend, access_scope="default", event_key="ev-close"
                )
                c_entered, c_probe = await _drain_first(app, o_close_rep, close_pin)
                assert not c_entered and c_probe is not None
                assert c_probe.status is _FirstDeliveryProbeStatus.ADMITTED

            # 5. Closed app declines fresh keys without reserving, declines repeat & direct probe;
            # a new app can dispatch that untouched fresh key cleanly.
            closed_pin = _FirstDeliveryPin(
                session_id=f"after-close-{backend}", agent_name="plain", text="x"
            )
            o_closed = _SQLiteTestFirstDeliveryOwner(
                owner_db, store_identity=backend, access_scope="default", event_key="ev-closed"
            )
            with pytest.raises(ApplicationAdmissionsSealed):
                await _drain_first(app, o_closed, closed_pin)
            assert not o_closed.has_reservation()
            assert await store.load(closed_pin.session_id) is None

            o_dup_closed = _SQLiteTestFirstDeliveryOwner(
                owner_db, store_identity=backend, access_scope="default", event_key="ev-ok"
            )
            with pytest.raises(ApplicationAdmissionsSealed):
                await _drain_first(app, o_dup_closed, pin)
            with pytest.raises(ApplicationAdmissionsSealed):
                await _probe_first_text_delivery(app, pin=pin, preparation=o1.stored_preparation())

            if backend == "sqlite":
                await store.close()
                store = SQLiteSessionStore(tmp_path / db_name)
            fresh_calls: list[int] = []
            async with _make_app(store, on_model=fresh_calls.append) as reopened_app:
                o_fresh = _SQLiteTestFirstDeliveryOwner(
                    owner_db, store_identity=backend, access_scope="default", event_key="ev-closed"
                )
                f_entered, f_probe = await _drain_first(reopened_app, o_fresh, closed_pin)
                assert f_entered and f_probe is None and len(fresh_calls) == 1
                fresh_sess = await store.load(closed_pin.session_id)
                assert fresh_sess is not None and fresh_sess.status is SessionStatus.COMPLETED
                reopened = await _probe_first_text_delivery(
                    reopened_app, pin=pin, preparation=o1.stored_preparation()
                )
                assert reopened.status is _FirstDeliveryProbeStatus.ADMITTED
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())


def test_first_delivery_shutdown_waits_during_election(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        calls: list[int] = []
        owner_db = tmp_path / "shutdown-owner.db"
        entered_election = asyncio.Event()
        release_election = asyncio.Event()

        class _PausedElectionOwner(_SQLiteTestFirstDeliveryOwner):
            async def elect_delivery(self, pin: _FirstDeliveryPin) -> _FirstDeliveryElection:
                entered_election.set()
                await release_election.wait()
                return await super().elect_delivery(pin)

        app = _make_app(store, on_model=calls.append)
        pin1 = _FirstDeliveryPin("shut-1", "plain", "first")
        pin2 = _FirstDeliveryPin("shut-2", "plain", "second")
        o1 = _PausedElectionOwner(
            owner_db, store_identity="mem", access_scope="default", event_key="shut-1"
        )
        o2 = _SQLiteTestFirstDeliveryOwner(
            owner_db, store_identity="mem", access_scope="default", event_key="shut-2"
        )

        deliver_task = asyncio.create_task(_drain_first(app, o1, pin1))
        await asyncio.wait_for(entered_election.wait(), timeout=5)
        close_task = asyncio.create_task(app.aclose())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert app.lifecycle_state == "closing"
        assert not close_task.done()

        # New key while shutdown is waiting on election is refused and left unreserved.
        with pytest.raises(ApplicationAdmissionsSealed):
            await _drain_first(app, o2, pin2)
        assert not o2.has_reservation()

        release_election.set()
        entered, probe = await deliver_task
        outcome = await close_task
        assert outcome.settled
        assert entered and probe is None and len(calls) == 1
        s1 = await store.load("shut-1")
        assert s1 is not None and s1.status is SessionStatus.COMPLETED

        # Fresh app sees ADMITTED for the drained first key and dispatches the untouched second key.
        fresh_calls: list[int] = []
        async with _make_app(store, on_model=fresh_calls.append) as app2:
            o1_rep = _SQLiteTestFirstDeliveryOwner(
                owner_db, store_identity="mem", access_scope="default", event_key="shut-1"
            )
            r_entered, r_probe = await _drain_first(app2, o1_rep, pin1)
            assert not r_entered and r_probe is not None
            assert r_probe.status is _FirstDeliveryProbeStatus.ADMITTED
            o2_fresh = _SQLiteTestFirstDeliveryOwner(
                owner_db, store_identity="mem", access_scope="default", event_key="shut-2"
            )
            f_entered, f_probe = await _drain_first(app2, o2_fresh, pin2)
            assert f_entered and f_probe is None and len(fresh_calls) == 1
            s2 = await store.load("shut-2")
            assert s2 is not None and s2.status is SessionStatus.COMPLETED

    asyncio.run(scenario())


def test_first_delivery_ack_failures_replay_and_conflicts(tmp_path: Path, monkeypatch) -> None:
    async def scenario() -> None:
        # Reserved alias ID and malformed elections rejected before entering app.
        with pytest.raises(_FirstDeliveryConflict, match="reserved"):
            _FirstDeliveryPin(f"{PUBLIC_AUTHORITY_ALIAS_PREFIX}abc", "plain", "x")
        fake_exp = InvocationCreationExpectation(
            session_id="s",
            session_instance_id=str(uuid4()),
            interaction_id="i-1",
            command_sha256="a" * 64,
            profile_fingerprint="b" * 64,
            result_projection_sha256="c" * 64,
        )
        fake_prep = _FirstDeliveryPreparation("s", "d" * 64, "res-1", "n-1", fake_exp)
        bad_cases: tuple[dict[str, Any], ...] = (
            {"elected": "true", "reservation_id": "res-1", "attempt_nonce": "n-1"},
            {"elected": True, "reservation_id": "res-1", "attempt_nonce": None},
            {
                "elected": True,
                "reservation_id": "res-1",
                "attempt_nonce": "n-1",
                "preparation": fake_prep,
            },
            {"elected": False, "reservation_id": "res-1", "attempt_nonce": "n-1"},
            {"elected": False, "reservation_id": "res-other", "preparation": fake_prep},
        )
        for bad_kwargs in bad_cases:
            with pytest.raises(_FirstDeliveryUncertain):
                _FirstDeliveryElection(**bad_kwargs)

        store = InMemorySessionStore()
        calls: list[int] = []
        async with _make_app(store, on_model=calls.append) as app:
            # 1. Forged creation_handoff rejected by _run_private.
            with pytest.raises(PermissionError, match="private handoff"):
                async for _ in app._run_private(
                    RunRequest(agent_name="plain", session_id="forged", messages=[]),
                    creation_handoff=object(),
                ):
                    pass

            # 2. Lost reservation ack, lost prep ack, corrupt prep ack: zero CREATE, zero calls.
            for idx, flags in enumerate(
                (
                    {"lose_reservation_ack": True},
                    {"lose_preparation_ack": True},
                    {"corrupt_preparation_ack": True},
                )
            ):
                sid = f"ack-fail-{idx}"
                pin = _FirstDeliveryPin(sid, "plain", f"msg-{idx}")
                db = tmp_path / f"ack-{idx}.db"
                w1 = _SQLiteTestFirstDeliveryOwner(
                    db, store_identity="mem", access_scope="default", event_key=sid, **flags
                )
                with pytest.raises(_FirstDeliveryUncertain):
                    await _drain_first(app, w1, pin)
                assert await store.load(sid) is None and len(calls) == 0
                w2 = _SQLiteTestFirstDeliveryOwner(
                    db, store_identity="mem", access_scope="default", event_key=sid
                )
                entered, probe = await _drain_first(app, w2, pin)
                assert not entered and probe is not None
                assert probe.status is _FirstDeliveryProbeStatus.UNKNOWN
                assert await store.load(sid) is None and len(calls) == 0

            # 3. Lost-reply replay short-circuits without executing model work twice.
            orig_apply = _RuntimeCheckpointSessionStore.apply_invocation_lifecycle_command

            async def return_replayed(adapter_self, cmd):
                res = await orig_apply(adapter_self, cmd)
                if isinstance(cmd, CreateInvocationCommand) and cmd.session_id == "replay-create":
                    return InvocationMutationResult(
                        session=res.session, active_profile=res.active_profile, replayed=True
                    )
                return res

            rep_pin = _FirstDeliveryPin("replay-create", "plain", "rep")
            rep_owner = _SQLiteTestFirstDeliveryOwner(
                tmp_path / "rep.db", store_identity="mem", access_scope="default", event_key="rep"
            )
            with patch.object(
                _RuntimeCheckpointSessionStore,
                "apply_invocation_lifecycle_command",
                return_replayed,
            ):
                rep_entered, rep_probe = await _drain_first(app, rep_owner, rep_pin)
            assert rep_entered and rep_probe is None and len(calls) == 0
            probe_after_rep = await _probe_first_text_delivery(
                app, pin=rep_pin, preparation=rep_owner.stored_preparation()
            )
            assert probe_after_rep.status is _FirstDeliveryProbeStatus.ADMITTED

            # 4. Existing session refuses resume fallback; replacement & eviction stay UNKNOWN.
            rep_session = await store.load("replay-create")
            assert rep_session is not None and rep_session.status is SessionStatus.RUNNING
            exists_owner = _SQLiteTestFirstDeliveryOwner(
                tmp_path / "ex.db", store_identity="mem", access_scope="default", event_key="ex"
            )
            with pytest.raises(_FirstDeliveryConflict, match="already exists"):
                await _drain_first(app, exists_owner, rep_pin)

            repl_pin = _FirstDeliveryPin("repl-create", "plain", "orig")
            repl_owner = _SQLiteTestFirstDeliveryOwner(
                tmp_path / "repl.db", store_identity="mem", access_scope="default", event_key="repl"
            )
            r_entered, r_probe = await _drain_first(app, repl_owner, repl_pin)
            assert r_entered and r_probe is None
            repl_sess = await store.load("repl-create")
            assert repl_sess is not None and repl_sess.status is SessionStatus.COMPLETED
            assert (
                await _probe_first_text_delivery(
                    app, pin=repl_pin, preparation=repl_owner.stored_preparation()
                )
            ).status is _FirstDeliveryProbeStatus.ADMITTED
            await store.delete_session("repl-create")
            async for _ in app.run(
                RunRequest(
                    agent_name="plain",
                    session_id="repl-create",
                    messages=[Message.text("user", "replacement")],
                )
            ):
                pass
            repl_tx = await store.load_transcript("repl-create")
            repl_probe = await _probe_first_text_delivery(
                app, pin=repl_pin, preparation=repl_owner.stored_preparation()
            )
            assert repl_probe.status is _FirstDeliveryProbeStatus.UNKNOWN
            assert await store.load_transcript("repl-create") == repl_tx

            # Scoped eviction past CREATE returns UNKNOWN without writes.
            ev_pin = _FirstDeliveryPin("evict-create", "plain", "first")
            ev_owner = _SQLiteTestFirstDeliveryOwner(
                tmp_path / "ev.db", store_identity="mem", access_scope="default", event_key="ev"
            )
            entered, ev_probe = await _drain_first(app, ev_owner, ev_pin)
            assert entered and ev_probe is None
            ev_sess = await store.load("evict-create")
            assert ev_sess is not None and ev_sess.status is SessionStatus.COMPLETED
            monkeypatch.setattr(
                invocation_contracts, "INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_ITEMS", 2
            )
            async for _ in app.resume(
                ResumeRequest(session_id="evict-create", messages=[Message.text("user", "turn-2")])
            ):
                pass
            assert (
                await _probe_first_text_delivery(
                    app, pin=ev_pin, preparation=ev_owner.stored_preparation()
                )
            ).status is _FirstDeliveryProbeStatus.UNKNOWN

    asyncio.run(scenario())


def test_first_delivery_deadline_cancellation_access_and_v4_no_write(tmp_path: Path) -> None:
    rules = (SessionAccessRule(allow_all=True),)
    full_scope = SessionAccessScope(
        read=rules, inspect_state=rules, create=rules, execute=rules, modify=rules
    )

    class _RevocablePolicy(ResourceAccessPolicy):
        authority = "auth-first"

        def __init__(self) -> None:
            self.grant_a = full_scope
            self.grant_b = full_scope

        async def resolve(self, subject: str) -> SessionAccessScope:
            if subject == "t-a":
                return self.grant_a
            if subject == "t-b":
                return self.grant_b
            return SessionAccessScope()

    async def scenario() -> None:
        # 1. Deadline expiry and task cancellation during preparation ack block CREATE.
        store = InMemorySessionStore()
        calls: list[int] = []
        async with _make_app(store, on_model=calls.append) as app:

            class _StallingOwner(_SQLiteTestFirstDeliveryOwner):
                async def acknowledge_preparation(self, election, preparation):
                    saved = await super().acknowledge_preparation(election, preparation)
                    await asyncio.sleep(5)
                    return saved

            dl_owner = _StallingOwner(
                tmp_path / "dl.db", store_identity="mem", access_scope="default", event_key="dl"
            )
            with pytest.raises(ExecutionDeadlineExceeded):
                async with execution_deadline_scope(ExecutionDeadline.after(0.05)):
                    await _drain_first(app, dl_owner, _FirstDeliveryPin("dl-sid", "plain", "hi"))
            assert await store.load("dl-sid") is None and len(calls) == 0

            ack_entered = asyncio.Event()

            class _CancelOwner(_SQLiteTestFirstDeliveryOwner):
                async def acknowledge_preparation(self, election, preparation):
                    await super().acknowledge_preparation(election, preparation)
                    ack_entered.set()
                    await asyncio.Event().wait()
                    return preparation

            c_owner = _CancelOwner(
                tmp_path / "cn.db", store_identity="mem", access_scope="default", event_key="cn"
            )
            task = asyncio.create_task(
                _drain_first(app, c_owner, _FirstDeliveryPin("cn-sid", "plain", "hi"))
            )
            await asyncio.wait_for(ack_entered.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await store.load("cn-sid") is None and len(calls) == 0

        # 2. Live create/read/execute revocation during ack & scope drift block CREATE.
        policy = _RevocablePolicy()
        acc_store = InMemorySessionStore()
        acc_calls: list[int] = []
        async with _make_app(acc_store, on_model=acc_calls.append, policy=policy) as acc_app:
            scoped_a = await admit_access(acc_app, "t-a")
            scoped_b = await admit_access(acc_app, "t-b")
            for scoped, sid in ((scoped_a, "seed-a"), (scoped_b, "seed-b")):
                ev_list = [
                    ev
                    async for ev in scoped.run(
                        RunRequest(
                            agent_name="plain",
                            session_id=sid,
                            messages=[Message.text("user", "s")],
                        )
                    )
                ]
                assert ev_list[-1].type is EventType.SESSION_COMPLETED
            seeded_a = await acc_store.load("seed-a")
            seeded_b = await acc_store.load("seed-b")
            assert seeded_a is not None and seeded_a.invocation.resource_access is not None
            assert seeded_b is not None and seeded_b.invocation.resource_access is not None
            binding_a = seeded_a.invocation.resource_access
            binding_b = seeded_b.invocation.resource_access
            assert len(acc_calls) == 2

            for revoked_action in ("create", "read", "execute"):
                policy.grant_a = full_scope
                rev_sid = f"rev-{revoked_action}"

                class _RevokingOwner(_SQLiteTestFirstDeliveryOwner):
                    def __init__(self, *args, action: str, **kwargs) -> None:
                        super().__init__(*args, **kwargs)
                        self._action = action

                    async def acknowledge_preparation(self, election, preparation):
                        saved = await super().acknowledge_preparation(election, preparation)
                        policy.grant_a = replace(full_scope, **{self._action: ()})
                        return saved

                rev_owner = _RevokingOwner(
                    tmp_path / f"rev-{revoked_action}.db",
                    store_identity="mem",
                    access_scope="t-a",
                    event_key=rev_sid,
                    action=revoked_action,
                )
                rev_pin = _FirstDeliveryPin(rev_sid, "plain", "go")
                async with execution_access(
                    binding_a, policy, {}, store=acc_store, session_id=rev_sid
                ):
                    with pytest.raises(ResourceAccessDenied):
                        await _drain_first(acc_app, rev_owner, rev_pin)
                assert await acc_store.load(rev_sid) is None and len(acc_calls) == 2
                policy.grant_a = full_scope
                async with execution_access(
                    binding_a, policy, {}, store=acc_store, session_id=rev_sid
                ):
                    rev_rep = _SQLiteTestFirstDeliveryOwner(
                        tmp_path / f"rev-{revoked_action}.db",
                        store_identity="mem",
                        access_scope="t-a",
                        event_key=rev_sid,
                    )
                    r_ent, r_probe = await _drain_first(acc_app, rev_rep, rev_pin)
                    assert not r_ent and r_probe is not None
                    assert r_probe.status is _FirstDeliveryProbeStatus.UNKNOWN

            # Bound-to-unbound and subject-switch handoffs are refused before CREATE.
            policy.grant_a = full_scope
            for drift_sid, enter_b in (("drift-unbound", False), ("drift-switch", True)):
                d_pin = _FirstDeliveryPin(drift_sid, "plain", "go")
                d_msg = Message.text("user", "go")
                d_req = RunRequest(agent_name="plain", session_id=drift_sid, messages=[d_msg])
                d_owner = _SQLiteTestFirstDeliveryOwner(
                    tmp_path / f"{drift_sid}.db",
                    store_identity="mem",
                    access_scope="t-a",
                    event_key=drift_sid,
                )
                d_elec = await d_owner.elect_delivery(d_pin)
                d_handoff = _FirstDeliveryHandoff(
                    app=acc_app,
                    owner=d_owner,
                    pin=d_pin,
                    election=d_elec,
                    message=d_msg,
                    caller_binding=binding_a,
                    caller_labels={},
                )
                if enter_b:
                    async with execution_access(
                        binding_b, policy, {}, store=acc_store, session_id=drift_sid
                    ):
                        with pytest.raises(ResourceAccessDenied):
                            async for _ in acc_app._run_private(d_req, creation_handoff=d_handoff):
                                pass
                else:
                    with pytest.raises(ResourceAccessDenied):
                        async for _ in acc_app._run_private(d_req, creation_handoff=d_handoff):
                            pass
                assert await acc_store.load(drift_sid) is None and len(acc_calls) == 2

            # Legitimate scoped delivery under t-a completes; repeat under t-a is ADMITTED,
            # while subject-b and revoked inspect_state are denied with zero writes.
            ok_pin = _FirstDeliveryPin("scoped-ok", "plain", "go")
            ok_owner = _SQLiteTestFirstDeliveryOwner(
                tmp_path / "ok.db", store_identity="mem", access_scope="t-a", event_key="ok"
            )
            async with execution_access(
                binding_a, policy, {}, store=acc_store, session_id="scoped-ok"
            ):
                entered, ok_probe = await _drain_first(acc_app, ok_owner, ok_pin)
            assert entered and ok_probe is None and len(acc_calls) == 3
            ok_sess = await acc_store.load("scoped-ok")
            assert ok_sess is not None and ok_sess.status is SessionStatus.COMPLETED

            tx_before = await acc_store.load_transcript("scoped-ok")
            async with execution_access(
                binding_a, policy, {}, store=acc_store, session_id="scoped-ok"
            ):
                ok_rep = _SQLiteTestFirstDeliveryOwner(
                    tmp_path / "ok.db", store_identity="mem", access_scope="t-a", event_key="ok"
                )
                rep_ent, rep_probe = await _drain_first(acc_app, ok_rep, ok_pin)
                assert not rep_ent and rep_probe is not None
                assert rep_probe.status is _FirstDeliveryProbeStatus.ADMITTED
            async with execution_access(
                binding_b, policy, {}, store=acc_store, session_id="scoped-ok"
            ):
                with pytest.raises(ResourceAccessDenied):
                    await _probe_first_text_delivery(
                        acc_app, pin=ok_pin, preparation=ok_owner.stored_preparation()
                    )
            policy.grant_a = replace(full_scope, inspect_state=())
            async with execution_access(
                binding_a, policy, {}, store=acc_store, session_id="scoped-ok"
            ):
                with pytest.raises(ResourceAccessDenied):
                    await _probe_first_text_delivery(
                        acc_app, pin=ok_pin, preparation=ok_owner.stored_preparation()
                    )
            assert await acc_store.load_transcript("scoped-ok") == tx_before and len(acc_calls) == 3

            # Re-entrant probe refused while run fence is active.
            policy.grant_a = full_scope
            live_ok = await acc_store.load("scoped-ok")
            assert live_ok is not None
            _activate_session_run_fence(live_ok)
            try:
                with pytest.raises(_FirstDeliveryConflict, match="Re-entrant"):
                    await _probe_first_text_delivery(
                        acc_app, pin=ok_pin, preparation=ok_owner.stored_preparation()
                    )
            finally:
                _deactivate_session_run_fence("scoped-ok")

        # 3. No-write probe on legacy v4 checkpoint preserves SQLite bytes untouched.
        v4_path = tmp_path / "v4.db"
        v4_store = SQLiteSessionStore(v4_path)
        try:
            async with _make_app(v4_store) as v4_app:
                async for _ in v4_app.run(
                    RunRequest(
                        agent_name="plain",
                        session_id="v4-sid",
                        messages=[Message.text("user", "s")],
                    )
                ):
                    pass
                v4_sess = await v4_store.load("v4-sid")
                assert v4_sess is not None

                def install_v4(_session, _cp):
                    return {CHECKPOINT_SCHEMA_VERSION_KEY: 4, "ordinary": "preserved"}

                with checkpoint_preservation._invocation_lifecycle_authority_mutation_scope():
                    await v4_store.transform_checkpoint("v4-sid", install_v4)
                with sqlite3.connect(v4_path) as conn:
                    raw_before = conn.execute(
                        "SELECT state_json FROM cayu_checkpoints WHERE session_id = ?", ("v4-sid",)
                    ).fetchone()[0]
                v4_pin = _FirstDeliveryPin("v4-sid", "plain", "old")
                v4_prep = _FirstDeliveryPreparation(
                    "v4-sid",
                    v4_pin.intent_sha256,
                    "res-v4",
                    "n-v4",
                    InvocationCreationExpectation(
                        session_id="v4-sid",
                        session_instance_id=v4_sess.instance_id,
                        interaction_id="i-v4",
                        command_sha256="a" * 64,
                        profile_fingerprint="b" * 64,
                        result_projection_sha256="c" * 64,
                    ),
                )
                assert (
                    await _probe_first_text_delivery(v4_app, pin=v4_pin, preparation=v4_prep)
                ).status is _FirstDeliveryProbeStatus.UNKNOWN
                with sqlite3.connect(v4_path) as conn:
                    raw_after = conn.execute(
                        "SELECT state_json FROM cayu_checkpoints WHERE session_id = ?", ("v4-sid",)
                    ).fetchone()[0]
                assert raw_after == raw_before
                _, migrated_cp = await load_runtime_session_checkpoint_snapshot(
                    v4_app._runtime_session_store, "v4-sid"
                )
                assert migrated_cp is not None and migrated_cp[CHECKPOINT_SCHEMA_VERSION_KEY] > 4
        finally:
            await v4_store.close()

    asyncio.run(scenario())


def test_first_delivery_keyword_calls_and_direct_probe_shutdown(tmp_path: Path) -> None:
    async def scenario() -> None:
        closed_resources: list[str] = []

        class _OwnedResource:
            async def close(self) -> None:
                closed_resources.append("closed")

        class _PausingStore(InMemorySessionStore):
            invocation_lifecycle_command_version = 1

            def __init__(self) -> None:
                super().__init__()
                self.pause_next = False
                self.entered = asyncio.Event()
                self.release = asyncio.Event()
                self.transform_calls = 0

            async def transform_checkpoint(self, session_id, checkpoint_transform):
                self.transform_calls += 1
                if self.pause_next:
                    self.pause_next = False
                    self.entered.set()
                    await self.release.wait()
                return await super().transform_checkpoint(session_id, checkpoint_transform)

        store = _PausingStore()
        app = _make_app(store, owned_resources=(_OwnedResource(),))
        pin = _FirstDeliveryPin("kw-first", "plain", "first-kw-body")
        owner = _SQLiteTestFirstDeliveryOwner(
            tmp_path / "kw-first.db", store_identity="mem", access_scope="default", event_key="kw"
        )

        # Keyword app= calls work for fresh delivery, duplicate delivery, and direct probe.
        assert await _deliver_first_text_run(app=app, owner=owner, pin=pin) is None
        prep = owner.stored_preparation()
        assert prep is not None
        rep = await _deliver_first_text_run(app=app, owner=owner, pin=pin)
        assert isinstance(rep, _FirstDeliveryProbeResult)
        assert rep.status is _FirstDeliveryProbeStatus.ADMITTED
        direct = await _probe_first_text_delivery(app=app, pin=pin, preparation=prep)
        assert direct.status is _FirstDeliveryProbeStatus.ADMITTED

        # Paused direct probe (via app=) holds app.aclose() and owned_resources open until done.
        store.pause_next = True
        probe_task: asyncio.Task[Any] | None = None
        close_task: asyncio.Task[Any] | None = None
        try:
            probe_task = asyncio.create_task(
                _probe_first_text_delivery(app=app, pin=pin, preparation=prep)
            )
            await asyncio.wait_for(store.entered.wait(), timeout=5)
            assert app._admission.in_flight == 1
            close_task = asyncio.create_task(app.aclose(timeout_s=5.0))
            for _ in range(50):
                if app.lifecycle_state == "closing":
                    break
                await asyncio.sleep(0.01)
            assert app.lifecycle_state == "closing" and not close_task.done()
            assert closed_resources == []
            store.release.set()
            probed = await asyncio.wait_for(probe_task, timeout=5)
            assert probed.status is _FirstDeliveryProbeStatus.ADMITTED
            assert (await asyncio.wait_for(close_task, timeout=5)).settled
            assert closed_resources == ["closed"]
        finally:
            store.release.set()
            for t in (probe_task, close_task):
                if t is not None and not t.done():
                    t.cancel()
            await asyncio.gather(
                *(t for t in (probe_task, close_task) if t is not None), return_exceptions=True
            )

        # After closure, positional and app= calls for delivery and direct probe are refused cleanly.
        assert app._admission.in_flight == 0
        calls_before = store.transform_calls
        for call in (
            lambda: _deliver_first_text_run(app, owner, pin=pin),
            lambda: _deliver_first_text_run(app=app, owner=owner, pin=pin),
            lambda: _probe_first_text_delivery(app, pin=pin, preparation=prep),
            lambda: _probe_first_text_delivery(app=app, pin=pin, preparation=prep),
        ):
            with pytest.raises(ApplicationAdmissionsSealed):
                await call()
        assert store.transform_calls == calls_before

    asyncio.run(scenario())
