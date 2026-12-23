"""Tests for private opt-in settled text resume delivery and no-write admission probe."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu._task_wait import cancellation_in_progress
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.resource_access import (
    ResourceAccessPolicy,
    ScopedCayuAccess,
    admit_access,
    execution_access,
    model_data_access,
)
from cayu.runtime._checkpoint_store import (
    _RuntimeCheckpointSessionStore,
    load_runtime_session_checkpoint_snapshot,
)
from cayu.runtime._session_operation_state import _SESSION_OPERATIONS_CHECKPOINT_KEY
from cayu.runtime._settled_delivery import (
    _deliver_settled_text_resume,
    _probe_settled_delivery,
    _SettledDeliveryConflict,
    _SettledDeliveryElection,
    _SettledDeliveryPin,
    _SettledDeliveryPreparation,
    _SettledDeliveryProbeResult,
    _SettledDeliveryProbeStatus,
    _SettledDeliveryUncertain,
)
from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed
from cayu.sessions import (
    InMemorySessionStore,
    InterruptSessionRequest,
    SessionRunFenced,
    SessionStatus,
)
from cayu.sessions import _checkpoint_preservation as checkpoint_preservation
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope
from cayu.sessions._invocation_lifecycle import AdmitInvocationCommand, InvocationMutationResult
from cayu.sessions._invocation_scope import (
    _activate_session_run_fence,
    _deactivate_session_run_fence,
)
from cayu.sessions.checkpoints import CHECKPOINT_SCHEMA_VERSION_KEY
from cayu.storage import SQLiteSessionStore
from cayu.tasks import InMemoryTaskStore


class _SQLiteTestDeliveryOwner:
    """Durable SQLite application owner for one scoped settled-delivery event."""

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
                "CREATE TABLE IF NOT EXISTS deliveries ("
                "store_identity TEXT NOT NULL, access_scope TEXT NOT NULL, event_key TEXT NOT NULL, "
                "reservation_id TEXT NOT NULL, attempt_nonce TEXT NOT NULL, "
                "intent_sha256 TEXT NOT NULL, preparation_json TEXT, "
                "PRIMARY KEY (store_identity, access_scope, event_key))"
            )

    @staticmethod
    def _load_prep(raw: str | None) -> _SettledDeliveryPreparation | None:
        return None if raw is None else _SettledDeliveryPreparation(**json.loads(raw))

    def _lookup(
        self, conn: sqlite3.Connection, pin: _SettledDeliveryPin
    ) -> _SettledDeliveryElection | None:
        row = conn.execute(
            "SELECT reservation_id, intent_sha256, preparation_json FROM deliveries "
            "WHERE store_identity = ? AND access_scope = ? AND event_key = ?",
            self.key,
        ).fetchone()
        if row is None:
            return None
        res_id, stored_intent, prep_raw = row
        if stored_intent != pin.intent_sha256:
            raise _SettledDeliveryConflict("Stored delivery pin conflicts with caller pin.")
        return _SettledDeliveryElection(
            elected=False, reservation_id=res_id, preparation=self._load_prep(prep_raw)
        )

    async def lookup_delivery(self, pin: _SettledDeliveryPin) -> _SettledDeliveryElection | None:
        with sqlite3.connect(self.db_path) as conn:
            return self._lookup(conn, pin)

    async def elect_delivery(self, pin: _SettledDeliveryPin) -> _SettledDeliveryElection:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            if (saved := self._lookup(conn, pin)) is not None:
                return saved
            res_id, nonce = f"res_{uuid4().hex}", f"nonce_{uuid4().hex}"
            conn.execute(
                "INSERT INTO deliveries VALUES (?, ?, ?, ?, ?, ?, NULL)",
                (*self.key, res_id, nonce, pin.intent_sha256),
            )
            conn.commit()
        if self.lose_reservation_ack:
            raise RuntimeError("simulated lost reservation acknowledgement")
        return _SettledDeliveryElection(elected=True, reservation_id=res_id, attempt_nonce=nonce)

    async def acknowledge_preparation(
        self,
        election: _SettledDeliveryElection,
        preparation: _SettledDeliveryPreparation,
    ) -> _SettledDeliveryPreparation:
        prep_json = json.dumps(asdict(preparation), sort_keys=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "UPDATE deliveries SET preparation_json = ? "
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
                raise _SettledDeliveryUncertain("Preparation slot was not available.")
            conn.commit()
        if self.lose_preparation_ack:
            raise RuntimeError("simulated lost preparation acknowledgement")
        if self.corrupt_preparation_ack:
            return replace(preparation, command_sha256="0" * 64)
        return preparation

    def stored_preparation(self) -> _SettledDeliveryPreparation | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT preparation_json FROM deliveries "
                "WHERE store_identity = ? AND access_scope = ? AND event_key = ?",
                self.key,
            ).fetchone()
        return None if row is None else self._load_prep(row[0])


def _make_store(backend: str, tmp_path: Path):
    return InMemorySessionStore() if backend == "memory" else SQLiteSessionStore(tmp_path / "s.db")


def _make_app(
    store,
    *,
    on_model=None,
    policy: ResourceAccessPolicy | None = None,
    task_store=None,
    owned_resources=(),
    clock=None,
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
        task_store=task_store,
        enable_logging=False,
        resource_access_policy=policy,
        owned_resources=owned_resources,
        clock=clock,
    )
    app.register_provider(ScriptedModelProvider(response_factory=respond), default=True)
    app.register_agent(AgentSpec(name="plain", model="plain"))
    return app


async def _seed_completed(app: CayuApp | ScopedCayuAccess, sid: str) -> None:
    events = [
        ev
        async for ev in app.run(
            RunRequest(agent_name="plain", session_id=sid, messages=[Message.text("user", "seed")])
        )
    ]
    assert events[-1].type is EventType.SESSION_COMPLETED


async def _drain_delivery(app: CayuApp, owner, pin: _SettledDeliveryPin):
    outcome = await _deliver_settled_text_resume(app, owner, pin=pin)
    if isinstance(outcome, _SettledDeliveryProbeResult):
        return False, outcome
    assert outcome is None
    return True, None


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_settled_delivery_durable_owner_and_restarted_caller(backend: str, tmp_path: Path) -> None:
    async def scenario() -> None:
        store = _make_store(backend, tmp_path)
        provider_calls: list[int] = []
        entered_provider = asyncio.Event()
        block_provider = asyncio.Event()

        class _GatedProvider(ModelProvider):
            name = "gated"

            async def stream(self, request):
                call_num = len(provider_calls) + 1
                provider_calls.append(call_num)
                if call_num == 2:
                    entered_provider.set()
                    await block_provider.wait()
                yield ModelStreamEvent.text_delta(f"ok-{call_num}")
                yield ModelStreamEvent.completed()

        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(_GatedProvider(), default=True)
        app.register_agent(AgentSpec(name="plain", model="plain"))
        async with app:
            sid = f"settled-{backend}"
            await _seed_completed(app, sid)
            settled = await store.load(sid)
            assert settled is not None
            pin = _SettledDeliveryPin(
                session_id=sid,
                session_instance_id=settled.instance_id,
                expected_run_epoch=settled.run_epoch,
                agent_name="plain",
                text="event-secret-text",
            )
            assert "event-secret-text" not in repr(pin)
            owner_db = tmp_path / "owner.db"
            owner_w1 = _SQLiteTestDeliveryOwner(
                owner_db, store_identity=backend, access_scope="default", event_key="ev-1"
            )
            w1_task = asyncio.create_task(_drain_delivery(app, owner_w1, pin))
            try:
                await asyncio.wait_for(entered_provider.wait(), timeout=5)
                w1_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await w1_task
            finally:
                block_provider.set()
                if not w1_task.done():
                    w1_task.cancel()
                await asyncio.gather(w1_task, return_exceptions=True)
            assert len(provider_calls) == 2
            assert app._admission.in_flight == 0

            tx_before = await store.load_transcript(sid)
            ev_before = await store.load_events(sid)
            owner_w2 = _SQLiteTestDeliveryOwner(
                owner_db, store_identity=backend, access_scope="default", event_key="ev-1"
            )
            entered, probe = await _drain_delivery(app, owner_w2, pin)
            assert not entered and probe is not None
            assert probe.status is _SettledDeliveryProbeStatus.ADMITTED
            assert probe.admitted_run_epoch == settled.run_epoch + 1
            prep = owner_w2.stored_preparation()
            assert prep is not None and probe.interaction_id == prep.interaction_id
            assert "event-secret-text" not in repr(prep)
            assert len(provider_calls) == 2
            assert await store.load_transcript(sid) == tx_before
            assert await store.load_events(sid) == ev_before

            # Direct probe rejects changed text even with matching target/epoch and original prep.
            changed_pin = _SettledDeliveryPin(
                session_id=sid,
                session_instance_id=settled.instance_id,
                expected_run_epoch=settled.run_epoch,
                agent_name="plain",
                text="different-text",
            )
            with pytest.raises(_SettledDeliveryConflict):
                await _probe_settled_delivery(app, pin=changed_pin, preparation=prep)

            bad_interaction = replace(prep, interaction_id="other-interaction")
            assert (
                await _probe_settled_delivery(app, pin=pin, preparation=bad_interaction)
            ).status is _SettledDeliveryProbeStatus.UNKNOWN

    asyncio.run(scenario())


def test_settled_delivery_loser_ambiguous_acks_and_adapter_spy(tmp_path: Path, monkeypatch) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        async with _make_app(store) as app:
            # 1. Loser blocked before _resume_private even with expired durable op in checkpoint.
            await _seed_completed(app, "expired-op")
            expired_at = (datetime.now(UTC) - timedelta(hours=1)).isoformat()

            def install_expired_op(_session, cp):
                return {
                    **(cp or {}),
                    _SESSION_OPERATIONS_CHECKPOINT_KEY: {
                        "active_operation_id": "op-stale",
                        "active_operation_kind": "resume",
                        "active_operation_expires_at": expired_at,
                    },
                }

            await store.transform_checkpoint("expired-op", install_expired_op)
            cp_before = await store.load_checkpoint("expired-op")
            settled = await store.load("expired-op")
            assert settled is not None
            pin = _SettledDeliveryPin(
                session_id="expired-op",
                session_instance_id=settled.instance_id,
                expected_run_epoch=settled.run_epoch,
                agent_name="plain",
                text="only-once",
            )
            owner = _SQLiteTestDeliveryOwner(
                tmp_path / "o1.db", store_identity="mem", access_scope="default", event_key="ev-op"
            )
            assert (await owner.elect_delivery(pin)).elected

            resume_entered = 0
            orig_resume = app._resume_private

            def track_resume(*args, **kwargs):
                nonlocal resume_entered
                resume_entered += 1
                return orig_resume(*args, **kwargs)

            with monkeypatch.context() as patched:
                patched.setattr(app, "_resume_private", track_resume)
                entered, loser_probe = await _drain_delivery(app, owner, pin)
            assert not entered and resume_entered == 0
            assert (
                loser_probe is not None
                and loser_probe.status is _SettledDeliveryProbeStatus.UNKNOWN
            )
            assert await store.load_checkpoint("expired-op") == cp_before

            # 2. Spy on the configured runtime adapter: 0 submits on bad/lost acks, 1 on winner.
            orig_apply = _RuntimeCheckpointSessionStore.apply_invocation_lifecycle_command
            submitted: list[bool] = []

            async def spy_apply(adapter_self, cmd):
                if isinstance(cmd, AdmitInvocationCommand):
                    submitted.append(adapter_self is app._runtime_session_store)
                return await orig_apply(adapter_self, cmd)

            for label, kwargs in (
                ("lost-res", {"lose_reservation_ack": True}),
                ("lost-prep", {"lose_preparation_ack": True}),
                ("bad-prep", {"corrupt_preparation_ack": True}),
            ):
                await _seed_completed(app, label)
                s = await store.load(label)
                assert s is not None
                p = _SettledDeliveryPin(label, s.instance_id, s.run_epoch, "plain", "only-once")
                o = _SQLiteTestDeliveryOwner(
                    tmp_path / f"{label}.db",
                    store_identity="mem",
                    access_scope="default",
                    event_key=label,
                    **kwargs,
                )
                submitted.clear()
                with (
                    patch.object(
                        _RuntimeCheckpointSessionStore,
                        "apply_invocation_lifecycle_command",
                        spy_apply,
                    ),
                    pytest.raises(_SettledDeliveryUncertain),
                ):
                    await _drain_delivery(app, o, p)
                assert submitted == []
                o_retry = _SQLiteTestDeliveryOwner(
                    tmp_path / f"{label}.db",
                    store_identity="mem",
                    access_scope="default",
                    event_key=label,
                )
                retry_entered, retry_probe = await _drain_delivery(app, o_retry, p)
                assert not retry_entered and retry_probe is not None
                assert retry_probe.status is _SettledDeliveryProbeStatus.UNKNOWN

            # Positive spy check: genuine winner hits app._runtime_session_store once.
            await _seed_completed(app, "spy-win")
            sw = await store.load("spy-win")
            assert sw is not None
            pw = _SettledDeliveryPin("spy-win", sw.instance_id, sw.run_epoch, "plain", "go")
            ow = _SQLiteTestDeliveryOwner(
                tmp_path / "spy-win.db", store_identity="mem", access_scope="default", event_key="w"
            )
            submitted.clear()
            with patch.object(
                _RuntimeCheckpointSessionStore, "apply_invocation_lifecycle_command", spy_apply
            ):
                win_entered, _ = await _drain_delivery(app, ow, pw)
            win_session = await store.load("spy-win")
            assert win_entered and win_session is not None
            assert win_session.status is SessionStatus.COMPLETED
            assert (await store.load_events("spy-win"))[-1].type is EventType.SESSION_COMPLETED
            assert submitted == [True]

    asyncio.run(scenario())


def test_settled_delivery_retention_lost_reply_replay_and_status_drift(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        calls: list[int] = []
        async with _make_app(store, on_model=calls.append, task_store=tasks) as app:
            # 1. Task retention advances via app._runtime_session_store identically to ordinary resume.
            await _seed_completed(app, "ret-ok")
            s = await store.load("ret-ok")
            assert s is not None
            pin = _SettledDeliveryPin("ret-ok", s.instance_id, s.run_epoch, "plain", "keep")
            owner = _SQLiteTestDeliveryOwner(
                tmp_path / "ret.db", store_identity="mem", access_scope="default", event_key="ret"
            )
            entered, _ = await _drain_delivery(app, owner, pin)
            ret_session = await store.load("ret-ok")
            assert entered and ret_session is not None
            assert ret_session.status is SessionStatus.COMPLETED
            assert (await store.load_events("ret-ok"))[-1].type is EventType.SESSION_COMPLETED
            floor = await tasks.load_session_retention_epoch("ret-ok")
            assert floor is not None and floor[1] == s.run_epoch + 1

            # 2. Lost store reply after commit enters _settle_lost_admission (INTERRUPTED at E+2),
            # while probe still identifies the committed admission at E+1 with 0 extra model calls.
            await _seed_completed(app, "lost-reply")
            s2 = await store.load("lost-reply")
            assert s2 is not None
            calls_before = len(calls)
            pin2 = _SettledDeliveryPin("lost-reply", s2.instance_id, s2.run_epoch, "plain", "lost")
            owner2 = _SQLiteTestDeliveryOwner(
                tmp_path / "lost.db", store_identity="mem", access_scope="default", event_key="lost"
            )
            orig_apply = _RuntimeCheckpointSessionStore.apply_invocation_lifecycle_command

            async def commit_then_raise(adapter_self, cmd):
                res = await orig_apply(adapter_self, cmd)
                if isinstance(cmd, AdmitInvocationCommand) and cmd.session_id == "lost-reply":
                    raise RuntimeError("lost store reply after commit")
                return res

            with (
                patch.object(
                    _RuntimeCheckpointSessionStore,
                    "apply_invocation_lifecycle_command",
                    commit_then_raise,
                ),
                pytest.raises(RuntimeError, match="lost store reply"),
            ):
                await _drain_delivery(app, owner2, pin2)
            settled_after_loss = await store.load("lost-reply")
            assert settled_after_loss is not None
            assert settled_after_loss.status is SessionStatus.INTERRUPTED
            assert settled_after_loss.run_epoch == s2.run_epoch + 2
            assert len(calls) == calls_before
            _, probe2 = await _drain_delivery(app, owner2, pin2)
            assert probe2 is not None and probe2.status is _SettledDeliveryProbeStatus.ADMITTED

            # 3. Returned replay short-circuits without executing provider work; None != completion.
            await _seed_completed(app, "replay-stop")
            s3 = await store.load("replay-stop")
            assert s3 is not None
            calls_before_replay = len(calls)
            pin3 = _SettledDeliveryPin("replay-stop", s3.instance_id, s3.run_epoch, "plain", "rep")
            owner3 = _SQLiteTestDeliveryOwner(
                tmp_path / "rep.db", store_identity="mem", access_scope="default", event_key="rep"
            )

            async def return_replayed(adapter_self, cmd):
                res = await orig_apply(adapter_self, cmd)
                if isinstance(cmd, AdmitInvocationCommand) and cmd.session_id == "replay-stop":
                    return InvocationMutationResult(
                        session=res.session, active_profile=res.active_profile, replayed=True
                    )
                return res

            with patch.object(
                _RuntimeCheckpointSessionStore,
                "apply_invocation_lifecycle_command",
                return_replayed,
            ):
                rep_entered, _ = await _drain_delivery(app, owner3, pin3)
            rep_session = await store.load("replay-stop")
            assert rep_entered and len(calls) == calls_before_replay
            assert rep_session is not None and rep_session.status is SessionStatus.RUNNING

            # 4. Same-epoch status drift (COMPLETED -> FAILED) refused both before stream and during ack.
            await _seed_completed(app, "drift-pre")
            sd1 = await store.load("drift-pre")
            assert sd1 is not None
            pd1 = _SettledDeliveryPin("drift-pre", sd1.instance_id, sd1.run_epoch, "plain", "d1")
            await store.update_status("drift-pre", SessionStatus.FAILED)
            od1 = _SQLiteTestDeliveryOwner(
                tmp_path / "d1.db", store_identity="mem", access_scope="default", event_key="d1"
            )
            with pytest.raises(_SettledDeliveryConflict, match="completed predecessor"):
                await _drain_delivery(app, od1, pd1)

            await _seed_completed(app, "drift-ack")
            sd2 = await store.load("drift-ack")
            assert sd2 is not None
            pd2 = _SettledDeliveryPin("drift-ack", sd2.instance_id, sd2.run_epoch, "plain", "d2")

            class _DriftingOwner(_SQLiteTestDeliveryOwner):
                async def acknowledge_preparation(self, election, preparation):
                    saved = await super().acknowledge_preparation(election, preparation)
                    await store.update_status("drift-ack", SessionStatus.FAILED)
                    return saved

            od2 = _DriftingOwner(
                tmp_path / "d2.db", store_identity="mem", access_scope="default", event_key="d2"
            )
            with pytest.raises(_SettledDeliveryConflict, match="completed predecessor"):
                await _drain_delivery(app, od2, pd2)
            loaded_after_drift = await store.load("drift-ack")
            assert loaded_after_drift is not None
            assert loaded_after_drift.run_epoch == sd2.run_epoch

    asyncio.run(scenario())


def test_settled_delivery_identical_text_competitor_and_malformed_elections(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        # Malformed elections rejected at construction before resume can run.
        fake_prep = _SettledDeliveryPreparation(
            "s", str(uuid4()), 1, "a" * 64, "res-1", "b" * 64, "c" * 64, "i-1", "n-1"
        )
        bad_cases: tuple[dict[str, Any], ...] = (
            {"elected": "false", "reservation_id": "res-1", "attempt_nonce": "n-1"},
            {"elected": True, "reservation_id": "res-1", "attempt_nonce": None},
            {"elected": True, "reservation_id": "res-1", "attempt_nonce": "   "},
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
            with pytest.raises(_SettledDeliveryUncertain):
                _SettledDeliveryElection(**bad_kwargs)

        store = SQLiteSessionStore(tmp_path / "comp.db")
        async with _make_app(store) as app:
            await _seed_completed(app, "comp")
            settled = await store.load("comp")
            assert settled is not None
            pin = _SettledDeliveryPin(
                "comp", settled.instance_id, settled.run_epoch, "plain", "identical-event-text"
            )
            owner_db = tmp_path / "comp_owner.db"
            owner_w1 = _SQLiteTestDeliveryOwner(
                owner_db,
                store_identity="sqlite",
                access_scope="default",
                event_key="ev-comp",
                lose_preparation_ack=True,
            )
            with pytest.raises(_SettledDeliveryUncertain):
                await _drain_delivery(app, owner_w1, pin)
            assert owner_w1.stored_preparation() is not None

            comp_events = [
                ev
                async for ev in app.resume(
                    ResumeRequest(
                        session_id="comp", messages=[Message.text("user", "identical-event-text")]
                    )
                )
            ]
            assert comp_events[-1].type is EventType.SESSION_COMPLETED
            tx_after_comp = await store.load_transcript("comp")

            owner_w2 = _SQLiteTestDeliveryOwner(
                owner_db, store_identity="sqlite", access_scope="default", event_key="ev-comp"
            )
            probed_entered, probed = await _drain_delivery(app, owner_w2, pin)
            assert not probed_entered and probed is not None
            assert probed.status is _SettledDeliveryProbeStatus.SUPERSEDED
            assert probed.admitted_run_epoch == settled.run_epoch + 1
            assert await store.load_transcript("comp") == tx_after_comp

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "revoked", ["execute", "inspect_state", "caller_inspect_state", "caller_execute"]
)
def test_settled_delivery_revocation_during_ack_scope_and_guards(
    tmp_path: Path, revoked: str
) -> None:
    rules = (SessionAccessRule(allow_all=True),)
    full_scope = SessionAccessScope(
        read=rules, inspect_state=rules, create=rules, execute=rules, modify=rules
    )

    class _RevocablePolicy(ResourceAccessPolicy):
        authority = "auth-a"

        def __init__(self) -> None:
            self.grant_a = full_scope

        async def resolve(self, subject: str) -> SessionAccessScope:
            return self.grant_a if subject == "t-a" else SessionAccessScope()

    async def scenario() -> None:
        policy = _RevocablePolicy()
        store = InMemorySessionStore()
        calls: list[int] = []
        async with _make_app(store, on_model=calls.append, policy=policy) as app:
            scoped_a = await admit_access(app, "t-a")
            events = [
                ev
                async for ev in scoped_a.run(
                    RunRequest(
                        agent_name="plain",
                        session_id="scoped",
                        messages=[Message.text("user", "seed")],
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_COMPLETED
            settled = await store.load("scoped")
            assert settled is not None and settled.invocation.resource_access is not None
            binding_a = settled.invocation.resource_access
            pin = _SettledDeliveryPin(
                "scoped", settled.instance_id, settled.run_epoch, "plain", "go"
            )

            # A nested execution guard can install the application's policy for
            # the same binding. The original caller's narrower grant still applies.
            caller_only = revoked.startswith("caller_")
            caller_policy = _RevocablePolicy() if caller_only else policy

            class _RevokingOwner(_SQLiteTestDeliveryOwner):
                async def acknowledge_preparation(self, election, preparation):
                    saved = await super().acknowledge_preparation(election, preparation)
                    action = revoked.removeprefix("caller_")
                    caller_policy.grant_a = replace(full_scope, **{action: ()})
                    return saved

            rev_owner = _RevokingOwner(
                tmp_path / "rev.db", store_identity="mem", access_scope="t-a", event_key="ev-rev"
            )
            tx_before = await store.load_transcript("scoped")
            async with execution_access(
                binding_a, caller_policy, settled.labels, store=store, session_id="scoped"
            ):
                with pytest.raises(ResourceAccessDenied):
                    await _drain_delivery(app, rev_owner, pin)
                assert rev_owner.stored_preparation() is not None
                if caller_only:
                    with pytest.raises(ResourceAccessDenied):
                        await _probe_settled_delivery(app, pin=pin, preparation=None)
                    with pytest.raises(ResourceAccessDenied):
                        await _deliver_settled_text_resume(app, rev_owner, pin=pin)
            assert await store.load_transcript("scoped") == tx_before
            assert len(calls) == 1

            policy.grant_a = full_scope
            async with execution_access(
                binding_a, policy, settled.labels, store=store, session_id="scoped"
            ):
                restored_probe = await _probe_settled_delivery(
                    app, pin=pin, preparation=rev_owner.stored_preparation()
                )
                assert restored_probe.status is _SettledDeliveryProbeStatus.UNKNOWN

                _activate_session_run_fence(settled)
                try:
                    with pytest.raises(_SettledDeliveryConflict, match="Re-entrant"):
                        await _probe_settled_delivery(app, pin=pin, preparation=None)
                finally:
                    _deactivate_session_run_fence("scoped")

                # Stale epoch fences; replaced instance returns UNKNOWN.
                [
                    ev
                    async for ev in app.resume(
                        ResumeRequest(session_id="scoped", messages=[Message.text("user", "other")])
                    )
                ]
                o_stale = _SQLiteTestDeliveryOwner(
                    tmp_path / "stale.db", store_identity="mem", access_scope="t-a", event_key="s"
                )
                with pytest.raises(SessionRunFenced):
                    await _drain_delivery(app, o_stale, pin)

                await store.delete_session("scoped")
                [
                    ev
                    async for ev in scoped_a.run(
                        RunRequest(
                            agent_name="plain",
                            session_id="scoped",
                            messages=[Message.text("user", "recreated")],
                        )
                    )
                ]
                assert (
                    await _probe_settled_delivery(app, pin=pin, preparation=None)
                ).status is _SettledDeliveryProbeStatus.UNKNOWN

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_settled_delivery_no_write_on_old_v4_checkpoint(backend: str, tmp_path: Path) -> None:
    async def scenario() -> None:
        store = _make_store(backend, tmp_path)
        async with _make_app(store) as app:
            sid = f"v4-{backend}"
            await _seed_completed(app, sid)
            settled = await store.load(sid)
            assert settled is not None

            def install_v4(_session, _cp):
                return {CHECKPOINT_SCHEMA_VERSION_KEY: 4, "ordinary": "preserved"}

            with checkpoint_preservation._invocation_lifecycle_authority_mutation_scope():
                await store.transform_checkpoint(sid, install_v4)

            before_session = await store.load(sid)
            assert before_session is not None
            raw_before_sqlite: str | None = None
            if backend == "sqlite":
                with sqlite3.connect(tmp_path / "s.db") as conn:
                    raw_before_sqlite = conn.execute(
                        "SELECT state_json FROM cayu_checkpoints WHERE session_id = ?", (sid,)
                    ).fetchone()[0]
            raw_before_cp = await store.load_checkpoint(sid)
            assert raw_before_cp is not None and raw_before_cp[CHECKPOINT_SCHEMA_VERSION_KEY] == 4

            pin = _SettledDeliveryPin(sid, settled.instance_id, settled.run_epoch, "plain", "old")
            fake_prep = _SettledDeliveryPreparation(
                sid,
                settled.instance_id,
                settled.run_epoch,
                pin.intent_sha256,
                "res-old",
                "a" * 64,
                "b" * 64,
                "i-old",
                "n-old",
            )
            assert (
                await _probe_settled_delivery(app, pin=pin, preparation=fake_prep)
            ).status is _SettledDeliveryProbeStatus.UNKNOWN

            after_session = await store.load(sid)
            assert after_session is not None
            assert after_session.last_activity_at == before_session.last_activity_at
            assert await store.load_checkpoint(sid) == raw_before_cp
            if backend == "sqlite":
                with sqlite3.connect(tmp_path / "s.db") as conn:
                    raw_after_sqlite = conn.execute(
                        "SELECT state_json FROM cayu_checkpoints WHERE session_id = ?", (sid,)
                    ).fetchone()[0]
                assert raw_after_sqlite == raw_before_sqlite

            migrated_s, migrated_cp = await load_runtime_session_checkpoint_snapshot(
                app._runtime_session_store, sid
            )
            assert migrated_s.id == sid and migrated_cp is not None
            assert migrated_cp[CHECKPOINT_SCHEMA_VERSION_KEY] > 4

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_settled_delivery_lifecycle_closed_app_and_projection(backend: str, tmp_path: Path) -> None:
    async def scenario() -> None:
        store = _make_store(backend, tmp_path)
        calls: list[int] = []
        sid, owner_db = f"lc-{backend}", tmp_path / "lc-owner.db"
        app_closed = _make_app(store, on_model=calls.append)
        await _seed_completed(app_closed, sid)
        settled = await store.load(sid)
        assert settled is not None
        pin = _SettledDeliveryPin(sid, settled.instance_id, settled.run_epoch, "plain", "once")
        assert (await app_closed.aclose()).settled

        owner_calls = 0

        class _CountingOwner(_SQLiteTestDeliveryOwner):
            async def elect_delivery(self, pin: _SettledDeliveryPin):
                nonlocal owner_calls
                owner_calls += 1
                return await super().elect_delivery(pin)

        fresh_owner = _CountingOwner(
            owner_db, store_identity=backend, access_scope="default", event_key="untouched"
        )
        with pytest.raises(ApplicationAdmissionsSealed):
            await _deliver_settled_text_resume(app_closed, fresh_owner, pin=pin)
        assert owner_calls == 0 and app_closed._admission.in_flight == 0
        with sqlite3.connect(owner_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0] == 0
        with pytest.raises(ApplicationAdmissionsSealed):
            async for _ in app_closed.resume(
                ResumeRequest(session_id=sid, messages=[Message.text("user", "ord")])
            ):
                pass

        projected_types: list[str] = []
        app_open = _make_app(store, on_model=calls.append)
        sid_open = f"{sid}-open"
        await _seed_completed(app_open, sid_open)
        settled_open = await store.load(sid_open)
        assert settled_open is not None
        pin_open = _SettledDeliveryPin(
            sid_open, settled_open.instance_id, settled_open.run_epoch, "plain", "once"
        )
        orig_project = app_open._project_emitted_event_for_public_api

        async def record_project(event):
            projected = await orig_project(event)
            projected_types.append(projected.type)
            return projected

        owner_live = _CountingOwner(
            owner_db, store_identity=backend, access_scope="default", event_key="live-ev"
        )
        with patch.object(
            app_open, "_project_emitted_event_for_public_api", side_effect=record_project
        ):
            assert await _deliver_settled_text_resume(app_open, owner_live, pin=pin_open) is None
        assert EventType.SESSION_COMPLETED in projected_types
        assert app_open._admission.in_flight == 0 and len(calls) == 3
        done = await store.load(sid_open)
        assert done is not None and done.status is SessionStatus.COMPLETED

        repeat = await _deliver_settled_text_resume(app_open, owner_live, pin=pin_open)
        assert isinstance(repeat, _SettledDeliveryProbeResult)
        assert repeat.status is _SettledDeliveryProbeStatus.ADMITTED and len(calls) == 3
        assert (await app_open.aclose()).settled
        calls_before_closed = owner_calls
        for bad_owner in (
            owner_live,
            _CountingOwner(
                owner_db, store_identity=backend, access_scope="default", event_key="after-close"
            ),
        ):
            with pytest.raises(ApplicationAdmissionsSealed):
                await _deliver_settled_text_resume(app_open, bad_owner, pin=pin_open)
        assert owner_calls == calls_before_closed
        with sqlite3.connect(owner_db) as conn:
            assert {r[0] for r in conn.execute("SELECT event_key FROM deliveries").fetchall()} == {
                "live-ev"
            }

    asyncio.run(scenario())


def test_settled_delivery_lifecycle_shutdown_during_election_and_cleanup_on_failure(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        store, closed_resources = InMemorySessionStore(), []

        class _OwnedResource:
            async def close(self) -> None:
                closed_resources.append("closed")

        app = _make_app(store, owned_resources=(_OwnedResource(),))
        await _seed_completed(app, "sd-win")
        s = await store.load("sd-win")
        assert s is not None
        pin = _SettledDeliveryPin("sd-win", s.instance_id, s.run_epoch, "plain", "finish-me")

        observed_in_flight: list[int] = []
        orig_resume_private = app._resume_private

        async def track_resume_private(*args, **kwargs):
            observed_in_flight.append(app._admission.in_flight)
            async for ev in orig_resume_private(*args, **kwargs):
                yield ev

        class _BlockingOwner(_SQLiteTestDeliveryOwner):
            def __init__(self, *args, entered: asyncio.Event, release: asyncio.Event, **kwargs):
                super().__init__(*args, **kwargs)
                self._entered, self._release = entered, release

            async def elect_delivery(self, pin: _SettledDeliveryPin):
                self._entered.set()
                await self._release.wait()
                return await super().elect_delivery(pin)

        owner_db = tmp_path / "sd-win.db"

        async def run_with_shutdown_in_election(
            target_app: CayuApp, *, on_closing=None
        ) -> _SettledDeliveryProbeResult | None:
            entered, release = asyncio.Event(), asyncio.Event()
            owner = _BlockingOwner(
                owner_db,
                store_identity="mem",
                access_scope="default",
                event_key="win",
                entered=entered,
                release=release,
            )
            task = asyncio.create_task(_deliver_settled_text_resume(target_app, owner, pin=pin))
            closer: asyncio.Task[Any] | None = None
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                assert target_app._admission.in_flight == 1
                closer = asyncio.create_task(target_app.aclose(timeout_s=5.0))
                for _ in range(50):
                    if target_app.lifecycle_state == "closing":
                        break
                    await asyncio.sleep(0.01)
                assert target_app.lifecycle_state == "closing" and not closer.done()
                if on_closing is not None:
                    await on_closing()
                release.set()
                res = await asyncio.wait_for(task, timeout=5)
                assert (await asyncio.wait_for(closer, timeout=5)).settled
                return res
            finally:
                release.set()
                for t in (task, closer):
                    if t is not None and not t.done():
                        t.cancel()
                await asyncio.gather(
                    *(t for t in (task, closer) if t is not None), return_exceptions=True
                )

        async def check_sealed_while_closing() -> None:
            assert closed_resources == []
            other = _SQLiteTestDeliveryOwner(
                owner_db, store_identity="mem", access_scope="default", event_key="blocked"
            )
            with pytest.raises(ApplicationAdmissionsSealed):
                await _deliver_settled_text_resume(app, other, pin=pin)
            with pytest.raises(ApplicationAdmissionsSealed):
                async for _ in app.resume(
                    ResumeRequest(session_id="sd-win", messages=[Message.text("user", "no")])
                ):
                    pass

        with patch.object(app, "_resume_private", side_effect=track_resume_private):
            assert (
                await run_with_shutdown_in_election(app, on_closing=check_sealed_while_closing)
                is None
            )
        assert closed_resources == ["closed"] and observed_in_flight == [1]
        assert app._admission.in_flight == 0
        final_s = await store.load("sd-win")
        assert final_s is not None and final_s.status is SessionStatus.COMPLETED
        with sqlite3.connect(owner_db) as conn:
            assert {r[0] for r in conn.execute("SELECT event_key FROM deliveries").fetchall()} == {
                "win"
            }

        # Duplicate readback waited on by aclose(), then settles cleanly.
        app_dup = _make_app(store)
        dup_res = await run_with_shutdown_in_election(app_dup)
        assert isinstance(dup_res, _SettledDeliveryProbeResult)
        assert dup_res.status is _SettledDeliveryProbeStatus.ADMITTED

        # Projection failure closes the delegated stream cleanly and releases admission.
        store_fail = InMemorySessionStore()
        app_fail = _make_app(store_fail)
        await _seed_completed(app_fail, "proj-fail")
        sf = await store_fail.load("proj-fail")
        assert sf is not None
        pf = _SettledDeliveryPin("proj-fail", sf.instance_id, sf.run_epoch, "plain", "boom")
        of = _SQLiteTestDeliveryOwner(
            tmp_path / "pf.db", store_identity="mem", access_scope="default", event_key="pf"
        )

        async def fail_projection(_event):
            raise RuntimeError("projection exploded")

        with (
            patch.object(
                app_fail, "_project_emitted_event_for_public_api", side_effect=fail_projection
            ),
            pytest.raises(RuntimeError, match="projection exploded"),
        ):
            await _deliver_settled_text_resume(app_fail, of, pin=pf)
        assert app_fail._admission.in_flight == 0
        assert (await app_fail.aclose(timeout_s=5.0)).settled

    asyncio.run(scenario())


def test_settled_delivery_keyword_calls_and_direct_probe_shutdown(tmp_path: Path) -> None:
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
        await _seed_completed(app, "kw-settled")
        s = await store.load("kw-settled")
        assert s is not None
        pin = _SettledDeliveryPin("kw-settled", s.instance_id, s.run_epoch, "plain", "kw-body")
        owner_db = tmp_path / "kw-settled.db"
        owner = _SQLiteTestDeliveryOwner(
            owner_db, store_identity="mem", access_scope="default", event_key="kw"
        )

        # Keyword app= calls work for fresh delivery, duplicate delivery, and direct probe.
        assert await _deliver_settled_text_resume(app=app, owner=owner, pin=pin) is None
        prep = owner.stored_preparation()
        assert prep is not None
        rep = await _deliver_settled_text_resume(app=app, owner=owner, pin=pin)
        assert isinstance(rep, _SettledDeliveryProbeResult)
        assert rep.status is _SettledDeliveryProbeStatus.ADMITTED
        direct = await _probe_settled_delivery(app=app, pin=pin, preparation=prep)
        assert direct.status is _SettledDeliveryProbeStatus.ADMITTED

        # Paused direct probe holds app.aclose() and owned_resources open until completion.
        store.pause_next = True
        probe_task: asyncio.Task[Any] | None = None
        close_task: asyncio.Task[Any] | None = None
        try:
            probe_task = asyncio.create_task(
                _probe_settled_delivery(app=app, pin=pin, preparation=prep)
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
            assert probed.status is _SettledDeliveryProbeStatus.ADMITTED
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
            lambda: _deliver_settled_text_resume(app, owner, pin=pin),
            lambda: _deliver_settled_text_resume(app=app, owner=owner, pin=pin),
            lambda: _probe_settled_delivery(app, pin=pin, preparation=prep),
            lambda: _probe_settled_delivery(app=app, pin=pin, preparation=prep),
        ):
            with pytest.raises(ApplicationAdmissionsSealed):
                await call()
        assert store.transform_calls == calls_before

    asyncio.run(scenario())


def test_settled_delivery_host_resume_keeps_caller_inspection_separate(tmp_path: Path) -> None:
    rules = (SessionAccessRule(allow_all=True),)
    ordinary = SessionAccessScope(read=rules, create=rules, execute=rules)

    class Policy(ResourceAccessPolicy):
        authority = "session-policy"

        async def resolve(self, subject: str) -> SessionAccessScope:
            return ordinary if subject == "writer" else replace(ordinary, inspect_state=rules)

    async def scenario() -> None:
        policy = Policy()
        store = InMemorySessionStore()
        calls: list[int] = []
        async with _make_app(store, policy=policy, on_model=calls.append) as app:
            writer = await admit_access(app, "writer")
            await _seed_completed(writer, "scoped")
            session = await store.load("scoped")
            assert session is not None
            binding = session.invocation.resource_access
            assert binding is not None
            pin = _SettledDeliveryPin(
                "scoped", session.instance_id, session.run_epoch, "plain", "go"
            )
            owner = _SQLiteTestDeliveryOwner(
                tmp_path / "host.db", store_identity="memory", access_scope="writer", event_key="go"
            )
            # An explicit caller cannot use the host path, even with another
            # subject's inspection grant or with model bookkeeping disabled.
            other = await admit_access(app, "inspector")
            await _seed_completed(other, "other")
            second = await store.load("other")
            assert second is not None and second.invocation.resource_access is not None
            # Even an inspecting model caller cannot use the operator-only
            # transform that provides a coherent private snapshot.
            other_pin = _SettledDeliveryPin(
                "other", second.instance_id, second.run_epoch, "plain", "go"
            )
            async with (
                execution_access(second.invocation.resource_access, policy, {}),
                model_data_access(),
            ):
                with pytest.raises(NotImplementedError, match="transform_checkpoint"):
                    await _probe_settled_delivery(app, pin=other_pin, preparation=None)
                with pytest.raises(NotImplementedError, match="transform_checkpoint"):
                    await _deliver_settled_text_resume(app, owner, pin=other_pin)

            for caller in (binding, second.invocation.resource_access):
                async with execution_access(caller, policy, {}):
                    with pytest.raises(ResourceAccessDenied):
                        await _deliver_settled_text_resume(app, owner, pin=pin)
                    with pytest.raises(ResourceAccessDenied):
                        await _probe_settled_delivery(app, pin=pin, preparation=None)
            with sqlite3.connect(owner.db_path) as conn:
                assert conn.execute("SELECT COUNT(*) FROM deliveries").fetchone() == (0,)

            # Native resume restores the stored execute grant. That internal
            # binding does not turn this host into an inspecting caller.
            assert await _deliver_settled_text_resume(app, owner, pin=pin) is None
            current = await store.load("scoped")
            assert current is not None and current.status is SessionStatus.COMPLETED
            assert current.run_epoch == session.run_epoch + 2
            assert current.invocation.resource_access == binding
            duplicate = await _deliver_settled_text_resume(app, owner, pin=pin)
            assert (
                duplicate is not None and duplicate.status is _SettledDeliveryProbeStatus.ADMITTED
            )
            assert len(calls) == 3
            async with execution_access(binding, policy, {}):
                with pytest.raises(ResourceAccessDenied):
                    await _probe_settled_delivery(
                        app, pin=pin, preparation=owner.stored_preparation()
                    )

    asyncio.run(scenario())


def test_settled_delivery_uses_application_clock(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        now = datetime.now(UTC) - timedelta(hours=1)
        async with _make_app(store, clock=lambda: now) as app:
            await _seed_completed(app, "clock")
            session = await store.load("clock")
            assert session is not None
            pin = _SettledDeliveryPin(
                "clock", session.instance_id, session.run_epoch, "plain", "go"
            )
            owner = _SQLiteTestDeliveryOwner(
                tmp_path / "clock.db", store_identity="memory", access_scope="host", event_key="go"
            )
            assert await _deliver_settled_text_resume(app, owner, pin=pin) is None
            prep = owner.stored_preparation()
            assert prep is not None
            lifecycle = [
                (event.type, event.timestamp)
                for event in await store.load_events("clock")
                if event.interaction_id == prep.interaction_id
                and event.type in {EventType.INTERACTION_STARTED, EventType.INTERACTION_COMPLETED}
            ]
            assert lifecycle == [
                (EventType.INTERACTION_STARTED, now),
                (EventType.INTERACTION_COMPLETED, now),
            ]
            current = await store.load("clock")
            assert current is not None and current.status is SessionStatus.COMPLETED
            assert current.run_epoch == session.run_epoch + 2

    asyncio.run(scenario())


def test_settled_resume_interrupt_does_not_follow_worker_to_next_delivery(tmp_path: Path) -> None:
    async def scenario() -> None:
        entered = asyncio.Event()

        class Provider(ModelProvider):
            name = "interruptible"
            calls = 0

            async def stream(self, request):
                self.calls += 1
                if self.calls == 3:  # Both sessions have been seeded.
                    entered.set()
                    await asyncio.Event().wait()
                yield ModelStreamEvent.text_delta("done")
                yield ModelStreamEvent.completed()

        provider = Provider()
        async with CayuApp(enable_logging=False) as app:
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="plain", model="plain"))
            for sid in ("interrupted", "next"):
                await _seed_completed(app, sid)

            async def worker():
                task = asyncio.current_task()
                assert task is not None
                states = []
                for sid in ("interrupted", "next"):
                    session = await app.session_store.load(sid)
                    assert session is not None
                    pin = _SettledDeliveryPin(
                        sid, session.instance_id, session.run_epoch, "plain", "go"
                    )
                    owner = _SQLiteTestDeliveryOwner(
                        tmp_path / "owner.db",
                        store_identity="memory",
                        access_scope="host",
                        event_key=sid,
                    )
                    assert await _deliver_settled_text_resume(app, owner, pin=pin) is None
                    states.append((task.cancelling(), cancellation_in_progress()))
                return states

            work = asyncio.create_task(worker())
            try:
                await asyncio.wait_for(entered.wait(), timeout=10)
                async for _ in app.interrupt_session(
                    InterruptSessionRequest(session_id="interrupted")
                ):
                    pass
                states = await asyncio.wait_for(work, timeout=10)
            finally:
                if not work.done():
                    work.cancel()
                await asyncio.gather(work, return_exceptions=True)

            stopped = await app.session_store.load("interrupted")
            completed = await app.session_store.load("next")
            assert stopped is not None and stopped.status is SessionStatus.INTERRUPTED
            assert completed is not None and completed.status is SessionStatus.COMPLETED
            assert provider.calls == 4
            assert states == [(0, False), (0, False)]

    asyncio.run(scenario())
