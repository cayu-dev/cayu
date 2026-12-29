"""Closure admission checks the complete bounded target set and retired identities."""

import asyncio
from uuid import uuid4

import pytest
from tests.core.session_closure_conformance import create_closure_session
from tests.core.test_tool_effect_store_conformance import _stores

from cayu import AgentSpec, CayuApp, EventType, RunRequest
from cayu.artifacts import ArtifactListResult
from cayu.events import Event
from cayu.runtime.session_closure import (
    ArtifactSessionClosureStore,
    SessionClosureChildPolicy,
    SessionClosureDisposition,
    SessionClosurePolicy,
    SessionClosureRecord,
)
from cayu.sessions._closure_records import session_closure_target_plan_id
from cayu.sessions.forks import fork_session_invocation
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.storage import SQLiteSessionStore


class RecordingDependent:
    store_id = "admission-dependent"

    def __init__(self):
        self.deleted = []

    async def inspect_session_closure(self, session_id, *, policy):
        return SessionClosureRecord(
            store_id=self.store_id,
            record_class="records",
            disposition=SessionClosureDisposition.OWNED_ELIGIBLE,
        )

    async def export_session_closure(self, session_id, *, policy):
        return {"records": []}

    async def erase_session_closure(self, session_id, *, policy, plan_id):
        self.deleted.append(session_id)
        return SessionClosureRecord(
            store_id=self.store_id,
            record_class="records",
            disposition=SessionClosureDisposition.ERASED,
        )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("bound", ["records", "bytes"])
def test_recursive_child_native_inventory_is_bounded(backend, bound, tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "bounded.db", dsn) as open_store:
            store = open_store()
            root, child = f"root-{uuid4().hex}", f"child-{uuid4().hex}"
            await create_closure_session(store, root)
            await create_closure_session(store, child, root)
            for index in range(25):
                await store.append_event(
                    child,
                    Event(
                        id=f"{child}-extra-{index}",
                        session_id=child,
                        type="custom.inventory",
                        payload={"text": "x" * 1024},
                    ),
                )
            dependent = RecordingDependent()
            app = CayuApp(
                enable_logging=False, session_store=store, session_closure_stores=(dependent,)
            )
            policy = SessionClosurePolicy(
                child_policy=SessionClosureChildPolicy.RECURSIVE,
                **({"max_records": 20} if bound == "records" else {"max_bytes": 20000}),
            )
            assert (await app.inspect_session_closure(root, policy=policy)).complete
            assert not (await app.inspect_session_closure(child, policy=policy)).complete
            with pytest.raises(ValueError):
                await app.erase_session_closure(root, policy=policy)
            assert dependent.deleted == []
            assert await store.load(root) is not None
            assert (await store.load(child)).parent_session_id == root
            # Rejection precedes ownership publication too.
            await create_closure_session(store, f"another-{uuid4().hex}", root)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("target_kind", ["root", "child"])
@pytest.mark.parametrize("bound", ["records", "bytes"])
def test_native_inventory_rejection_does_not_publish_claim(
    backend, target_kind, bound, tmp_path, request, monkeypatch
):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "growth.db", dsn) as open_store:
            store, other = open_store(), open_store()
            root, child = uuid4().hex, uuid4().hex
            await create_closure_session(store, root)
            await create_closure_session(store, child, root)
            dependent = RecordingDependent()
            app = CayuApp(
                enable_logging=False, session_store=store, session_closure_stores=(dependent,)
            )
            original = store.claim_session_closure_progress
            attempted = []

            async def claim(progress):
                attempted.append(progress)
                target = root if target_kind == "root" else child
                for _ in range(25 if bound == "records" else 1):
                    await other.append_event(
                        target,
                        Event(
                            id=uuid4().hex,
                            session_id=target,
                            type="custom.inventory",
                            payload={"text": "x" * (25000 if bound == "bytes" else 1)},
                        ),
                    )
                await original(progress)

            monkeypatch.setattr(store, "claim_session_closure_progress", claim)
            with pytest.raises(ValueError, match="exceed"):
                await app.erase_session_closure(
                    root,
                    policy=SessionClosurePolicy(
                        child_policy=SessionClosureChildPolicy.RECURSIVE,
                        **({"max_records": 20} if bound == "records" else {"max_bytes": 20000}),
                    ),
                )
            assert len(attempted) == 1
            assert await other.load_session_closure_progress(root, attempted[0]["plan_id"]) is None
            assert dependent.deleted == []
            assert await other.load(root) is not None
            assert (await other.load(child)).parent_session_id == root
            # A fresh coordinator can admit a sufficient policy; rejection must
            # not strand either target under the insufficient immutable plan.
            monkeypatch.setattr(store, "claim_session_closure_progress", original)
            reopened = open_store()
            fresh = CayuApp(
                enable_logging=False, session_store=reopened, session_closure_stores=(dependent,)
            )
            report = await fresh.erase_session_closure(
                root,
                policy=SessionClosurePolicy(
                    child_policy=SessionClosureChildPolicy.RECURSIVE,
                    max_records=1000,
                    max_bytes=100000,
                ),
            )
            assert report.complete
            assert await reopened.load(root) is None
            assert await reopened.load(child) is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_receipt_alone_retires_creation_identity(backend, tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "receipt-only.db", dsn) as open_store:
            store = open_store()
            target = uuid4().hex
            await create_closure_session(store, target)
            await store.delete_session(
                target,
                closure_receipt={
                    "session_id": target,
                    "plan_id": uuid4().hex * 2,
                    "complete": True,
                },
            )
            other = open_store()
            with pytest.raises(ValueError, match="identity was retired"):
                await create_closure_session(other, target)
            assert await other.load(target) is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("parent", ["root", "child", "empty", "reject"])
def test_recursive_claim_rejects_new_edge_before_any_mutation(
    backend, parent, tmp_path, request, monkeypatch
):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "topology.db", dsn) as open_store:
            store, other = open_store(), open_store()
            root, child, late = (uuid4().hex for _ in range(3))
            await create_closure_session(store, root)
            if parent not in {"empty", "reject"}:
                await create_closure_session(store, child, root)
            dependent = RecordingDependent()
            app = CayuApp(
                enable_logging=False, session_store=store, session_closure_stores=(dependent,)
            )
            original = store.claim_session_closure_progress
            entered, release = asyncio.Event(), asyncio.Event()
            proposed = []

            async def claim(progress):
                proposed.append(progress)
                entered.set()
                await release.wait()
                return await original(progress)

            monkeypatch.setattr(store, "claim_session_closure_progress", claim)
            policy = SessionClosurePolicy(
                child_policy=SessionClosureChildPolicy.REJECT
                if parent == "reject"
                else SessionClosureChildPolicy.RECURSIVE
            )
            closing = asyncio.create_task(app.erase_session_closure(root, policy=policy))
            try:
                await asyncio.wait_for(entered.wait(), 10)
                await create_closure_session(other, late, child if parent == "child" else root)
                release.set()
                with pytest.raises(ValueError, match="lineage changed"):
                    await closing
                assert dependent.deleted == []
                assert (
                    await store.load_session_closure_progress(root, proposed[0]["plan_id"]) is None
                )
                for target in (
                    (root, late) if parent in {"empty", "reject"} else (root, child, late)
                ):
                    assert await other.load(target) is not None
                monkeypatch.setattr(store, "claim_session_closure_progress", original)
                policy = SessionClosurePolicy(child_policy=SessionClosureChildPolicy.RECURSIVE)
                assert (await app.erase_session_closure(root, policy=policy)).complete
                assert await other.load(late) is None
            finally:
                release.set()
                if not closing.done():
                    closing.cancel()
                await asyncio.gather(closing, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_retired_identity_rejected_after_reopening(backend, tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "retired.db", dsn) as open_store:
            store = open_store()
            root, child, source_id = (uuid4().hex for _ in range(3))
            await create_closure_session(store, root)
            await create_closure_session(store, child, root)
            await create_closure_session(store, source_id)
            app = CayuApp(enable_logging=False, session_store=store)
            policy = SessionClosurePolicy(child_policy=SessionClosureChildPolicy.RECURSIVE)
            report = await app.erase_session_closure(root, policy=policy)
            assert report.complete
            other = open_store()
            source = await other.load(source_id)
            for target in (root, child):
                with pytest.raises(ValueError):
                    await other.create(
                        RunRequest(agent_name="closure", messages=[], session_id=target),
                        identity=SessionIdentity(provider_name="test", model="test"),
                    )
                assert await other.load(target) is None
                for method in ("create_fork", "create_fork_with_transcript_validation"):
                    fork = source.model_copy(
                        update={
                            "id": target,
                            "parent_session_id": source_id,
                            "invocation": fork_session_invocation(source),
                        }
                    )
                    with pytest.raises(ValueError):
                        await getattr(other, method)(
                            source_session_id=source_id,
                            fork=fork,
                            source_statuses={source.status},
                            expected_source_run_epoch=source.run_epoch,
                            transcript_cursor=None,
                            checkpoint_transform=lambda *_: None,
                            **(
                                {"transcript_validator": lambda *_: None}
                                if method.endswith("validation")
                                else {}
                            ),
                        )
                    assert await other.load(target) is None
            fresh_app = CayuApp(enable_logging=False, session_store=other)
            replay = await fresh_app.erase_session_closure(root, policy=policy)
            assert replay.complete and replay.already_absent

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_receipt_replay_rejects_live_replacement(backend, tmp_path, request, monkeypatch):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "replay.db", dsn) as open_store:
            store = open_store()
            target = uuid4().hex
            await create_closure_session(store, target)
            original = await store.load(target)
            app = CayuApp(enable_logging=False, session_store=store)
            assert (await app.erase_session_closure(target)).complete
            # A custom/broken backend reports a live replacement under the exact
            # retained receipt. The public replay boundary must not certify absence.
            load = store.load

            async def load_replacement(session_id):
                if session_id == target:
                    return original.model_copy(update={"instance_id": uuid4().hex})
                return await load(session_id)

            monkeypatch.setattr(store, "load", load_replacement)
            with pytest.raises(ValueError, match="receipt conflicts with a live session"):
                await app.erase_session_closure(target)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("field", ["max_records", "max_bytes"])
def test_claim_replay_preserves_admitted_limits(backend, field, tmp_path, request, monkeypatch):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "claim-replay.db", dsn) as open_store:
            store = open_store()
            root = uuid4().hex
            await create_closure_session(store, root)
            original = store.claim_session_closure_progress
            attempted = []

            async def lost_ack(progress):
                attempted.append(progress)
                await original(progress)
                raise OSError("claim acknowledgement lost")

            monkeypatch.setattr(store, "claim_session_closure_progress", lost_ack)
            app = CayuApp(enable_logging=False, session_store=store)
            policy = SessionClosurePolicy(child_policy=SessionClosureChildPolicy.RECURSIVE)
            with pytest.raises(OSError, match="acknowledgement lost"):
                await app.erase_session_closure(root, policy=policy)
            other = open_store()
            # Memory reopens the same instance; restore its real admission seam.
            monkeypatch.setattr(store, "claim_session_closure_progress", original)
            saved = await other.load_session_closure_progress(root, attempted[0]["plan_id"])
            assert saved[field] == getattr(policy, field)
            await other.claim_session_closure_progress(saved)
            with pytest.raises(ValueError, match="progress identity conflict"):
                await other.claim_session_closure_progress({**saved, field: saved[field] + 1})
            assert await other.load_session_closure_progress(root, saved["plan_id"]) == saved
            fresh = CayuApp(enable_logging=False, session_store=other)
            assert (await fresh.erase_session_closure(root, policy=policy)).complete

    asyncio.run(scenario())


def test_postgres_cancellation_during_native_admission_rolls_back(
    tmp_path, postgres_dsn, monkeypatch
):
    async def scenario():
        async with _stores("postgres", tmp_path / "cancel.db", postgres_dsn) as open_store:
            store, other = open_store(), open_store()
            root = uuid4().hex
            await create_closure_session(store, root)
            app = CayuApp(enable_logging=False, session_store=store)
            policy = SessionClosurePolicy(child_policy=SessionClosureChildPolicy.RECURSIVE)
            plan_id = (await app.inspect_session_closure(root, policy=policy)).plan_id
            original = store._load_session_closure_records_set
            entered, release = asyncio.Event(), asyncio.Event()

            async def inventory(cur, session_ids, **limits):
                result = await original(cur, session_ids, **limits)
                # Inspection uses a read-only connection; pause only the claim's
                # write transaction, after its actual inventory query settles.
                await cur.execute("SHOW transaction_read_only")
                if (await cur.fetchone())[0] == "off":
                    entered.set()
                    await release.wait()
                return result

            monkeypatch.setattr(store, "_load_session_closure_records_set", inventory)
            closing = asyncio.create_task(app.erase_session_closure(root, policy=policy))
            try:
                await asyncio.wait_for(entered.wait(), 10)
                closing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await closing
                assert closing.cancelled() and closing.cancelling() == 1
                assert await other.load_session_closure_progress(root, plan_id) is None
                assert await other.load(root) is not None
                # Both the transaction lock and logical ownership must be gone.
                await create_closure_session(other, uuid4().hex, root)
                fresh = CayuApp(enable_logging=False, session_store=other)
                assert (await fresh.erase_session_closure(root, policy=policy)).complete
            finally:
                release.set()
                if not closing.done():
                    closing.cancel()
                await asyncio.gather(closing, return_exceptions=True)

    asyncio.run(scenario())


class _UnfencedArtifacts:
    """An application artifact store that lists session artifacts but can't claim them."""

    id = "unfenced-artifacts"

    async def list(self, **kwargs):
        return ArtifactListResult(artifacts=(), total_count=0)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_unfenced_artifact_store_refuses_deletion_without_leaving_a_lineage_claim(
    backend, tmp_path, request
):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "unfenced.db", dsn) as open_store:
            store = open_store()
            session_id = uuid4().hex
            await create_closure_session(store, session_id)
            app = CayuApp(
                enable_logging=False,
                session_store=store,
                session_closure_stores=(ArtifactSessionClosureStore(_UnfencedArtifacts()),),
            )
            plan_id = (await app.inspect_session_closure(session_id)).plan_id
            for _attempt in range(2):
                with pytest.raises(ValueError, match="Artifact store cannot fence session closure"):
                    await app.delete_session(session_id, finished_only=False)
                with pytest.raises(ValueError, match="Artifact store cannot fence session closure"):
                    await app.erase_session_closure(session_id)
            assert await store.load_session_closure_progress(session_id, plan_id) is None
            # Nothing is left that would refuse the store's own deletion.
            await store.delete_session(session_id)
            assert await store.load(session_id) is None

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_release_session_closure_drops_an_orphaned_lineage_claim(backend, tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "orphan.db", dsn) as open_store:
            store = open_store()
            session_id = uuid4().hex
            await create_closure_session(store, session_id)
            app = CayuApp(enable_logging=False, session_store=store)
            coordinator = app._environment_registry.session_closure
            plan_id = (await app.inspect_session_closure(session_id)).plan_id
            # What a deletion that stopped after claiming lineage leaves behind.
            await coordinator._claim_progress(
                session_id, plan_id, SessionClosurePolicy(), phase="reject"
            )
            with pytest.raises(ValueError, match="unfinished recursive closure"):
                await store.delete_session(session_id)
            assert await app.release_session_closure(session_id) is True
            assert await app.release_session_closure(session_id) is False
            assert await store.load_session_closure_progress(session_id, plan_id) is None
            await store.delete_session(session_id)
            assert await store.load(session_id) is None
            assert await app.release_session_closure(session_id) is False

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("progress_saved", [True, False])
def test_release_session_closure_keeps_a_closure_that_erased_descendants(
    backend, progress_saved, tmp_path, request
):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "started.db", dsn) as open_store:
            store = open_store()
            root, child = uuid4().hex, uuid4().hex
            await create_closure_session(store, root)
            await create_closure_session(store, child, root)
            app = CayuApp(enable_logging=False, session_store=store)
            policy = SessionClosurePolicy(child_policy=SessionClosureChildPolicy.RECURSIVE)
            plan_id = (await app.inspect_session_closure(root, policy=policy)).plan_id
            progress = await app._environment_registry.session_closure._claim_progress(
                root, plan_id, policy, descendants=((child, root),), phase="recursive"
            )
            # The recursive closure deleted the child; without ``progress_saved`` it
            # stopped before recording that in its progress.
            await store.delete_session(
                child,
                closure_receipt={
                    "root_session_id": root,
                    "target_session_id": child,
                    "original_parent_session_id": root,
                    "plan_id": session_closure_target_plan_id(plan_id, child),
                    "operation": "recursive",
                    "complete": True,
                },
            )
            if progress_saved:
                progress["completed"] = [child]
                await store.save_session_closure_progress(progress)
            with pytest.raises(ValueError, match="retry the same deletion"):
                await app.release_session_closure(root, policy=policy)
            # The store refuses it by itself too, from the descendants it reads.
            with pytest.raises(ValueError, match="retry the same deletion"):
                await store.release_session_closure_progress(root, plan_id)
            assert await store.load_session_closure_progress(root, plan_id) is not None
            # Retrying the same deletion still finishes it.
            report = await app.erase_session_closure(root, policy=policy)
            assert report.complete
            assert await store.load(root) is None

    asyncio.run(scenario())


def _assert_active_session_deletion_error(message: str, status: SessionStatus) -> None:
    assert status.value in message
    assert "interrupt_session" in message
    assert "close_session" in message
    assert "reconcile_orphaned_sessions" in message
    assert "interrupted" in message
    assert message.index("close_session") < message.index("reconcile_orphaned_sessions")
    assert "finished_only" not in message


@pytest.mark.parametrize("status", [SessionStatus.RUNNING, SessionStatus.INTERRUPTING])
def test_delete_session_refuses_active_sessions_without_suggesting_finished_only(
    status: SessionStatus,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = uuid4().hex
        await store.create(
            RunRequest(agent_name="closure", messages=[], session_id=session_id),
            identity=SessionIdentity(provider_name="test", model="test"),
        )
        await store.update_status(session_id, status)
        app = CayuApp(enable_logging=False, session_store=store)

        with pytest.raises(ValueError) as default_exc:
            await app.delete_session(session_id)
        with pytest.raises(ValueError) as flag_exc:
            await app.delete_session(session_id, finished_only=False)
        with pytest.raises(ValueError) as closure_exc:
            await app.erase_session_closure(session_id)
        with pytest.raises(ValueError) as validate_exc:
            await app.validate_session_closure(session_id)

        messages = [str(exc.value) for exc in (default_exc, flag_exc, closure_exc, validate_exc)]
        for message in messages:
            _assert_active_session_deletion_error(message, status)
        assert len(set(messages)) == 1
        assert await store.load(session_id) is not None
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [SessionStatus.PENDING, SessionStatus.INTERRUPTED])
def test_delete_session_suggests_finished_only_false_for_quiescent_unfinished_sessions(
    status: SessionStatus,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = uuid4().hex
        await store.create(
            RunRequest(agent_name="closure", messages=[], session_id=session_id),
            identity=SessionIdentity(provider_name="test", model="test"),
        )
        if status is SessionStatus.INTERRUPTED:
            await store.update_status(session_id, SessionStatus.RUNNING)
            await store.update_status(session_id, SessionStatus.INTERRUPTED)
            await store.append_event(
                session_id,
                Event(
                    id=uuid4().hex,
                    session_id=session_id,
                    type=EventType.SESSION_INTERRUPTED,
                    payload={},
                ),
            )
        app = CayuApp(enable_logging=False, session_store=store)

        with pytest.raises(ValueError) as refused:
            await app.delete_session(session_id)
        message = str(refused.value)
        assert status.value in message
        assert "finished_only=False" in message
        assert await store.load(session_id) is not None

        report = await app.delete_session(session_id, finished_only=False)
        assert report is not None and report.complete
        assert await store.load(session_id) is None
        await app.aclose()

    asyncio.run(scenario())


def test_lost_worker_running_session_is_deleted_after_close_session(tmp_path) -> None:
    from tests.lost_worker_lease import run_until_it_dies

    db_path = tmp_path / "lost-worker-delete.db"
    session_id = f"lost-{uuid4().hex}"
    worker_code = (
        "import asyncio, os, sys\n"
        "from tests.runtime.runtime_provider_support import VersionedFakeProvider\n"
        "from cayu import AgentSpec, CayuApp, Message, RunRequest\n"
        "from cayu.storage import SQLiteSessionStore\n"
        "class CrashingProvider(VersionedFakeProvider):\n"
        "    async def stream(self, request):\n"
        "        os._exit(137)\n"
        "        yield\n"
        "async def main():\n"
        "    store = SQLiteSessionStore(sys.argv[1])\n"
        "    app = CayuApp(session_store=store, enable_logging=False)\n"
        "    app.register_provider(CrashingProvider([]), default=True)\n"
        "    app.register_agent(AgentSpec(name='worker', model='fake-model'))\n"
        "    async for _ in app.run(\n"
        "        RunRequest(\n"
        "            session_id=sys.argv[2],\n"
        "            agent_name='worker',\n"
        "            messages=[Message.text('user', 'go')],\n"
        "        )\n"
        "    ):\n"
        "        pass\n"
        "asyncio.run(main())\n"
    )
    run_until_it_dies(
        worker_code,
        str(db_path),
        session_id,
        awaiting="the worker died mid-model-call",
    )

    async def scenario() -> None:
        store = SQLiteSessionStore(db_path)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_agent(AgentSpec(name="worker", model="fake-model"))
        try:
            loaded = await store.load(session_id)
            assert loaded is not None and loaded.status is SessionStatus.RUNNING

            with pytest.raises(ValueError) as default_exc:
                await app.delete_session(session_id)
            with pytest.raises(ValueError) as flag_exc:
                await app.delete_session(session_id, finished_only=False)
            _assert_active_session_deletion_error(str(default_exc.value), SessionStatus.RUNNING)
            assert str(default_exc.value) == str(flag_exc.value)

            closed = await app.close_session(session_id, reason="Worker lost.")
            assert closed.status is SessionStatus.FAILED

            report = await app.delete_session(session_id)
            assert report is not None and report.complete
            assert await store.load(session_id) is None
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(scenario())
