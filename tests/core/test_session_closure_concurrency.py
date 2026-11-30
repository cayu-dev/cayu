"""Erases of different sessions run at once; the stores' claims decide between them."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from tests.core.session_closure_conformance import create_closure_session
from tests.core.test_tool_effect_store_conformance import _stores

from cayu import CayuApp
from cayu.runtime.session_closure import (
    SessionClosureChildPolicy,
    SessionClosureDisposition,
    SessionClosurePolicy,
    SessionClosureRecord,
)

RECURSIVE = SessionClosurePolicy(child_policy=SessionClosureChildPolicy.RECURSIVE)
# Long enough for any store's erase; an erase held behind another never gets there.
_WAIT_S = 10


class Gate:
    """A dependent store whose erase of a held session waits until it is let go."""

    store_id = "concurrency-gate"

    def __init__(self, *held: str) -> None:
        self.held = set(held)
        self.entered: dict[str, asyncio.Event] = {}
        self.release = asyncio.Event()
        self.erased: list[str] = []

    def _record(self, disposition):
        return SessionClosureRecord(
            store_id=self.store_id, record_class="records", disposition=disposition
        )

    async def inspect_session_closure(self, session_id, *, policy):
        return self._record(SessionClosureDisposition.OWNED_ELIGIBLE)

    async def erase_session_closure(self, session_id, *, policy, plan_id):
        if session_id in self.held:
            self.held.discard(session_id)
            self.entered.setdefault(session_id, asyncio.Event()).set()
            await asyncio.wait_for(self.release.wait(), _WAIT_S)
        self.erased.append(session_id)
        return self._record(SessionClosureDisposition.ERASED)

    async def export_session_closure(self, session_id, *, policy):
        return {"records": []}

    async def wait_entered(self, session_id: str) -> None:
        await asyncio.wait_for(self.entered.setdefault(session_id, asyncio.Event()).wait(), _WAIT_S)


def _app(store, gate: Gate) -> CayuApp:
    return CayuApp(enable_logging=False, session_store=store, session_closure_stores=(gate,))


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_erases_of_different_sessions_run_at_once(backend, tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "different.db", dsn) as open_store:
            store = open_store()
            first, second = f"first-{uuid4().hex}", f"second-{uuid4().hex}"
            for session_id in (first, second):
                await create_closure_session(store, session_id)
            gate = Gate(first, second)
            app = _app(store, gate)

            async def let_go_once_both_wait():
                await gate.wait_entered(first)
                await gate.wait_entered(second)
                gate.release.set()

            reports = await asyncio.gather(
                app.erase_session_closure(first),
                app.erase_session_closure(second),
                let_go_once_both_wait(),
            )
            assert [report.complete for report in reports[:2]] == [True, True]
            for session_id in (first, second):
                assert await store.load(session_id) is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_erases_of_one_session_take_turns(backend, tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "same.db", dsn) as open_store:
            store = open_store()
            session_id = f"same-{uuid4().hex}"
            await create_closure_session(store, session_id)
            gate = Gate(session_id)
            app = _app(store, gate)

            async def let_go():
                await gate.wait_entered(session_id)
                # The second erase is waiting its turn, not erasing beside the first.
                await asyncio.sleep(0)
                assert gate.erased == []
                gate.release.set()

            first, second, _ = await asyncio.gather(
                app.erase_session_closure(session_id),
                app.erase_session_closure(session_id),
                let_go(),
            )
            assert first.complete and not first.already_absent
            # The second finds the first one's outcome.
            assert second.complete and second.already_absent
            assert gate.erased == [session_id]
            assert await store.load(session_id) is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_child_erase_during_its_parents_recursive_erase_is_refused(backend, tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "parent-first.db", dsn) as open_store:
            store = open_store()
            parent, child = f"parent-{uuid4().hex}", f"child-{uuid4().hex}"
            await create_closure_session(store, parent)
            await create_closure_session(store, child, parent)
            gate = Gate(child)
            app = _app(store, gate)
            erasing_parent = asyncio.create_task(
                app.erase_session_closure(parent, policy=RECURSIVE)
            )
            # The parent's closure claimed the child and is erasing it.
            await gate.wait_entered(child)
            with pytest.raises(ValueError, match="unfinished recursive closure"):
                await asyncio.wait_for(app.erase_session_closure(child), _WAIT_S)
            assert await store.load(child) is not None
            gate.release.set()
            report = await erasing_parent
            assert report.complete
            assert gate.erased == [child, parent]
            for session_id in (parent, child):
                assert await store.load(session_id) is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_parents_recursive_erase_during_its_childs_erase_is_refused(backend, tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "child-first.db", dsn) as open_store:
            store = open_store()
            parent, child = f"parent-{uuid4().hex}", f"child-{uuid4().hex}"
            await create_closure_session(store, parent)
            await create_closure_session(store, child, parent)
            gate = Gate(child)
            app = _app(store, gate)
            erasing_child = asyncio.create_task(app.erase_session_closure(child))
            # The child's own closure claimed it and is erasing it.
            await gate.wait_entered(child)
            with pytest.raises(ValueError, match="unfinished recursive closure"):
                await asyncio.wait_for(app.erase_session_closure(parent, policy=RECURSIVE), _WAIT_S)
            assert await store.load(parent) is not None
            gate.release.set()
            assert (await erasing_child).complete
            # With the child gone, the parent's erase goes through.
            assert (await app.erase_session_closure(parent, policy=RECURSIVE)).complete
            assert gate.erased == [child, parent]
            for session_id in (parent, child):
                assert await store.load(session_id) is None

    asyncio.run(scenario())
