"""A per-session erase and a set erase that take the same tree leave it gone, without error."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from tests.core.session_closure_conformance import create_closure_session
from tests.core.test_tool_effect_store_conformance import _stores

from cayu import CayuApp
from cayu.runtime.session_closure import (
    SessionClosureChildPolicy,
    SessionClosureCoordinator,
    SessionClosurePolicy,
)
from cayu.sessions._closure_records import SESSION_CLOSURE_NATIVE_CLASSES
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.sessions.requests import RunRequest

pytestmark = pytest.mark.store_semantics
RECURSIVE = SessionClosureChildPolicy.RECURSIVE


async def _tree(store, prefix: str) -> tuple[str, str]:
    root, child = f"{prefix}-root", f"{prefix}-child"
    await create_closure_session(store, root)
    await create_closure_session(store, child, root)
    await store.update_labels(root, {"job": prefix})
    return root, child


async def _assert_erased_once(store, app, root: str, child: str) -> None:
    """Gone with every native record, and recorded by exactly the closure that took it."""

    for session_id in (root, child):
        assert await store.load(session_id) is None
        records = await store.load_session_closure_records(
            session_id, max_records=100, max_bytes=1024 * 1024
        )
        assert all(records["counts"][name] == 0 for name in SESSION_CLOSURE_NATIVE_CLASSES)
    plan_id = (
        await app.inspect_session_closure(root, policy=SessionClosurePolicy(child_policy=RECURSIVE))
    ).plan_id
    receipt = await store.load_session_closure_receipt(root, plan_id)
    assert receipt is not None and receipt["complete"] is True


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize(
    "moment",
    [
        # Each read the per-session erase makes after it loaded the root: the set
        # erases the tree just before it.
        "query_session_lineage",
        "_require_native_admission",
        "_require_context_view_closure",
        "_require_quiescent_session",
        "_require_dependent_admission",
        "erase",
        "_claim_progress",
    ],
)
def test_a_per_session_erase_whose_tree_a_set_takes_returns_gone(
    backend, moment, tmp_path, request, monkeypatch
):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "race.db", dsn) as open_store:
            store, other = open_store(), open_store()
            root, child = await _tree(store, uuid4().hex)
            one = CayuApp(enable_logging=False, session_store=store)
            setter = CayuApp(enable_logging=False, session_store=other)
            taken: list[tuple[str, ...]] = []

            async def set_takes_it():
                if not taken:
                    taken.append(await setter._delete_finished_session_set([root]))

            if moment == "query_session_lineage":
                original = type(store).query_session_lineage

                async def lineage(self, query):
                    if self is store and query.parent_session_id == root:
                        await set_takes_it()
                    return await original(self, query)

                monkeypatch.setattr(type(store), "query_session_lineage", lineage)
            else:
                original = getattr(SessionClosureCoordinator, moment)

                async def hooked(self, session_id, *args, **kwargs):
                    if self._session_store is store and session_id in (root, child):
                        await set_takes_it()
                    return await original(self, session_id, *args, **kwargs)

                monkeypatch.setattr(SessionClosureCoordinator, moment, hooked)
            report = await one.delete_session(root, finished_only=False, child_policy=RECURSIVE)
            assert taken == [(root,)]
            assert report is None or report.already_absent
            await _assert_erased_once(store, one, root, child)
            await one.aclose()
            await setter.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_a_set_whose_root_a_per_session_erase_takes_reports_it_deleted(
    backend, tmp_path, request, monkeypatch
):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "race.db", dsn) as open_store:
            store, other = open_store(), open_store()
            prefix = uuid4().hex
            root, child = await _tree(store, prefix)
            setter = CayuApp(enable_logging=False, session_store=store)
            one = CayuApp(enable_logging=False, session_store=other)
            original = SessionClosureCoordinator.plan_set

            async def plan_set(self, session_ids, *, policy):
                # Another process erases the root after the set picked it.
                await one.delete_session(root, finished_only=False, child_policy=RECURSIVE)
                return await original(self, session_ids, policy=policy)

            monkeypatch.setattr(SessionClosureCoordinator, "plan_set", plan_set)
            result = await delete_sessions(setter, SessionQuery(labels={"job": prefix}))
            assert result.deleted == (root,) and result.done
            await _assert_erased_once(store, setter, root, child)
            await one.aclose()
            await setter.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_a_tree_that_changes_while_listed_is_refused_not_admitted(
    backend, tmp_path, request, monkeypatch
):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "race.db", dsn) as open_store:
            store, other = open_store(), open_store()
            prefix = uuid4().hex
            root, done = await _tree(store, prefix)
            pending = f"{prefix}-pending"
            await store.create(
                RunRequest(
                    agent_name="closure", messages=[], session_id=pending, parent_session_id=root
                ),
                identity=SessionIdentity(provider_name="test", model="test"),
            )
            app = CayuApp(enable_logging=False, session_store=store)
            one = CayuApp(enable_logging=False, session_store=other)
            original = type(store).query_session_lineage
            removed: list[str] = []

            async def lineage(self, query):
                # Another deletion takes a finished child after the root's children
                # were listed, before this walk reaches it.
                if self is store and query.parent_session_id == done and not removed:
                    await one.delete_session(done)
                    removed.append(done)
                return await original(self, query)

            monkeypatch.setattr(type(store), "query_session_lineage", lineage)
            result = await delete_sessions(app, SessionQuery(labels={"job": prefix}))
            assert removed == [done]
            assert result.deleted == () and [item.session_id for item in result.refused] == [root]
            assert "could not all be listed" in result.refused[0].reason
            # The unfinished child, which needs a close reason, is untouched.
            left = await store.load(pending)
            assert left is not None and left.status is SessionStatus.PENDING
            assert await store.load(root) is not None
            await one.aclose()
            await app.aclose()

    asyncio.run(scenario())
