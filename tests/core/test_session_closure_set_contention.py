"""Set erases on PostgreSQL contend with each other and with session writes without deadlock."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from uuid import uuid4

import pytest
from tests.core.session_closure_conformance import create_closure_session

from cayu import CayuApp
from cayu.events import Event
from cayu.runtime.session_closure import SessionClosureChildPolicy
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.sessions.queries import SessionQuery
from cayu.storage.migrations import SchemaMode
from cayu.storage.postgres import PostgresSessionStore

# A lock wait longer than any of these short transactions takes is a deadlock: fail
# fast rather than hang.
_LOCK_TIMEOUT = "options='-c lock_timeout=5000'"
_SCENARIO_TIMEOUT_S = 120


async def _apps(dsn: str, count: int):
    stores = [
        PostgresSessionStore(f"{dsn} {_LOCK_TIMEOUT}", schema_mode=SchemaMode.CREATE)
        for _ in range(count)
    ]
    apps = [CayuApp(enable_logging=False, session_store=store) for store in stores]
    return stores, apps


async def _close(stores, apps) -> None:
    for app in apps:
        await app.aclose()
    for store in stores:
        await store.close()


async def _trees(store, prefix: str, count: int) -> list[str]:
    roots = []
    for index in range(count):
        root = f"{prefix}-{index}"
        await create_closure_session(store, root)
        await create_closure_session(store, f"{root}-child", root)
        roots.append(root)
    return roots


async def _gone(store, roots) -> bool:
    for root in roots:
        for session_id in (root, f"{root}-child"):
            if await store.load(session_id) is not None:
                return False
    return True


async def _finish(app, store, roots) -> None:
    """What a set leaves is still deleted one closure at a time."""

    for root in roots:
        if await store.load(root) is not None:
            await app.delete_session(
                root, finished_only=False, child_policy=SessionClosureChildPolicy.RECURSIVE
            )


@pytest.mark.parametrize("overlap", [True, False])
def test_concurrent_set_erases_never_deadlock(postgres_dsn, overlap):
    async def scenario():
        stores, apps = await _apps(postgres_dsn, 2)
        try:
            roots = await _trees(stores[0], uuid4().hex, 16)
            first, second = (
                (roots[:12], roots[4:]) if overlap else (roots[:8], list(reversed(roots[8:])))
            )
            erased = await asyncio.wait_for(
                asyncio.gather(
                    apps[0]._delete_finished_session_set(first),
                    apps[1]._delete_finished_session_set(second),
                ),
                _SCENARIO_TIMEOUT_S,
            )
            # No root is erased twice; with disjoint sets both erase all of theirs.
            assert not set(erased[0]) & set(erased[1])
            if not overlap:
                assert sorted(erased[0]) == sorted(first)
                assert sorted(erased[1]) == sorted(second)
            await _finish(apps[0], stores[0], roots)
            assert await _gone(stores[0], roots)
        finally:
            await _close(stores, apps)

    asyncio.run(scenario())


def test_a_set_erase_racing_a_per_session_erase_never_deadlocks(postgres_dsn):
    async def scenario():
        stores, apps = await _apps(postgres_dsn, 2)
        try:
            roots = await _trees(stores[0], uuid4().hex, 12)

            async def one_at_a_time():
                for root in reversed(roots):
                    # Refused while the set holds it; it goes there.
                    with suppress(ValueError):
                        await apps[1].delete_session(
                            root,
                            finished_only=False,
                            child_policy=SessionClosureChildPolicy.RECURSIVE,
                        )

            erased, _ = await asyncio.wait_for(
                asyncio.gather(apps[0]._delete_finished_session_set(roots), one_at_a_time()),
                _SCENARIO_TIMEOUT_S,
            )
            assert set(erased) <= set(roots)
            await _finish(apps[0], stores[0], roots)
            assert await _gone(stores[0], roots)
        finally:
            await _close(stores, apps)

    asyncio.run(scenario())


def test_writes_racing_a_set_erase_never_deadlock_or_orphan(postgres_dsn):
    async def scenario():
        stores, apps = await _apps(postgres_dsn, 2)
        try:
            prefix = uuid4().hex
            roots = await _trees(stores[0], prefix, 12)
            for root in roots:
                await stores[0].update_labels(root, {"job": prefix})
            writer = stores[1]
            late_children: list[str] = []

            async def write():
                for index, root in enumerate(roots):
                    # Claimed by the set, or already gone: refused.
                    with suppress(KeyError, ValueError):
                        await writer.append_event(
                            root,
                            Event(
                                id=f"{root}-late",
                                session_id=root,
                                type="custom.late",
                                payload={},
                            ),
                        )
                    child = f"{root}-late-child"
                    try:
                        await create_closure_session(writer, child, root)
                        late_children.append(child)
                    except (KeyError, ValueError):
                        pass
                    if index % 3 == 0:
                        await asyncio.sleep(0)

            result, _ = await asyncio.wait_for(
                asyncio.gather(
                    delete_sessions(apps[0], SessionQuery(labels={"job": prefix})), write()
                ),
                _SCENARIO_TIMEOUT_S,
            )
            # Every root is gone or refused; nothing is left without its parent.
            assert sorted(
                [*result.deleted, *(item.session_id for item in result.refused)]
            ) == sorted(roots)
            for child in late_children:
                if await stores[0].load(child) is not None:
                    assert await stores[0].load(child.removesuffix("-late-child")) is not None
            for root in result.deleted:
                assert await stores[0].load(root) is None
                assert await stores[0].load(f"{root}-child") is None
        finally:
            await _close(stores, apps)

    asyncio.run(scenario())
