"""How often one session deletion lists an artifact store, and what each listing still guards."""

from __future__ import annotations

import asyncio
import logging
from collections import Counter

import pytest
from tests.core.session_closure_conformance import create_closure_session

from cayu import CayuApp
from cayu.artifacts import LocalArtifactStore
from cayu.runtime.session_closure import (
    ArtifactSessionClosureStore,
    SessionClosureChildPolicy,
    SessionClosurePolicy,
)
from cayu.storage import SQLiteSessionStore
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope

RECURSIVE = SessionClosurePolicy(child_policy=SessionClosureChildPolicy.RECURSIVE)


@pytest.fixture
def listings():
    """Every listing a counting store makes, by session: ``list`` and the claim's own."""

    return Counter()


class CountingStore(LocalArtifactStore):
    """A local store that counts its listings of each session.

    The local claim lists the session under its lock unless the claim already exists.
    """

    counts: Counter[str | None] = Counter()

    async def list(self, **kwargs):
        self.counts[kwargs.get("session_id")] += 1
        return await super().list(**kwargs)

    async def claim_session_closure(self, session_id, plan_id, **kwargs):
        if await self.load_session_closure_claim(session_id) is None:
            self.counts[session_id] += 1
        return await super().claim_session_closure(session_id, plan_id, **kwargs)


def _counting(path, counts):
    store = CountingStore(path)
    store.counts = counts
    return store


def _app(tmp_path, artifacts, *, knowledge=True):
    return CayuApp(
        enable_logging=False,
        session_store=SQLiteSessionStore(str(tmp_path / "sessions.db")),
        knowledge_store=(
            InMemoryKnowledgeStore(access_scope=KnowledgeAccessScope.privileged())
            if knowledge
            else None
        ),
        session_closure_stores=(ArtifactSessionClosureStore(artifacts),),
    )


async def _tree(app, artifacts, root, child=None):
    await create_closure_session(app.session_store, root)
    await artifacts.put_bytes(b"root", filename="root.txt", session_id=root)
    if child is not None:
        await create_closure_session(app.session_store, child, root)
        await artifacts.put_bytes(b"child", filename="child.txt", session_id=child)


@pytest.mark.parametrize("child", [None, "child"])
def test_single_session_delete_lists_each_session_three_times(tmp_path, listings, child):
    async def run():
        artifacts = _counting(tmp_path / "artifacts", listings)
        app = _app(tmp_path, artifacts)
        await _tree(app, artifacts, "root", child)
        listings.clear()
        report = await app.erase_session_closure(
            "root", policy=RECURSIVE if child else SessionClosurePolicy()
        )
        assert report.complete
        # The inspection, the admission after the session is known to be finished,
        # and the claim under the store's lock. A child is admitted and claimed.
        expected = {"root": 3} if child is None else {"root": 3, "child": 2}
        assert dict(listings) == expected
        assert (await artifacts.list(session_id="root")).total_count == 0

    asyncio.run(run())


@pytest.mark.parametrize("child", [None, "child"])
def test_set_delete_lists_each_session_twice(tmp_path, listings, child, caplog):
    async def run():
        artifacts = _counting(tmp_path / "artifacts", listings)
        app = _app(tmp_path, artifacts)
        await _tree(app, artifacts, "root", child)
        coordinator = app._environment_registry.session_closure
        listings.clear()
        with caplog.at_level(logging.INFO, logger="cayu.runtime.session_closure"):
            plans = await coordinator.plan_set(["root"], policy=RECURSIVE)
            assert await coordinator.erase_set(plans, policy=RECURSIVE) == ("root",)
        # Planning and the claim under the store's lock, for every session of the tree.
        expected = {"root": 2} if child is None else {"root": 2, "child": 2}
        assert dict(listings) == expected
        assert (await artifacts.list(session_id="root")).total_count == 0
        planned, erased = (
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("Session set closure")
        )
        store_id = f"artifact-store:{artifacts.id}"
        assert planned.startswith("Session set closure planned 1 of 1 trees")
        assert " By store: knowledge-store " in planned and f", {store_id} " in planned
        assert erased.startswith("Session set closure erased 1 of 1 trees")
        assert " Dependent stores by store: knowledge-store " in erased
        assert f", {store_id} " in erased

    asyncio.run(run())


def test_a_slow_artifact_claim_lookup_is_charged_to_the_artifact_store(tmp_path, caplog):
    class SlowClaims(LocalArtifactStore):
        async def load_session_closure_claim(self, session_id):
            await asyncio.sleep(0.5)
            return await super().load_session_closure_claim(session_id)

    async def run():
        artifacts = SlowClaims(tmp_path / "artifacts")
        app = _app(tmp_path, artifacts)
        await _tree(app, artifacts, "root")
        coordinator = app._environment_registry.session_closure
        with caplog.at_level(logging.INFO, logger="cayu.runtime.session_closure"):
            await coordinator.plan_set(["root"], policy=RECURSIVE)
        (planned,) = (
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("Session set closure planned")
        )
        split = planned.split(" By store: ", 1)[1].rstrip(".")
        seconds = {
            name: float(value.rstrip("s"))
            for name, value in (part.rsplit(" ", 1) for part in split.split(", "))
        }
        # The knowledge adapter looks up the artifact claim for its sources; that
        # lookup is the artifact store's time, not the knowledge store's.
        assert seconds[f"artifact-store:{artifacts.id}"] >= 0.5
        assert seconds["knowledge-store"] < 0.5

    asyncio.run(run())


def _set_policy(max_records):
    return SessionClosurePolicy(
        child_policy=SessionClosureChildPolicy.RECURSIVE, max_records=max_records
    )


def test_set_claim_takes_an_artifact_published_after_planning(tmp_path):
    async def run():
        artifacts = LocalArtifactStore(tmp_path / "artifacts")
        app = _app(tmp_path, artifacts)
        await _tree(app, artifacts, "root")
        other = await artifacts.put_bytes(b"other", filename="other.txt", session_id="other")
        coordinator = app._environment_registry.session_closure
        plans = await coordinator.plan_set(["root"], policy=RECURSIVE)
        # Published after planning listed the session, before the claim.
        await artifacts.put_bytes(b"late", filename="late.txt", session_id="root")
        await artifacts.put_bytes(b"later", filename="later.txt", session_id="other")
        assert await coordinator.erase_set(plans, policy=RECURSIVE) == ("root",)
        assert (await artifacts.list(session_id="root")).total_count == 0
        assert (await artifacts.list(session_id="other")).total_count == 2
        assert (await artifacts.read_bytes(other.id)).content == b"other"
        # The claim fences the session: nothing published after it survives.
        with pytest.raises(ValueError, match="fenced"):
            await artifacts.put_bytes(b"after", filename="after.txt", session_id="root")

    asyncio.run(run())


def test_set_claim_refuses_a_session_that_outgrew_its_bound_after_planning(tmp_path):
    async def run():
        artifacts = LocalArtifactStore(tmp_path / "artifacts")
        # Without knowledge, whose sources count against the same bound.
        app = _app(tmp_path, artifacts, knowledge=False)
        await _tree(app, artifacts, "root")
        for name in ("second", "third"):
            await artifacts.put_bytes(b"more", filename=f"{name}.txt", session_id="root")
        policy = _set_policy(max_records=3)
        coordinator = app._environment_registry.session_closure
        plans = await coordinator.plan_set(["root"], policy=policy)
        assert [plan.session_id for plan in plans] == ["root"]
        await artifacts.put_bytes(b"late", filename="late.txt", session_id="root")
        # Planning saw the session whole, so no listing is taken before the claim;
        # the store's claim lists under its lock and refuses the larger set.
        assert await coordinator.erase_set(plans, policy=policy) == ()
        assert (await artifacts.list(session_id="root")).total_count == 4
        assert await artifacts.load_session_closure_claim("root") is None
        assert await app.session_store.load("root") is not None

    asyncio.run(run())


def test_set_erase_keeps_an_artifact_pinned_after_planning(tmp_path):
    async def run():
        artifacts = LocalArtifactStore(tmp_path / "artifacts")
        app = _app(tmp_path, artifacts)
        await _tree(app, artifacts, "root")
        (pinned,) = (await artifacts.list(session_id="root")).artifacts
        coordinator = app._environment_registry.session_closure
        plans = await coordinator.plan_set(["root"], policy=RECURSIVE)
        await artifacts.pin(pinned.id, owner="holder")
        assert await coordinator.erase_set(plans, policy=RECURSIVE) == ()
        assert (await artifacts.read_bytes(pinned.id)).content == b"root"
        assert await app.session_store.load("root") is not None

    asyncio.run(run())


def test_plan_from_another_store_instance_lists_again_before_the_claim(tmp_path, listings):
    async def run():
        first = LocalArtifactStore(tmp_path / "artifacts")
        app = _app(tmp_path, first)
        await _tree(app, first, "root")
        plans = await app._environment_registry.session_closure.plan_set(["root"], policy=RECURSIVE)
        # As after a restart: the same root, a new store and coordinator.
        second = _counting(tmp_path / "artifacts", listings)
        reopened = _app(tmp_path, second)
        listings.clear()
        coordinator = reopened._environment_registry.session_closure
        assert await coordinator.erase_set(plans, policy=RECURSIVE) == ("root",)
        assert listings == {"root": 2}
        assert (await second.list(session_id="root")).total_count == 0

    asyncio.run(run())


def test_resumed_closure_lists_nothing_once_the_claim_is_kept(tmp_path, listings):
    class FailingArtifacts(CountingStore):
        fail = True

        async def delete_session_closure_artifact(self, claim, artifact_id):
            if self.fail:
                raise OSError("deletion failed")
            await super().delete_session_closure_artifact(claim, artifact_id)

    async def run():
        artifacts = FailingArtifacts(tmp_path / "artifacts")
        artifacts.counts = listings
        app = _app(tmp_path, artifacts)
        await _tree(app, artifacts, "root")
        assert not (await app.erase_session_closure("root")).complete
        artifacts.fail = False
        listings.clear()
        assert (await app.erase_session_closure("root")).complete
        # Inspection, admission and the claim all read the kept claim instead.
        assert listings == {}
        assert (await artifacts.list(session_id="root")).total_count == 0

    asyncio.run(run())


def test_closure_work_reuses_a_listing_only_for_the_same_store_session_and_scope():
    from cayu.artifacts import access
    from cayu.runtime.session_closure import _ClosureWork

    class Store:
        id = "store"

    reads = []

    async def read(session_id, policy):
        reads.append(session_id)
        return (), False

    async def run():
        policy = SessionClosurePolicy()
        work = _ClosureWork()
        adapter = ArtifactSessionClosureStore(Store())
        twin = ArtifactSessionClosureStore(Store())
        await work.listing(adapter, "a", policy, read)
        await work.listing(adapter, "a", policy, read)
        await work.listing(twin, "a", policy, read)
        await work.listing(adapter, "b", policy, read)
        await work.listing(adapter, "a", SessionClosurePolicy(max_records=5), read)
        assert reads == ["a", "a", "b", "a"]
        assert work.listed_whole(adapter, "a", policy)
        later = work.detached()
        assert later.listed_whole(adapter, "a", policy) and later.seconds == {}
        # Detached, it keeps what a listing proved, not its items.
        await later.listing(adapter, "a", policy, read)
        assert reads == ["a", "a", "b", "a", "a"]
        token = access._active.set(object())
        try:
            assert not work.listed_whole(adapter, "a", policy)
            await work.listing(adapter, "a", policy, read)
        finally:
            access._active.reset(token)
        assert reads == ["a", "a", "b", "a", "a", "a"]

    asyncio.run(run())
