"""Reading a waiting call's knowledge record against the knowledge as it stands now."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_knowledge_reliance import READ, REFUND, SCOPE, Work, _run

from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.records import KnowledgeRevisionRef, KnowledgeStatus
from cayu.knowledge.reliance import knowledge_relied_on
from cayu.notices import InMemoryNoticeStore
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore

GUIDANCE = KnowledgeRevisionRef(entry_id="guidance", revision=1)
OTHER_STORE = "e" * 32


def _work(**options) -> Work:
    return Work(InMemorySessionStore(), [READ, REFUND], notices=InMemoryNoticeStore(), **options)


async def _read(work: Work):
    action = await work.waiting()
    return await knowledge_relied_on(work.app, "work", action.approval_id)


def test_a_waiting_call_on_knowledge_that_still_holds_is_not_in_doubt() -> None:
    now = _run(_work(), _read)
    assert now is not None and now.complete and not now.in_doubt
    [relied] = now.revisions
    assert (relied.entry_id, relied.state, relied.current_revision) == ("guidance", "current", 1)


def test_a_flag_raised_while_the_call_waits_puts_it_in_doubt() -> None:
    async def step(work):
        store_id = await work.knowledge.read_store_identity()
        notices = work.app.notice_store
        await raise_knowledge_flag(notices, GUIDANCE, "wrong", "Wrong", store_id=store_id)
        # Another store's flag on the same entry and revision is not this call's.
        await raise_knowledge_flag(notices, GUIDANCE, "theirs", "Theirs", store_id=OTHER_STORE)
        return await _read(work)

    now = _run(_work(), step)
    assert now is not None and now.complete and now.in_doubt
    [relied] = now.revisions
    assert (relied.state, relied.flags) == ("current", ("wrong",))


def test_a_flag_that_names_no_store_is_shown_and_leaves_the_answer_incomplete() -> None:
    async def step(work):
        await raise_knowledge_flag(work.app.notice_store, GUIDANCE, "old", "Before stores")
        return await _read(work)

    now = _run(_work(), step)
    assert now is not None and now.revisions[0].flags == ("old",)
    assert (now.complete, now.incomplete_because) == (False, ("flag_store_unnamed",))


def test_a_replaced_or_retired_revision_is_in_doubt() -> None:
    async def replaced(work):
        entry = await work.knowledge.get_entry("guidance", access_scope=SCOPE)
        await work.knowledge.append_entry_revision(
            entry.model_copy(update={"revision": 2, "text": "Give 5%."}),
            expected_revision=1,
            access_scope=SCOPE,
        )
        return await _read(work)

    async def retired(work):
        await work.knowledge.transition_entry_status(
            "guidance",
            expected_revision=1,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
            access_scope=SCOPE,
        )
        return await _read(work)

    now = _run(_work(), replaced)
    assert now is not None and (now.revisions[0].state, now.revisions[0].current_revision) == (
        "replaced",
        2,
    )
    now = _run(_work(), retired)
    assert now is not None and now.revisions[0].state == "retired" and now.in_doubt


@pytest.mark.parametrize("bound", [True, False])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_an_entry_retired_under_an_active_only_scope_reads_as_retired(
    backend, bound, tmp_path, monkeypatch
) -> None:
    from tests.core import test_knowledge_reliance as harness

    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

    # What an ordinary agent reads through: active entries of one namespace.
    active_only = KnowledgeAccessScope.for_namespace("default")
    assert active_only.allowed_statuses == [KnowledgeStatus.ACTIVE]
    monkeypatch.setattr(harness, "SCOPE", active_only)
    options = {"access_scope": active_only} if bound else {}
    knowledge = (
        InMemoryKnowledgeStore(**options)
        if backend == "memory"
        else SQLiteKnowledgeStore(tmp_path / "k.db", **options)
    )

    async def retired(work):
        await work.knowledge.transition_entry_status(
            "guidance",
            expected_revision=1,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
            access_scope=active_only,
        )
        return await _read(work)

    now = _run(_work(knowledge=knowledge), retired)
    assert now is not None and now.complete and now.in_doubt
    assert now.revisions[0].state == "retired"


def test_a_revision_from_a_store_that_named_none_cant_be_read() -> None:
    class Unnamed(InMemoryKnowledgeStore):
        async def read_store_identity(self) -> str:
            raise NotImplementedError

    now = _run(_work(knowledge=Unnamed(access_scope=SCOPE)), _read)
    assert now is not None and now.revisions[0].state == "store_unavailable"
    assert now.in_doubt and not now.complete
    assert set(now.incomplete_because) == {"store_unnamed", "store_unavailable"}


def test_an_answered_call_has_nothing_to_read() -> None:
    async def step(work):
        action = await work.waiting()
        await work.approve()
        return await knowledge_relied_on(work.app, "work", action.approval_id)

    assert _run(_work(), step) is None


def test_the_read_is_the_same_after_a_restart(tmp_path) -> None:
    from cayu.storage.sqlite import SQLiteSessionStore

    path = tmp_path / "s.db"
    notices = InMemoryNoticeStore()
    knowledge = InMemoryKnowledgeStore(access_scope=SCOPE)
    work = Work(SQLiteSessionStore(path), [READ, REFUND], knowledge=knowledge, notices=notices)
    first = _run(work, _read)

    async def again():
        reopened = Work(SQLiteSessionStore(path), [], knowledge=knowledge, notices=notices)
        try:
            return await _read(reopened)
        finally:
            await reopened.app.aclose()

    assert asyncio.run(again()) == first


def test_a_store_or_notice_store_that_fails_leaves_the_read_incomplete_not_broken(
    monkeypatch,
) -> None:
    async def step(work):
        action = await work.waiting()

        async def down(*args, **kwargs):
            raise ConnectionError("down")

        monkeypatch.setattr(work.knowledge, "get_entry", down)
        monkeypatch.setattr(work.app.notice_store, "list_notices_with_prefixes", down)
        return await knowledge_relied_on(work.app, "work", action.approval_id)

    now = _run(_work(), step)
    assert now is not None and now.in_doubt and not now.complete
    assert now.revisions[0].state == "store_unavailable"
    assert {"store_unavailable", "flags_unavailable"} <= set(now.incomplete_because)


def _read_elsewhere(tmp_path, *, reader_knowledge=None, with_store=True, setup=None, also=None):
    """The record made by one app, read by another on the same session and notice stores,
    which knows the knowledge stores ``reader_knowledge`` and ``setup`` give it; with
    ``also``, what it gives for that app too."""

    from cayu.storage.sqlite import SQLiteSessionStore

    path = tmp_path / "s.db"
    notices = InMemoryNoticeStore()
    knowledge = InMemoryKnowledgeStore(access_scope=SCOPE)

    async def flag(work):
        store_id = await work.knowledge.read_store_identity()
        await raise_knowledge_flag(notices, GUIDANCE, "wrong", "Wrong", store_id=store_id)
        await raise_knowledge_flag(notices, GUIDANCE, "theirs", "Theirs", store_id=OTHER_STORE)

    work = Work(SQLiteSessionStore(path), [READ, REFUND], knowledge=knowledge, notices=notices)
    _run(work, flag)

    async def read():
        reader = Work(
            SQLiteSessionStore(path),
            [],
            knowledge=reader_knowledge,
            with_store=with_store,
            notices=notices,
        )
        try:
            if setup is not None:
                setup(reader.app, knowledge)
            now = await _read(reader)
            return now if also is None else (now, await also(reader.app))
        finally:
            await reader.app.aclose()

    return asyncio.run(read())


def test_a_store_this_process_cant_open_still_shows_the_flags_on_its_revisions(
    tmp_path,
) -> None:
    # The reader has another store, not the one the call read: its entries can't be read
    # here, but the open flag that names that store is still a doubt on the call.
    now = _read_elsewhere(tmp_path, reader_knowledge=InMemoryKnowledgeStore(access_scope=SCOPE))
    assert now is not None and now.in_doubt and not now.complete
    [relied] = now.revisions
    assert (relied.state, relied.flags) == ("store_unavailable", ("wrong",))
    assert now.incomplete_because == ("store_unavailable",)


def test_a_store_configured_on_an_environment_factory_is_read_but_not_registered_with_cloud(
    tmp_path,
) -> None:
    from cayu.environments import EnvironmentSpec
    from cayu.environments.factory import (
        EnvironmentFactory,
        EnvironmentFactoryRequest,
        EnvironmentFactoryResult,
    )

    class Factory(EnvironmentFactory):
        def __init__(self, store) -> None:
            self._store = store

        @property
        def secret_resolution_scope(self):
            return "static"

        @property
        def configured_knowledge_store(self):
            return self._store

        @property
        def configured_knowledge_access_scope(self):
            return SCOPE

        async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
            raise AssertionError("reading what a call rests on starts no environment")

    def setup(app, knowledge) -> None:
        app.register_environment_factory(EnvironmentSpec(name="coding"), Factory(knowledge))

    async def registered(app):
        from cayu.cloud_inventory import cloud_registration

        return await cloud_registration(app)

    # Only the factory holds the store the call read: the approval reads it, and Cloud
    # registration, which never reports a store only a factory holds, doesn't list it.
    now, registration = _read_elsewhere(tmp_path, with_store=False, setup=setup, also=registered)
    assert [entry.id for entry in registration.knowledge.entries] == []
    assert now is not None and now.complete and now.in_doubt
    [relied] = now.revisions
    assert (relied.state, relied.current_revision, relied.flags) == ("current", 1, ("wrong",))


def test_an_entry_read_through_another_scope_on_the_same_database_is_found(
    monkeypatch,
) -> None:
    from cayu import _knowledge_tool_supply
    from cayu.knowledge.scopes import KnowledgeAccessScope

    # Stores the application built per scope over one database share its identity. The
    # entry is in the call's namespace, and another namespace's store comes first.
    elsewhere = KnowledgeAccessScope.for_namespace("elsewhere")
    sources = _knowledge_tool_supply.application_knowledge_sources

    def both_scopes(app, *, include_factories):
        pairs = list(sources(app, include_factories=include_factories))
        return [(store, elsewhere) for store, _ in pairs] + pairs

    monkeypatch.setattr(_knowledge_tool_supply, "application_knowledge_sources", both_scopes)
    now = _run(_work(), _read)
    assert now is not None and now.complete and not now.in_doubt
    [relied] = now.revisions
    assert (relied.state, relied.current_revision) == ("current", 1)
