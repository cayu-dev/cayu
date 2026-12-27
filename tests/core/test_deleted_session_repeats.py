"""What a repeated call does once the session that recorded it was deleted."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta
from uuid import uuid4

import pytest
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_session_closure_admission import create_closure_session
from tests.core.test_tool_call_once import ARGS, SendMail, _app, _once
from tests.runtime.runtime_attachment_support import _valid_png_bytes

from cayu import AgentSpec, CayuApp, Message, RunRequest, run_to_completion
from cayu.approvals import ToolCallProposalStatus
from cayu.artifacts.local import LocalArtifactStore
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime.session_closure import SessionClosureChildPolicy
from cayu.sessions import (
    InMemorySessionStore,
    RunOnceRefused,
    RunOnceSessionDeleted,
    SessionIdentity,
    SessionIdRetired,
    SessionQuery,
    SessionStatus,
    SessionStore,
    run_once,
)
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.storage.application import open_application_stores
from cayu.storage.retention import SessionRetentionPolicy
from cayu.tasks import InMemoryTaskStore
from cayu.tools import (
    AgentFile,
    StaticToolPolicy,
    ToolContext,
)
from cayu.tools.agent_runs import AgentRuns

__all__ = ["conformance_postgres_dsn", "session_store_case"]


def _names() -> tuple[str, str, str]:
    """New ones: a PostgreSQL database keeps its receipts from one test to the next."""

    tag = uuid4().hex
    return f"mail-{tag}", f"subject-{tag}", f"work-{tag}"


async def _delete(app: CayuApp, how: str, session_id: str) -> None:
    store = app.session_store
    if how == "app":
        assert (await app.delete_session(session_id, finished_only=False)).complete
    elif how == "bulk":
        assert session_id in (await delete_sessions(app, SessionQuery())).deleted
    elif how == "store":
        await store.delete_session(session_id)
    else:
        policy = SessionRetentionPolicy(
            older_than=timedelta(microseconds=1), mode="delete", dry_run=False
        )
        await store.apply_retention_policy(policy)
    assert await store.load(session_id) is None


def _request(session_id: str) -> RunRequest:
    return RunRequest(
        agent_name="worker", session_id=session_id, messages=[Message.text("user", "Go.")]
    )


def _with_worker(app: CayuApp) -> ScriptedModelProvider:
    provider = ScriptedModelProvider(
        response_factory=lambda request: [
            ModelStreamEvent.text_delta("done"),
            ModelStreamEvent.completed(),
        ]
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="worker", model="scripted"))
    return provider


def _about(app: CayuApp, subject: str = "hello", **fields):
    return app.propose_tool_call_once("mailer", "send_mail", ARGS, subject=subject, **fields)


class _Repeats:
    """One application, and each call that is safe to repeat, by the session that records it."""

    def __init__(self, app: CayuApp, tool: SendMail, provider: ScriptedModelProvider, files: bool):
        tag = uuid4().hex
        self.app, self.tool, self.provider = app, tool, provider
        self.mail, self.subject, self.work = f"mail-{tag}", f"subject-{tag}", f"work-{tag}"
        self.parent, self.child = f"parent-{tag}", f"child-{tag}"
        context = ToolContext(session_id=f"caller-{tag}", agent_name="mailer", idempotency_key=tag)
        self.agents = AgentRuns(app, context, frozenset({"worker"}))
        self.calls = {
            "run_tool_call_once": lambda: _once(app, self.mail),
            "propose_tool_call_once": lambda: _about(app, self.subject),
            "run_once": lambda: run_once(app, _request(self.work)),
            "agents.run": lambda: self.agents.run("worker", "Go."),
        }
        if files:
            image = AgentFile(_valid_png_bytes(), filename="page.png", kind="image")
            self.calls["agents.run, files"] = lambda: self.agents.run(
                "worker", "Read it.", files=[image], key="files"
            )

    def effects(self) -> int:
        return self.tool.calls + len(self.provider.requests)

    async def run_child(self):
        request = _request(self.child).model_copy(update={"parent_session_id": self.parent})
        return await run_once(self.app, request)


@pytest.fixture(params=["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def backend(request) -> str:
    return request.param


@pytest.fixture(params=["bare", "tasks", "tasks and artifacts"])
def repeats(request, backend, tmp_path):
    """The set-ups ``open_application_stores`` gives, with and without a task store."""

    url = request.getfixturevalue("migrated_postgres_url") if backend == "postgres" else None
    tasks, files = request.param != "bare", "artifacts" in request.param

    @asynccontextmanager
    async def opened():
        async with AsyncExitStack() as stack:
            if backend == "memory":
                sessions, task_store = InMemorySessionStore(), InMemoryTaskStore()
            else:
                stores = await stack.enter_async_context(
                    open_application_stores(url, sqlite_path=tmp_path / "app.db", tasks=tasks)
                )
                sessions, task_store = stores.session_store, stores.task_store
            app = CayuApp(
                session_store=sessions,
                task_store=task_store if tasks else None,
                enable_logging=False,
            )
            stack.push_async_callback(app.aclose)
            if files:
                artifacts = LocalArtifactStore(tmp_path / "artifacts", store_id="local")
                app.register_environment(
                    Environment(EnvironmentSpec(name="local"), artifact_store=artifacts),
                    default=True,
                )
            tool = SendMail()
            app.register_agent(AgentSpec(name="mailer", model="unused"), tools=[tool])
            yield _Repeats(app, tool, _with_worker(app), files)

    return opened


def test_every_repeat_is_refused_once_its_session_was_deleted(repeats) -> None:
    async def scenario() -> None:
        async with repeats() as made:
            app = made.app
            recorded = {name: (await call()).session_id for name, call in made.calls.items()}
            done = made.effects()
            assert done == len(made.calls)
            for session_id in recorded.values():
                await _delete(app, "app", session_id)

            for name, call in made.calls.items():
                with pytest.raises(RunOnceSessionDeleted, match="was deleted, so wh") as refused:
                    await call()
                assert isinstance(refused.value, RunOnceRefused)
                assert refused.value.session_id == recorded[name], name
            with pytest.raises(RunOnceSessionDeleted, match="Use another subject"):
                await _about(app, made.subject, ask_again=lambda outcome: True)
            assert made.effects() == done

            # Another name does the work again.
            await _once(app, f"{made.mail}-again")
            assert made.effects() == done + 1

    asyncio.run(scenario())


def test_a_run_whose_parent_was_deleted_with_it_is_refused(repeats) -> None:
    async def scenario() -> None:
        async with repeats() as made:
            assert (await run_once(made.app, _request(made.parent))).ok
            assert (await made.run_child()).ok
            deleted = await made.app.delete_session(
                made.parent, child_policy=SessionClosureChildPolicy.RECURSIVE
            )
            assert deleted.complete
            with pytest.raises(RunOnceSessionDeleted) as refused:
                await made.run_child()
            assert refused.value.session_id == made.child
            assert made.effects() == 2

    asyncio.run(scenario())


def test_an_unfinished_deletion_still_answers_from_the_session(repeats, monkeypatch) -> None:
    async def scenario() -> None:
        async with repeats() as made:
            store = made.app.session_store
            claim = store.claim_session_closure_progress

            async def stops(record, **options) -> None:
                await claim(record, **options)
                raise RuntimeError("stopped part way")

            for call in made.calls.values():
                first = await call()
                monkeypatch.setattr(store, "claim_session_closure_progress", stops)
                with pytest.raises(RuntimeError, match="stopped part way"):
                    await made.app.delete_session(first.session_id)
                assert (await call()).status is first.status
                monkeypatch.setattr(store, "claim_session_closure_progress", claim)
                assert (await made.app.delete_session(first.session_id)).complete
                with pytest.raises(RunOnceSessionDeleted):
                    await call()
            assert made.effects() == len(made.calls)

    asyncio.run(scenario())


def test_a_session_deleted_while_its_repeat_reads_it_is_refused(repeats) -> None:
    async def scenario() -> None:
        async with repeats() as made:
            store = made.app.session_store
            for name, call in made.calls.items():
                first = await call()
                method = (
                    "load_last_numbered_session" if name == "propose_tool_call_once" else "load"
                )
                read = getattr(store, method)

                async def then_deleted(*args, read=read, method=method, first=first, **options):
                    session = await read(*args, **options)
                    delattr(store, method)
                    await _delete(made.app, "app", first.session_id)
                    return session

                setattr(store, method, then_deleted)
                with pytest.raises(RunOnceSessionDeleted, match="was deleted") as refused:
                    await call()
                assert refused.value.session_id == first.session_id, name
            assert made.effects() == len(made.calls)

    asyncio.run(scenario())


def test_a_session_made_and_deleted_after_the_repeat_asked_is_refused(repeats) -> None:
    """The store, the task store or the artifact store refuses the ID, whichever comes first."""

    async def scenario() -> None:
        async with repeats() as made:
            store = made.app.session_store
            for name, call in made.calls.items():
                method = (
                    "last_retired_session_number"
                    if name == "propose_tool_call_once"
                    else "is_session_id_retired"
                )
                asked = getattr(store, method)
                others = []

                async def then_taken(value, asked=asked, method=method, call=call, others=others):
                    answer = await asked(value)
                    delattr(store, method)
                    others.append((await call()).session_id)
                    await _delete(made.app, "app", others[0])
                    return answer

                setattr(store, method, then_taken)
                with pytest.raises(RunOnceSessionDeleted) as refused:
                    await call()
                assert [refused.value.session_id] == others, name
            assert made.effects() == len(made.calls)

    asyncio.run(scenario())


@pytest.mark.parametrize("how", ["app", "bulk"])
def test_a_retired_id_names_no_other_session(session_store_case, how) -> None:
    async def scenario() -> None:
        store = await _open_store(session_store_case)
        mail, _, work = _names()
        tool = SendMail()
        app = _app(tool, store)
        provider = _with_worker(app)
        await _once(app, mail)
        assert (await run_once(app, _request(work))).ok
        assert not await store.is_session_id_retired(mail)
        for session_id in (mail, work):
            if await store.load(session_id) is not None:
                await _delete(app, how, session_id)
            assert await store.is_session_id_retired(session_id)
        # The store's own error, where nothing else is promised.
        with pytest.raises(SessionIdRetired, match="was deleted") as refused:
            await app.propose_tool_call("mailer", "send_mail", ARGS, session_id=mail)
        assert refused.value.session_id == mail
        failed = await run_to_completion(app, _request(work))
        assert failed.status is SessionStatus.FAILED and "was deleted" in (failed.error or "")
        # Before a parent that is gone.
        orphan = _request(work).model_copy(update={"parent_session_id": mail})
        with pytest.raises(SessionIdRetired):
            await store.create(orphan, identity=SessionIdentity(provider_name="t", model="t"))
        assert tool.calls == 1 and len(provider.requests) == 1
        await app.aclose()
        await _close_store(store)

    asyncio.run(scenario())


@pytest.mark.parametrize("oldest_first", [True, False])
def test_a_later_deleted_proposal_counts_over_a_gap(session_store_case, oldest_first) -> None:
    """The first number is free again, and the second is only in a receipt."""

    async def scenario() -> None:
        store = await _open_store(session_store_case)
        _, subject, _ = _names()
        tool = SendMail()
        blocked = _app(tool, store, tool_policy=StaticToolPolicy(deny={"send_mail"}))
        first = await _about(blocked, subject)
        app = _app(tool, store)
        second = await _about(app, subject)
        assert second.status is ToolCallProposalStatus.COMPLETED
        assert first.session_id != second.session_id
        leaves = [("store", first.session_id), ("app", second.session_id)]
        for how, session_id in leaves if oldest_first else reversed(leaves):
            await _delete(app, how, session_id)
        prefix = second.session_id.removesuffix("n12")
        assert await store.last_retired_session_number(prefix) == 2
        with pytest.raises(RunOnceSessionDeleted) as refused:
            await _about(app, subject)
        assert refused.value.session_id == second.session_id
        assert tool.calls == 1
        await _close_store(store)

    asyncio.run(scenario())


def test_a_store_with_receipts_it_cannot_look_up_says_so() -> None:
    class Receipts(InMemorySessionStore):
        is_session_id_retired = SessionStore.is_session_id_retired
        last_retired_session_number = SessionStore.last_retired_session_number

    class NoReceipts(Receipts):
        supports_session_closure_receipts = False

    async def scenario() -> None:
        with pytest.raises(NotImplementedError, match="Implement is_session_id_retired"):
            await Receipts().is_session_id_retired("mail-1")
        with pytest.raises(NotImplementedError, match="Implement last_retired_session_number"):
            await Receipts().last_retired_session_number("mail-")
        assert await NoReceipts().is_session_id_retired("mail-1") is False
        assert await NoReceipts().last_retired_session_number("mail-") is None

    asyncio.run(scenario())


@pytest.mark.parametrize("how", ["store", "retention"])
def test_a_deletion_that_leaves_no_receipt_runs_again(session_store_case, how) -> None:
    if how == "retention" and session_store_case[0] == "memory":
        pytest.skip("The in-memory store has no retention.")

    async def scenario() -> None:
        store = await _open_store(session_store_case)
        mail, subject, work = _names()
        tool = SendMail()
        app = _app(tool, store)
        provider = _with_worker(app)
        for calls in (1, 2):
            assert (await _once(app, mail)).status is ToolCallProposalStatus.COMPLETED
            await _delete(app, how, mail)
            about = (await _about(app, subject)).session_id
            await _delete(app, how, about)
            assert (await run_once(app, _request(work))).ok
            await _delete(app, how, work)
            assert tool.calls == 2 * calls and len(provider.requests) == calls
        await app.aclose()
        await _close_store(store)

    asyncio.run(scenario())


def test_an_earlier_proposal_never_answers_for_a_deleted_one() -> None:
    async def scenario() -> None:
        app = _app(SendMail(), tool_policy=StaticToolPolicy(deny={"send_mail"}))
        first = await _about(app)
        second = await _about(app)
        assert first.status is second.status is ToolCallProposalStatus.BLOCKED
        assert first.session_id != second.session_id
        await app.delete_session(second.session_id)

        for ask_again in (None, lambda outcome: False):
            with pytest.raises(RunOnceSessionDeleted) as refused:
                await _about(app, ask_again=ask_again)
            assert refused.value.session_id == second.session_id
        await app.aclose()

    asyncio.run(scenario())


def test_an_evicted_receipt_no_longer_refuses() -> None:
    async def scenario() -> None:
        tool = SendMail()
        app = _app(tool, InMemorySessionStore(closure_receipt_limit=1))
        await _once(app)
        await app.delete_session("mail-1")
        with pytest.raises(RunOnceSessionDeleted):
            await _once(app)
        await _once(app, "mail-2")
        await app.delete_session("mail-2")
        await _once(app)
        assert tool.calls == 3
        await app.aclose()

    asyncio.run(scenario())


def test_a_task_store_still_refuses_an_id_whose_receipt_was_evicted() -> None:
    async def scenario() -> None:
        tool = SendMail()
        store = InMemorySessionStore(closure_receipt_limit=1)
        app = CayuApp(session_store=store, task_store=InMemoryTaskStore(), enable_logging=False)
        app.register_agent(AgentSpec(name="mailer", model="unused"), tools=[tool])
        for session_id in ("mail-1", "mail-2"):
            await _once(app, session_id)
            await app.delete_session(session_id)
        with pytest.raises(ValueError, match="remains retired by task closure") as refused:
            await _once(app)
        assert not isinstance(refused.value, RunOnceRefused)
        assert tool.calls == 2
        await app.aclose()

    asyncio.run(scenario())


def test_an_unfinished_deletion_keeps_its_own_error(session_store_case, monkeypatch) -> None:
    async def scenario() -> None:
        store = await _open_store(session_store_case)
        mail, _, _ = _names()
        app = _app(SendMail(), store)
        await _once(app, mail)
        claim = store.claim_session_closure_progress

        async def stops(record, **options) -> None:
            await claim(record, **options)
            raise RuntimeError("stopped part way")

        monkeypatch.setattr(store, "claim_session_closure_progress", stops)
        with pytest.raises(RuntimeError, match="stopped part way"):
            await app.delete_session(mail)
        # The session is still there, so a repeat reads it.
        assert (await _once(app, mail)).status is ToolCallProposalStatus.COMPLETED
        with pytest.raises(ValueError, match="unfinished recursive closure") as refused:
            await create_closure_session(store, mail)
        assert not isinstance(refused.value, SessionIdRetired)

        monkeypatch.setattr(store, "claim_session_closure_progress", claim)
        assert (await app.delete_session(mail)).complete
        with pytest.raises(SessionIdRetired):
            await create_closure_session(store, mail)
        await app.aclose()
        await _close_store(store)

    asyncio.run(scenario())
