"""What a tool under scoped access learns about a deleted session when it repeats a call.

The oracle is the answer to an ID that somebody else's session still has: a deleted session's
ID gets the same one, unless the runtime made it from the caller's own call.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import Context
from uuid import uuid4

import pytest
from tests.core.test_tool_call_once import ARGS, SendMail

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.approvals import ToolCallProposalStatus
from cayu.evals import ScriptedModelProvider
from cayu.events import EventType
from cayu.providers import ModelStreamEvent
from cayu.resource_access import ResourceAccessPolicy
from cayu.sessions import (
    InMemorySessionStore,
    RunOnceSessionDeleted,
    SessionIdentity,
    SessionStatus,
    SessionStore,
    run_once,
    run_once_attempt_id,
)
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope, SessionAccessSelector
from cayu.sessions.forks import ForkRequestConflict
from cayu.sessions.requests import ForkSessionRequest
from cayu.storage.application import open_application_stores
from cayu.tasks import InMemoryTaskStore
from cayu.tools import (
    AlwaysRequireApprovalToolPolicy,
    SubagentSpec,
    SubagentTool,
    Tool,
    ToolEffect,
    ToolResult,
    ToolSpec,
)

GRANTS = ("read", "create", "execute", "inspect_state")
OWN, FOREIGN = {"team": "own"}, {"team": "foreign"}
IDENTITY = SessionIdentity(provider_name="scripted", model="scripted")


class _Policy(ResourceAccessPolicy):
    authority = "scoped-repeats"

    def __init__(self) -> None:
        self.may()

    def may(self, *, not_: str | None = None) -> None:
        """Everything on the caller's sessions, and on the others' all but one grant."""

        caller, own = (
            SessionAccessRule(selectors=(SessionAccessSelector(key="team", values=(team,)),))
            for team in ("caller", "own")
        )
        self.scope = SessionAccessScope(
            **{grant: (caller,) if grant == not_ else (caller, own) for grant in GRANTS}
        )

    async def resolve(self, subject: str) -> SessionAccessScope:
        return self.scope


class _Caller(Tool):
    """Makes a call from inside a scoped run, and keeps what came of it."""

    spec = ToolSpec(
        name="call", description="Call.", input_schema={"type": "object"}, effect=ToolEffect.NONE
    )
    runs_agents = ("worker",)

    async def run(self, ctx, args) -> ToolResult:
        try:
            self.came = await self.call(ctx)
        except Exception as exc:
            self.came = exc
        return ToolResult(content="called")


class _Scoped:
    def __init__(self, app: CayuApp, policy: _Policy) -> None:
        self.app, self.policy = app, policy
        self.caller, self.mail, self.worked = _Caller(), SendMail(), 0
        app.register_provider(ScriptedModelProvider(response_factory=self._model), default=True)
        app.register_agent(AgentSpec(name="caller", model="caller"), tools=[self.caller])
        app.register_agent(AgentSpec(name="worker", model="worker"))
        app.register_agent(AgentSpec(name="mailer", model="unused"), tools=[self.mail])

    def _model(self, request):
        if request.model == "worker":
            self.worked += 1
        elif not any(message.role == "tool" for message in request.messages):
            if request.model == "lead":
                return [
                    ModelStreamEvent.tool_call(
                        name="subagent", arguments={"agent": "helper", "task": "Go."}
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            return [
                ModelStreamEvent.tool_call(name="call", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]

    def effects(self) -> int:
        return self.worked + self.mail.calls

    async def inside(self, call):
        """What ``call`` gives to a tool of a run that the subject started."""

        self.caller.call, self.caller.came = call, None
        access = await self.app.access("alice")
        request = RunRequest(
            agent_name="caller",
            session_id=f"caller-{uuid4().hex}",
            labels={"team": "caller"},
            messages=[Message.text("user", "Go.")],
        )
        async for _ in access.run(request):
            pass
        assert self.caller.came is not None
        return self.caller.came

    def request(self, session_id: str | None, labels) -> RunRequest:
        return RunRequest(
            agent_name="worker",
            session_id=session_id,
            labels=labels,
            messages=[Message.text("user", "Go.")],
        )

    def named(self, name: str, session_id: str, labels=OWN):
        """A call whose session ID the caller chose."""

        if name == "run_once":
            return run_once(self.app, self.request(session_id, labels))
        if name == "run_tool_call_once":
            return self.app.run_tool_call_once(
                "mailer", "send_mail", ARGS, session_id=session_id, labels=labels
            )
        return self.app.session_store.create(self.request(session_id, labels), identity=IDENTITY)

    def answer(self, came, session_id: str) -> tuple[str, str]:
        if isinstance(came, Exception):
            kind, text = type(came).__name__, str(came)
        else:
            kind, text = str(came.status), str(getattr(came, "error", None))
        return kind, text.replace(session_id, "ID")


@pytest.fixture(params=["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def scoped(request, tmp_path):
    url = request.getfixturevalue("migrated_postgres_url") if request.param == "postgres" else None

    @asynccontextmanager
    async def opened(*, tasks: bool = False):
        async with AsyncExitStack() as stack:
            if request.param == "memory":
                sessions, task_store = InMemorySessionStore(), InMemoryTaskStore()
            else:
                stores = await stack.enter_async_context(
                    open_application_stores(url, sqlite_path=tmp_path / "app.db", tasks=tasks)
                )
                sessions, task_store = stores.session_store, stores.task_store
            policy = _Policy()
            app = CayuApp(
                session_store=sessions,
                task_store=task_store if tasks else None,
                resource_access_policy=policy,
                enable_logging=False,
            )
            stack.push_async_callback(app.aclose)
            yield _Scoped(app, policy)

    return opened


@pytest.mark.parametrize("tasks", [False, True])
@pytest.mark.parametrize("name", ["run_once", "run_tool_call_once", "create"])
def test_a_deleted_session_of_another_subject_answers_like_one_that_is_there(
    scoped, name, tasks
) -> None:
    async def scenario() -> None:
        async with scoped(tasks=tasks) as made:
            for missing in (None, *GRANTS):
                there, deleted = f"there-{uuid4().hex}", f"gone-{uuid4().hex}"
                for session_id in (there, deleted):
                    await made.named(name, session_id, FOREIGN)
                assert (await made.app.delete_session(deleted, finished_only=False)).complete
                done = made.effects()
                made.policy.may(not_=missing)
                answers = {
                    session_id: made.answer(
                        await made.inside(lambda ctx, id_=session_id: made.named(name, id_)),
                        session_id,
                    )
                    for session_id in (there, deleted)
                }
                assert answers[deleted] == answers[there], missing
                if missing is None and name != "create":  # The store refuses a tool any creation.
                    assert "already exists" in answers[there][1]
                assert made.effects() == done
                # Trusted code still learns it.
                if name != "create":
                    with pytest.raises(RunOnceSessionDeleted):
                        await made.named(name, deleted)
                made.policy.may()

    asyncio.run(scenario())


@pytest.mark.parametrize("attempts", [1, 3])
def test_a_later_attempt_of_another_subject_tells_nothing_more(scoped, attempts) -> None:
    async def scenario() -> None:
        async with scoped() as made:
            works = [f"work-{uuid4().hex}" for _ in range(2)]
            for work in works:
                await made.named("run_once", run_once_attempt_id(work, 2), FOREIGN)
            deleted = run_once_attempt_id(works[1], 2)
            assert (await made.app.delete_session(deleted, finished_only=False)).complete
            done, answers = made.effects(), []
            for work in works:

                async def ask(ctx, work=work):
                    return await run_once(made.app, made.request(work, OWN), attempts=attempts)

                answers.append(made.answer(await made.inside(ask), work))
            assert answers[0] == answers[1] and "already exists" in answers[0][1]
            assert made.effects() == done

    asyncio.run(scenario())


@pytest.mark.parametrize("tasks", [False, True])
def test_a_tool_repeats_its_own_call_under_scoped_access(scoped, tasks) -> None:
    async def scenario() -> None:
        async with scoped(tasks=tasks) as made:

            def run(ctx):
                return ctx.agents.run("worker", "Go.")

            async def twice(ctx):
                return await run(ctx), await run(ctx)

            async def deleted_between(ctx):
                first = await run(ctx)
                # An operator's deletion, outside the subject's access.
                deletion = made.app.delete_session(first.session_id)
                assert (await asyncio.create_task(deletion, context=Context())).complete
                with pytest.raises(RunOnceSessionDeleted) as refused:
                    await run(ctx)
                assert refused.value.session_id == first.session_id
                return first

            first, again = await made.inside(twice)
            assert first.status is again.status is SessionStatus.COMPLETED, first.error
            assert first.session_id == again.session_id and made.effects() == 1
            deleted = await made.inside(deleted_between)
            assert not isinstance(deleted, Exception), deleted
            assert deleted.status is SessionStatus.COMPLETED and made.effects() == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("name", ["run_once", "run_tool_call_once"])
def test_a_named_call_runs_once_under_scoped_access(scoped, name) -> None:
    async def scenario() -> None:
        async with scoped() as made:
            named = f"named-{uuid4().hex}"
            for _ in range(2):
                came = await made.inside(lambda ctx: made.named(name, named))
                assert came.status in {SessionStatus.COMPLETED, ToolCallProposalStatus.COMPLETED}
                assert came.session_id == named and made.effects() == 1
            # Its ID proves nothing about whose session it was.
            assert (await made.app.delete_session(named)).complete
            came = await made.inside(lambda ctx: made.named(name, named))
            assert "already exists" in made.answer(came, named)[1] and made.effects() == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("tasks", [False, True])
@pytest.mark.parametrize("how", ["run", "create", "fork"])
def test_a_subject_that_names_a_taken_id_is_told_nothing_more(scoped, how, tasks) -> None:
    """Without any tool: the subject's own run, session or fork under that ID."""

    async def scenario() -> None:
        async with scoped(tasks=tasks) as made:
            there, deleted, source = (f"{name}-{uuid4().hex}" for name in ("a", "b", "source"))
            for session_id in (there, deleted):
                await made.named("run_once", session_id, FOREIGN)
            assert (await made.app.delete_session(deleted, finished_only=False)).complete
            access = await made.app.access("alice")
            async for _ in access.run(made.request(source, OWN)):
                pass
            done = made.effects()

            async def use(session_id: str) -> None:
                if how == "create":
                    await access.sessions.create(made.request(session_id, OWN), identity=IDENTITY)
                    return
                forked = ForkSessionRequest(source_session_id=source, session_id=session_id)
                stream = (
                    access.fork(forked)
                    if how == "fork"
                    else access.run(made.request(session_id, OWN))
                )
                async for _ in stream:
                    pass

            answers = []
            taken = "Existing fork destination" if how == "fork" else "already exists"
            for session_id in (there, deleted):
                with pytest.raises((ValueError, ForkRequestConflict), match=taken) as refused:
                    await use(session_id)
                answers.append(made.answer(refused.value, session_id))
            assert answers[0] == answers[1] and made.effects() == done

    asyncio.run(scenario())


async def _events(stream) -> list:
    return [event async for event in stream]


def test_only_an_id_that_the_caller_names_is_looked_up(monkeypatch) -> None:
    """In a store that keeps closure receipts and can't look one up."""

    monkeypatch.setattr(
        InMemorySessionStore, "is_session_id_retired", SessionStore.is_session_id_retired
    )

    async def scenario() -> None:
        policy = _Policy()
        app = CayuApp(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            resource_access_policy=policy,
            enable_logging=False,
        )
        made = _Scoped(app, policy)
        lead = SubagentTool(app, agents={"helper": SubagentSpec(agent_name="worker")})
        app.register_agent(AgentSpec(name="lead", model="lead"), tools=[lead])
        access = await app.access("alice")

        # Cayu makes the ID: a run's, a subagent's and a fork's.
        for run in (app.run, access.run):
            for agent in ("worker", "lead"):
                before = made.worked
                request = made.request(None, OWN).model_copy(update={"agent_name": agent})
                events = await _events(run(request))
                assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
                assert made.worked == before + 1
        source = events[0].session_id
        assert await _events(access.fork(ForkSessionRequest(source_session_id=source)))

        # The caller names it. Under scoped access the answer needs the read.
        done = made.worked
        for stream in (
            access.run(made.request("named", OWN)),
            access.fork(ForkSessionRequest(source_session_id=source, session_id="named")),
        ):
            with pytest.raises(NotImplementedError, match="Implement is_session_id_retired"):
                await _events(stream)
        with pytest.raises(NotImplementedError, match="Implement is_session_id_retired"):
            await run_once(app, made.request("named", OWN))
        assert made.worked == done and await app.session_store.load("named") is None
        # Outside it a plain run doesn't ask: creating the session refuses a deleted one's ID.
        await _events(app.run(made.request("named", OWN)))
        assert made.worked == done + 1
        assert (await app.delete_session("named")).complete
        with pytest.raises(ValueError):
            await _events(app.run(made.request("named", OWN)))
        await app.aclose()

    asyncio.run(scenario())


def test_a_call_that_waits_for_a_person_is_read_back_under_scoped_access(scoped) -> None:
    async def scenario() -> None:
        async with scoped() as made:
            asks = AlwaysRequireApprovalToolPolicy()
            made.app.register_agent(
                AgentSpec(name="asker", model="unused"), tools=[made.mail], tool_policy=asks
            )
            named = f"named-{uuid4().hex}"
            for _ in range(2):
                came = await made.inside(
                    lambda ctx: made.app.run_tool_call_once(
                        "asker", "send_mail", ARGS, session_id=named, labels=OWN
                    )
                )
                assert not isinstance(came, Exception), came
                assert came.status is ToolCallProposalStatus.PENDING_APPROVAL
            assert made.mail.calls == 0

    asyncio.run(scenario())
