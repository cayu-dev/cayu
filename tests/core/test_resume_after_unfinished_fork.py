"""A session goes on after a fork of it recorded its intent and never finished."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.session_store_conformance.support import (
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_fork_controller_lost_answers import (
    _host_goes_on,
    _new_prompt_fork,
    _prompt_app,
    _statuses,
)
from tests.core.test_fork_controller_model_runs import _in_store
from tests.core.test_session_fork_overlays import (
    SUBJECT,
    _controller_server,
    _drain,
    _http,
    _run_trunk,
)

from cayu import EventType, Message, ResumeRequest
from cayu.runtime._session_engine import SessionEngine
from cayu.runtime._session_run.resume_preparation import _ResumePreparation
from cayu.sessions.requests import CompactSessionRequest

__all__ = ["conformance_postgres_dsn", "session_store_case"]


class _ProcessLost(BaseException):
    """Stands for a process that ends where it is raised."""


def _lost(error: BaseException) -> bool:
    return isinstance(error, _ProcessLost) or (
        isinstance(error, BaseExceptionGroup) and error.subgroup(_ProcessLost) is not None
    )


async def _fork_that_dies(app, monkeypatch, request, *, committed: bool) -> None:
    store = app.session_store
    create = type(store).create_profiled_fork
    publish = type(store).publish_checkpoint_and_events
    gone = False

    async def dies(self, *args, **kwargs):
        nonlocal gone
        gone = True
        if committed:
            await create(self, *args, **kwargs)
        raise _ProcessLost

    async def writes(self, *args, **kwargs):
        if gone:
            raise _ProcessLost
        return await publish(self, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(type(store), "create_profiled_fork", dies)
        patched.setattr(type(store), "publish_checkpoint_and_events", writes)
        with pytest.raises(BaseException) as died:
            await _drain(app.fork_controller_access(SUBJECT).fork(request))
    assert _lost(died.value)
    source = request.source_session_id
    assert await _statuses(store, source) == ["prepared"]


def test_a_resume_gives_up_a_fork_that_never_made_its_child(
    session_store_case, monkeypatch
) -> None:
    async def scenario(store):
        app = _prompt_app(store)
        await _run_trunk(app)
        await _fork_that_dies(app, monkeypatch, _new_prompt_fork("one"), committed=False)
        await _host_goes_on(app)
        assert await _statuses(store) == []
        assert await store.load("one") is None

        # The request was never carried out, so it can still be, from where the source is now.
        await _drain(app.fork_controller_access(SUBJECT).fork(_new_prompt_fork("one")))
        assert await _statuses(store) == ["completed"]
        assert len(await store.load_transcript("one")) == len(await store.load_transcript("trunk"))
        await _host_goes_on(app)

    _in_store(session_store_case, scenario)


def test_a_resume_keeps_the_record_of_a_child_that_was_made(
    session_store_case, monkeypatch
) -> None:
    async def scenario(store):
        app = _prompt_app(store)
        await _run_trunk(app)
        request = _new_prompt_fork("one")
        await _fork_that_dies(app, monkeypatch, request, committed=True)
        await _host_goes_on(app)
        assert await _statuses(store) == ["completed"]
        assert await _drain(app.fork_controller_access(SUBJECT).fork(request))

    _in_store(session_store_case, scenario)


def test_a_resume_that_commits_before_the_child_refuses_the_fork(
    session_store_case, monkeypatch
) -> None:
    async def scenario(store):
        app = _prompt_app(store)
        await _run_trunk(app)
        create = type(store).create_profiled_fork

        async def overtaken(self, *args, **kwargs):
            await _host_goes_on(app)
            return await create(self, *args, **kwargs)

        with monkeypatch.context() as patched:
            patched.setattr(type(store), "create_profiled_fork", overtaken)
            with pytest.raises(ValueError, match="changed while the fork was being prepared"):
                await _drain(app.fork_controller_access(SUBJECT).fork(_new_prompt_fork("one")))
        assert await store.load("one") is None
        assert await _statuses(store) == []
        await _host_goes_on(app)

    _in_store(session_store_case, scenario)


@pytest.mark.parametrize("fork_dies", [False, True])
def test_a_child_that_commits_before_the_resume_stays_whole(
    session_store_case, monkeypatch, fork_dies: bool
) -> None:
    async def scenario(store):
        app = _prompt_app(store)
        await _run_trunk(app)
        at_admission, child_made = asyncio.Event(), asyncio.Event()
        create = type(store).create_profiled_fork
        publish = type(store).publish_checkpoint_and_events
        admit = _ResumePreparation.submit
        gone = False

        async def admitted_late(self, *args):
            at_admission.set()
            await child_made.wait()
            return await admit(self, *args)

        async def writes(self, *args, **kwargs):
            if gone:
                raise _ProcessLost
            return await publish(self, *args, **kwargs)

        async def made_in_between(self, *args, **kwargs):
            nonlocal gone
            # The resume has read a source whose fork has no child yet.
            resume = asyncio.create_task(_host_goes_on(app))
            admitted = asyncio.create_task(at_admission.wait())
            await asyncio.wait({admitted, resume}, return_when=asyncio.FIRST_COMPLETED)
            if not at_admission.is_set():
                resume.result()
            result = await create(self, *args, **kwargs)
            child_made.set()
            await resume
            if fork_dies:
                gone = True
                raise _ProcessLost
            return result

        request = _new_prompt_fork("one")
        access = app.fork_controller_access(SUBJECT)
        with monkeypatch.context() as patched:
            patched.setattr(type(store), "create_profiled_fork", made_in_between)
            patched.setattr(type(store), "publish_checkpoint_and_events", writes)
            patched.setattr(_ResumePreparation, "submit", admitted_late)
            if fork_dies:
                with pytest.raises(BaseException) as died:
                    await _drain(access.fork(request))
                assert _lost(died.value)
            else:
                assert await _drain(access.fork(request))
        child = await store.load("one")
        # The same request still finds the child, and both sessions go on.
        assert await _drain(access.fork(request))
        assert await store.load("one") == child
        assert await _statuses(store) == ([] if fork_dies else ["completed"])
        await _host_goes_on(app)
        resume = ResumeRequest(session_id="one", messages=[Message.text("user", "Go on.")])
        events = await _drain(app.resume(resume))
        assert events[-1].type is EventType.SESSION_COMPLETED

    _in_store(session_store_case, scenario)


@pytest.mark.parametrize("fork_dies", [False, True])
def test_a_resume_that_first_sees_the_child_at_admission_is_admitted(
    session_store_case, monkeypatch, fork_dies: bool
) -> None:
    async def scenario(store):
        app = _prompt_app(store)
        await _run_trunk(app)
        before_last_read, child_made = asyncio.Event(), asyncio.Event()
        create = type(store).create_profiled_fork
        publish = type(store).publish_checkpoint_and_events
        cutover = SessionEngine._require_active_egress_profile_cutover
        gone = False

        async def late_last_read(self, *args, **kwargs):
            # Prompt intents were reconciled and stored; the last read comes next.
            before_last_read.set()
            await child_made.wait()
            return await cutover(self, *args, **kwargs)

        async def writes(self, *args, **kwargs):
            if gone:
                raise _ProcessLost
            return await publish(self, *args, **kwargs)

        async def made_in_between(self, *args, **kwargs):
            nonlocal gone
            resume = asyncio.create_task(_host_goes_on(app))
            waiting = asyncio.create_task(before_last_read.wait())
            await asyncio.wait({waiting, resume}, return_when=asyncio.FIRST_COMPLETED)
            if not before_last_read.is_set():
                resume.result()
            assert await _statuses(store) == ["prepared"]
            result = await create(self, *args, **kwargs)
            child_made.set()
            await resume
            # The admission stored the completion it had only read.
            assert await _statuses(store) == ["completed"]
            if fork_dies:
                gone = True
                raise _ProcessLost
            return result

        request = _new_prompt_fork("one")
        access = app.fork_controller_access(SUBJECT)
        with monkeypatch.context() as patched:
            patched.setattr(type(store), "create_profiled_fork", made_in_between)
            patched.setattr(type(store), "publish_checkpoint_and_events", writes)
            patched.setattr(SessionEngine, "_require_active_egress_profile_cutover", late_last_read)
            if fork_dies:
                with pytest.raises(BaseException) as died:
                    await _drain(access.fork(request))
                assert _lost(died.value)
            else:
                assert await _drain(access.fork(request))
        assert await _drain(access.fork(request))
        assert await _statuses(store) == ["completed"]
        await _host_goes_on(app)

    _in_store(session_store_case, scenario)


def test_a_controller_resumes_its_fork_after_an_unfinished_fork_of_it(
    session_store_case, monkeypatch
) -> None:
    async def scenario(store):
        app = _prompt_app(store)
        await _run_trunk(app)
        access = app.fork_controller_access(SUBJECT)
        await _drain(access.fork(_new_prompt_fork("one")))
        nested = _new_prompt_fork("two").model_copy(update={"source_session_id": "one"})
        await _fork_that_dies(app, monkeypatch, nested, committed=False)
        answer = await _http(
            _controller_server(app),
            "POST",
            "/fork-controller/resume",
            json=ResumeRequest(
                session_id="one", messages=[Message.text("user", "Go on.")]
            ).model_dump(mode="json", exclude_unset=True),
        )
        assert answer.status_code == 200, answer.text
        assert "session.completed" in answer.text
        assert await _statuses(store, "one") == []

    _in_store(session_store_case, scenario)


def test_compaction_still_waits_and_says_what_to_do(session_store_case, monkeypatch) -> None:
    async def scenario(store):
        app = _prompt_app(store)
        await _run_trunk(app)
        await _fork_that_dies(app, monkeypatch, _new_prompt_fork("one"), committed=False)
        source = await store.load("trunk")
        request = CompactSessionRequest(
            session_id="trunk",
            idempotency_key="compact-1",
            expected_run_epoch=source.run_epoch,
            expected_transcript_cursor=await store.load_transcript_cursor("trunk"),
        )
        with pytest.raises(RuntimeError, match="Resume the session to give that fork up"):
            await _drain(app.compact_session(request))
        assert await _statuses(store) == ["prepared"]

    _in_store(session_store_case, scenario)
