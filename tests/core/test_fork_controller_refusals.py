"""Fork-controller routes answer expected refusals with a reason code and a fixed message."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from tests.core.test_session_fork_overlays import (
    CONTROLLER,
    HOST_AGENT,
    SUBJECT,
    PostJournal,
    ScriptedProvider,
    VoidJournal,
    _calls,
    _completed,
    _controller_server,
    _controller_toolset,
    _drain,
    _fork_request,
    _host_app,
    _http,
    _overlay,
    _run_trunk,
)

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.fork_controllers import ForkController
from cayu.sessions import ForkSessionRequest
from cayu.sessions.forks import ForkRefusalReason, ForkRefused
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.storage import SQLiteSessionStore
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy

DENIED = {"detail": "Fork controller access denied."}


def _refusal(response, status: int, code: str) -> dict:
    assert response.status_code == status, response.text
    detail = response.json()["detail"]
    assert detail["code"] == code
    assert set(detail) >= {"code", "message"}
    return detail


def test_reasons_keep_their_older_exception_bases() -> None:
    assert {reason.value for reason in ForkRefusalReason} >= {
        "source_awaiting_approval",
        "source_interrupted_needs_checkpoint",
        "cursor_requires_no_checkpoint",
    }
    from cayu.sessions.forks import _fork_refused

    state = _fork_refused(ForkRefusalReason.SOURCE_AWAITING_APPROVAL, "waiting")
    request = _fork_refused(ForkRefusalReason.CURSOR_OUT_OF_RANGE, "past", base=ValueError)
    assert isinstance(state, ForkRefused) and isinstance(state, RuntimeError)
    assert isinstance(request, ForkRefused) and isinstance(request, ValueError)
    assert not isinstance(state, ValueError) and not isinstance(request, RuntimeError)
    assert state.args == ("waiting",)


def test_forks_that_cannot_work_on_an_interrupted_source_answer_422_with_a_reason() -> None:
    async def scenario():
        toolset, controller_server = _controller_toolset()
        store = InMemorySessionStore()
        app, _journal = _host_app(store, ScriptedProvider([_completed("closed")]), toolset=toolset)
        await _run_trunk(app)
        server = _controller_server(app)

        async def fork(session_id: str, **changes):
            body = _fork_request(session_id, **changes).model_dump(mode="json")
            return await _http(server, "POST", "/fork-controller/fork", json=body)

        out_of_range = await fork("past-end", transcript_cursor=999, copy_checkpoint=False)
        await store.update_status("trunk", SessionStatus.INTERRUPTED)
        with_checkpoint = await fork("cursor-and-checkpoint", transcript_cursor=1)
        without_checkpoint = await fork("whole-without-checkpoint", copy_checkpoint=False)
        children = [
            await store.load(name)
            for name in ("past-end", "cursor-and-checkpoint", "whole-without-checkpoint")
        ]
        return controller_server, out_of_range, with_checkpoint, without_checkpoint, children

    controller_server, out_of_range, with_checkpoint, without_checkpoint, children = asyncio.run(
        scenario()
    )
    _refusal(out_of_range, 422, "cursor_out_of_range")
    _refusal(with_checkpoint, 422, "cursor_requires_no_checkpoint")
    detail = _refusal(without_checkpoint, 422, "source_interrupted_needs_checkpoint")
    assert "transcript_cursor" in detail["message"]
    assert children == [None, None, None]
    assert controller_server.calls == []


def _approval_app(store, batches) -> tuple[CayuApp, object]:
    toolset, controller_server = _controller_toolset()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(ScriptedProvider(batches))
    app.register_agent(
        AgentSpec(name=HOST_AGENT, model="fake-model"),
        tools=[PostJournal()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=("post_journal",)),
    )
    app.register_agent(AgentSpec(name="payroll", model="fake-model"))
    app.enroll_fork_controller(
        ForkController(
            name=CONTROLLER, subjects=(SUBJECT,), agents=(HOST_AGENT,), mcp_toolsets=(toolset,)
        )
    )
    return app, controller_server


def test_a_whole_fork_of_a_source_waiting_on_an_approval_answers_409() -> None:
    async def scenario():
        store = InMemorySessionStore()
        app, controller_server = _approval_app(
            store, [_calls("post_journal", {"entry": "accrual"})]
        )
        await _run_trunk(app)
        trunk = await store.load("trunk")
        server = _controller_server(app)
        snapshot = await _http(server, "GET", "/fork-controller/sources/trunk/snapshot")
        forked = await _http(
            server,
            "POST",
            "/fork-controller/fork",
            json=_fork_request().model_dump(mode="json"),
        )
        return store, controller_server, trunk, snapshot, forked

    store, controller_server, trunk, snapshot, forked = asyncio.run(scenario())
    assert trunk is not None and trunk.status is SessionStatus.INTERRUPTED
    # A snapshot checks only what no fork may start from; a whole fork keeps the pause.
    assert snapshot.status_code == 200, snapshot.text
    detail = _refusal(forked, 409, "source_awaiting_approval")
    # The fixed message names no session, tool or argument.
    assert "trunk" not in forked.text and "post_journal" not in forked.text
    assert "approval" in detail["message"]
    assert asyncio.run(store.load("compass-child")) is None
    assert controller_server.calls == []


def test_refusals_about_a_foreign_source_stay_403_without_detail() -> None:
    async def scenario():
        store = InMemorySessionStore()
        app, _controller_server_calls = _approval_app(store, [_completed("payroll ran")])
        await _drain(
            app.run(
                RunRequest(
                    session_id="payroll-trunk",
                    agent_name="payroll",
                    messages=[Message.text("user", "Run payroll.")],
                )
            )
        )
        await store.update_status("payroll-trunk", SessionStatus.INTERRUPTED)
        payroll = await store.load("payroll-trunk")
        server = _controller_server(app)
        snapshot = await _http(server, "GET", "/fork-controller/sources/payroll-trunk/snapshot")
        responses = [snapshot]
        for changes in ({}, {"transcript_cursor": 1}, {"copy_checkpoint": False}):
            body = _fork_request(source_session_id="payroll-trunk", **changes)
            responses.append(
                await _http(
                    server, "POST", "/fork-controller/fork", json=body.model_dump(mode="json")
                )
            )
        return payroll, responses

    payroll, responses = asyncio.run(scenario())
    # Each of these would be a reason about the source's state if it were in scope.
    assert payroll is not None and payroll.status is SessionStatus.INTERRUPTED
    for response in responses:
        assert response.status_code == 403, response.text
        assert response.json() == DENIED


def test_a_resume_refused_for_a_profile_mismatch_answers_409_with_the_classes(
    tmp_path: Path,
) -> None:
    database = tmp_path / "host.sqlite"

    async def first_process() -> None:
        toolset, _server = _controller_toolset()
        app, _journal = _host_app(
            SQLiteSessionStore(database), ScriptedProvider([_completed("closed")]), toolset=toolset
        )
        await _run_trunk(app)
        await _drain(
            app.fork_controller_access(SUBJECT).fork(
                ForkSessionRequest(
                    source_session_id="trunk",
                    session_id="compass-child",
                    overlay=_overlay(tools=()),
                )
            )
        )

    async def second_process():
        toolset, controller_server = _controller_toolset()
        provider = ScriptedProvider([_completed("never")])
        app, _journal = _host_app(
            SQLiteSessionStore(database), provider, toolset=toolset, extra_tools=(VoidJournal(),)
        )
        response = await _http(
            _controller_server(app),
            "POST",
            "/fork-controller/resume",
            json=ResumeRequest(
                session_id="compass-child", messages=[Message.text("user", "go")]
            ).model_dump(mode="json"),
        )
        return provider, controller_server, response

    asyncio.run(first_process())
    provider, controller_server, response = asyncio.run(second_process())
    detail = _refusal(response, 409, "execution_profile_mismatch")
    assert "tool_implementations" in detail["changed_component_classes"]
    assert all(type(item) is str for item in detail["changed_component_classes"])
    # The runtime's own message names the session and the host's code; none of it is sent.
    assert "compass-child" not in response.text and "ResumeRequest" not in response.text
    assert provider.requests == []
    assert controller_server.calls == []


@pytest.mark.parametrize("reason", list(ForkRefusalReason))
def test_every_reason_has_a_route_mapping(reason: ForkRefusalReason) -> None:
    from cayu.server.fork_controller import _FORK_REFUSALS

    status, message = _FORK_REFUSALS[reason]
    assert status in {409, 422}
    assert message and "{" not in message


def test_a_source_with_an_operation_in_progress_answers_409_for_snapshot_and_fork() -> None:
    from datetime import UTC, datetime, timedelta

    async def scenario():
        toolset, controller_server = _controller_toolset()
        store = InMemorySessionStore()
        app, _journal = _host_app(store, ScriptedProvider([_completed("closed")]), toolset=toolset)
        await _run_trunk(app)
        checkpoint = await store.load_checkpoint("trunk") or {}
        checkpoint["session_operations"] = {
            "version": 1,
            "active_operation_id": "private-operation-7",
            "records": {
                "private-operation-key": {
                    "operation_id": "private-operation-7",
                    "status": "running",
                    "claim_expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
                }
            },
        }
        await store.checkpoint("trunk", checkpoint)
        server = _controller_server(app)
        snapshot = await _http(server, "GET", "/fork-controller/sources/trunk/snapshot")
        forked = await _http(
            server, "POST", "/fork-controller/fork", json=_fork_request().model_dump(mode="json")
        )
        return store, controller_server, snapshot, forked

    store, controller_server, snapshot, forked = asyncio.run(scenario())
    for response in (snapshot, forked):
        _refusal(response, 409, "source_operation_in_progress")
        assert "private-operation" not in response.text
    assert asyncio.run(store.load("compass-child")) is None
    assert controller_server.calls == []


async def _elapsed_worker_deadline(monkeypatch, *, status=SessionStatus.COMPLETED):
    """A host whose ``trunk`` ran under a worker's default deadline that has since passed."""
    from datetime import UTC, datetime, timedelta

    import cayu.deadlines as deadlines

    now = datetime.now(UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(deadlines, "datetime", Clock)
    toolset, controller_server = _controller_toolset()
    store = InMemorySessionStore()
    provider = ScriptedProvider([_completed("closed"), _completed("Because accruals moved.")])
    app, _journal = _host_app(store, provider, toolset=toolset)
    with deadlines.default_run_deadline(
        deadlines.ExecutionDeadline.after(60, source="task_worker")
    ):
        await _run_trunk(app)
    if status is not SessionStatus.COMPLETED:
        await store.update_status("trunk", status)
    source = await store.load("trunk")
    assert source.status is status and source.execution_deadline.expires_at is not None
    now += timedelta(minutes=2)
    return app, store, controller_server, source


@pytest.mark.parametrize("status", [SessionStatus.COMPLETED, SessionStatus.FAILED])
def test_a_controller_replays_an_ended_source_past_its_worker_deadline(monkeypatch, status):
    async def scenario():
        app, store, _controller, source = await _elapsed_worker_deadline(monkeypatch, status=status)
        server = _controller_server(app)
        body = _fork_request("later", transcript_cursor=1, copy_checkpoint=False)
        payload = body.model_dump(mode="json")
        forked = await _http(server, "POST", "/fork-controller/fork", json=payload)
        assert forked.status_code == 200, forked.text
        fork = await store.load("later")
        assert fork.execution_deadline.expires_at is None
        await _drain(
            app.fork_controller_access(SUBJECT).resume(
                ResumeRequest(session_id="later", messages=[Message.text("user", "Why?")])
            )
        )
        assert (await store.load("later")).status is SessionStatus.COMPLETED
        after = await store.load("trunk")
        assert (after.metadata, after.status) == (source.metadata, source.status)

    asyncio.run(scenario())


def test_a_controller_replays_a_finished_tasks_session_past_its_deadline(monkeypatch):
    """The session ran in a real worker's handler, whose task has completed."""
    from datetime import datetime, timedelta

    import cayu.deadlines as deadlines
    from cayu.tasks import (
        InMemoryTaskStore,
        TaskCreate,
        TaskHandlerOutcome,
        TaskQuery,
        run_task_worker,
    )

    skipped = timedelta()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + skipped

    monkeypatch.setattr(deadlines, "datetime", Clock)

    async def scenario():
        nonlocal skipped
        toolset, _controller = _controller_toolset()
        store, tasks = InMemorySessionStore(), InMemoryTaskStore()
        provider = ScriptedProvider([_completed("closed"), _completed("Because accruals moved.")])
        app, _journal = _host_app(store, provider, toolset=toolset, task_store=tasks)

        async def handle(runtime, task, worker_id):
            await _run_trunk(runtime)
            return TaskHandlerOutcome.COMPLETED

        await tasks.create_task(TaskCreate(task_id="close", type="close"))
        assert (
            await run_task_worker(
                app,
                tasks,
                handle,
                worker_id="worker",
                query=TaskQuery(type="close"),
                max_tasks=1,
                execution_timeout_s=3600,
            )
            == 1
        )
        source = await store.load("trunk")
        assert source.status is SessionStatus.COMPLETED
        assert source.execution_deadline.source == "task_worker"
        skipped = timedelta(hours=8)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(_fork_request("later", transcript_cursor=1, copy_checkpoint=False))
        )
        await _drain(
            controller.resume(
                ResumeRequest(session_id="later", messages=[Message.text("user", "Why?")])
            )
        )
        assert (await store.load("later")).status is SessionStatus.COMPLETED
        assert (await store.load("trunk")).metadata == source.metadata

    asyncio.run(scenario())


def test_a_controllers_replay_takes_the_time_limit_it_is_made_under(monkeypatch):
    import cayu.deadlines as deadlines

    async def scenario():
        app, store, _controller, _source = await _elapsed_worker_deadline(monkeypatch)
        limit = deadlines.ExecutionDeadline.after(30, source="replay_worker")
        with deadlines.default_run_deadline(limit):
            await _drain(
                app.fork_controller_access(SUBJECT).fork(
                    _fork_request("later", transcript_cursor=1, copy_checkpoint=False)
                )
            )
        stored = (await store.load("later")).execution_deadline
        assert (stored.expires_at, stored.source) == (limit.expires_at, "replay_worker")

    asyncio.run(scenario())


def test_an_interrupted_source_past_its_deadline_refuses_before_streaming(monkeypatch):
    async def scenario():
        app, store, controller_server, source = await _elapsed_worker_deadline(
            monkeypatch, status=SessionStatus.INTERRUPTED
        )
        body = _fork_request("later", transcript_cursor=1, copy_checkpoint=False)
        response = await _http(
            _controller_server(app),
            "POST",
            "/fork-controller/fork",
            json=body.model_dump(mode="json"),
        )
        assert await store.load("later") is None
        assert (await store.load("trunk")).metadata == source.metadata
        assert controller_server.calls == []
        return response

    detail = _refusal(asyncio.run(scenario()), 422, "execution_deadline_expired")
    assert detail["message"] == "The execution deadline for this operation has expired."


def test_an_ordinary_fork_keeps_its_ended_sources_deadline(monkeypatch):
    from cayu.deadlines import ExecutionDeadlineExceeded

    async def scenario():
        app, store, _controller, _source = await _elapsed_worker_deadline(monkeypatch)
        with pytest.raises(ExecutionDeadlineExceeded):
            await _drain(
                app.fork_session(ForkSessionRequest(source_session_id="trunk", session_id="later"))
            )
        assert await store.load("later") is None

    asyncio.run(scenario())
