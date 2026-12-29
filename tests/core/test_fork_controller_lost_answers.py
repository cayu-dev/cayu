"""What a controller that lost an answer learns from sending the same request again,
and the limit on how many forks a controller may have."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.core.session_store_conformance.support import (
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_fork_controller_model_runs import _in_store
from tests.core.test_fork_controller_total_budget import GatedProvider
from tests.core.test_on_idle_delivery_on_resume import _FailingTerminalToolEventStore
from tests.core.test_session_fork_overlays import (
    CONTROLLER,
    HOST_AGENT,
    LOOKUP,
    SUBJECT,
    ScriptedProvider,
    _calls,
    _completed,
    _controller_server,
    _controller_toolset,
    _drain,
    _fork_request,
    _host_app,
    _http,
    _run_trunk,
)

from cayu import EventType, Message, ResumeRequest
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.environments import Environment, EnvironmentSpec
from cayu.fork_controllers import ForkController, ForkControllerAccess, ForkControllerDenied
from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed
from cayu.runtime.execution_profiles import ExecutionProfileAdoptionRejected
from cayu.server.fork_controller import create_fork_controller_router
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.forks import (
    ForkRefusalReason,
    ForkRefused,
    ForkRequestConflict,
    ForkWorkspaceUnavailable,
    _max_forks_reached,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import (
    SessionApprovalCheckpointPending,
    SessionInputCheckpointPending,
    SessionInterruptionCascadePending,
    SessionStatusConflict,
    SessionToolEffectPending,
    SessionWakeCheckpointPending,
)

__all__ = ["conformance_postgres_dsn", "session_store_case"]

FORK = _fork_request().session_id


def _resume(**changes: Any) -> dict[str, Any]:
    request = ResumeRequest(session_id=FORK, messages=[Message.text("user", "Go on.")], **changes)
    return request.model_dump(mode="json", exclude_unset=True)


async def _send(server, key: str | None = None, **changes: Any):
    headers = {} if key is None else {"Idempotency-Key": key}
    return await _http(
        server, "POST", "/fork-controller/resume", json=_resume(**changes), headers=headers
    )


async def _fork(app, name: str = FORK) -> None:
    await _drain(app.fork_controller_access(SUBJECT).fork(_fork_request(name)))


def _code(response, status: int = 409) -> str:
    assert response.status_code == status, response.text
    return response.json()["detail"]["code"]


def _set_max_forks(app, limit: int | None) -> None:
    enrolled = app._agent_registry._fork_controllers
    from dataclasses import replace

    enrolled[CONTROLLER] = replace(enrolled[CONTROLLER], max_forks=limit)


def test_a_key_tells_whether_the_resume_that_lost_its_answer_ran(session_store_case) -> None:
    async def scenario(store):
        toolset, _server = _controller_toolset()
        provider = ScriptedProvider([_completed(str(n)) for n in range(6)])
        app, _journal = _host_app(store, provider, toolset=toolset)
        await _run_trunk(app)
        await _fork(app)
        server = _controller_server(app)
        snapshot = await _http(server, "GET", f"/fork-controller/sources/{FORK}/snapshot")
        epoch = snapshot.json()["run_epoch"]

        ran = await _send(server, "turn-1", expected_run_epoch=epoch)
        again = await _send(server, "turn-1", expected_run_epoch=epoch)
        other = await _send(server, "turn-2", expected_run_epoch=epoch)
        # The host continues the fork; the first turn's evidence stays.
        await _drain(app.resume(ResumeRequest(**_resume())))
        after_host = await _send(server, "turn-1", expected_run_epoch=epoch)
        without_epoch = await _send(server, "turn-1")
        requests_before = len(provider.requests)
        # The turn that was fenced never ran, so its key still can.
        fenced_turn = await _send(server, "turn-2")
        starts = await store.query_events(
            EventQuery(session_id=FORK, event_type=EventType.INTERACTION_STARTED)
        )
        return (
            ran,
            [_code(answer) for answer in (again, other, after_host, without_epoch)],
            requests_before,
            fenced_turn,
            len(provider.requests),
            len(starts),
        )

    ran, codes, before, fenced_turn, after, starts = _in_store(session_store_case, scenario)
    assert ran.status_code == 200 and "session.completed" in ran.text
    assert codes == [
        "resume_already_admitted",
        "session_run_fenced",
        "resume_already_admitted",
        "resume_already_admitted",
    ]
    assert (before, after) == (3, 4)  # trunk, turn-1, the host's turn; then turn-2
    assert fenced_turn.status_code == 200
    assert starts == 3


def test_two_sends_of_one_key_admit_one_resume(session_store_case) -> None:
    async def scenario(store):
        toolset, _server = _controller_toolset()
        provider = ScriptedProvider([_completed(str(n)) for n in range(4)])
        app, _journal = _host_app(store, provider, toolset=toolset)
        await _run_trunk(app)
        await _fork(app)
        server = _controller_server(app)
        answers = await asyncio.gather(*(_send(server, "turn-1") for _ in range(3)))
        return answers, len(provider.requests)

    answers, requests = _in_store(session_store_case, scenario)
    assert sorted(answer.status_code for answer in answers) == [200, 409, 409]
    assert {_code(answer) for answer in answers if answer.status_code == 409} == {
        "resume_already_admitted"
    }
    assert requests == 2


def test_a_send_that_passed_the_check_before_the_other_ended_does_not_run_again(
    session_store_case, monkeypatch
) -> None:
    async def scenario(store):
        toolset, _server = _controller_toolset()
        provider = ScriptedProvider([_completed(str(n)) for n in range(4)])
        app, _journal = _host_app(store, provider, toolset=toolset)
        await _run_trunk(app)
        await _fork(app)
        access = app.fork_controller_access(SUBJECT)
        request = ResumeRequest(**_resume())
        resume = app.resume

        async def overtaken(late_request):
            monkeypatch.setattr(app, "resume", resume)
            await _drain(access.resume(request, idempotency_key="turn-1"))
            async for event in resume(late_request):
                yield event

        monkeypatch.setattr(app, "resume", overtaken)
        with pytest.raises(ForkRefused) as refused:
            await _drain(access.resume(request, idempotency_key="turn-1"))
        return refused.value.reason, len(provider.requests)

    reason, requests = _in_store(session_store_case, scenario)
    assert reason is ForkRefusalReason.RESUME_ALREADY_ADMITTED
    assert requests == 2


def test_a_running_resume_answers_by_key_and_other_resumes_get_a_code() -> None:
    async def scenario():
        toolset, _server = _controller_toolset()
        provider = GatedProvider([_completed("closed"), _completed("on it")], hold=1)
        app, _journal = _host_app(InMemorySessionStore(), provider, toolset=toolset)
        await _run_trunk(app)
        await _fork(app)
        server = _controller_server(app)
        running = asyncio.create_task(_send(server, "turn-1"))
        await asyncio.wait_for(provider.holding.wait(), 30)
        same = await _send(server, "turn-1")
        other = await _send(server, "turn-2")
        keyless = await _send(server)
        provider.release.set()
        return await running, same, other, keyless

    ran, same, other, keyless = asyncio.run(scenario())
    assert ran.status_code == 200
    assert _code(same) == "resume_already_admitted"
    for answer in (other, keyless):
        assert _code(answer, 422) == "session_status_conflict"
        assert answer.json()["detail"]["message"] == "Invalid fork-controller request."


def test_a_key_never_marks_a_resume_that_continues_unfinished_work() -> None:
    async def scenario():
        toolset, _server = _controller_toolset()
        store = _FailingTerminalToolEventStore()
        provider = ScriptedProvider(
            [_completed("closed"), _calls(LOOKUP, {"query": "accruals"}), _completed("done")]
        )
        app, _journal = _host_app(store, provider, toolset=toolset)
        await _run_trunk(app)
        await _fork(app)
        server = _controller_server(app)
        await _send(server, "turn-1")
        pending = "pending_tool_round" in (await store.load_checkpoint(FORK) or {})
        epoch = (await store.load(FORK)).run_epoch
        keyed = await _send(server, "turn-2")
        kept = (await store.load(FORK)).run_epoch == epoch
        keyless = await _send(server)
        return pending, keyed, kept, keyless

    pending, keyed, kept, keyless = asyncio.run(scenario())
    assert pending
    assert _code(keyed) == "resume_continues_pending_work"
    assert kept
    assert keyless.status_code == 200


def test_a_key_outlives_pruned_events(tmp_path) -> None:
    class FailsOnce(ScriptedProvider):
        failing = False

        async def stream(self, request):
            if self.failing:
                raise RuntimeError("The provider is down.")
            async for event in super().stream(request):
                yield event

    async def scenario(store):
        toolset, _server = _controller_toolset()
        provider = FailsOnce([_completed("closed"), _completed("a second run")])
        app, _journal = _host_app(store, provider, toolset=toolset)
        await _run_trunk(app)
        await _fork(app)
        server = _controller_server(app)
        # No model step is committed, so no receipt keeps the session's events.
        provider.failing = True
        await _send(server, "turn-1")
        epoch = (await store.load(FORK)).run_epoch
        pruned = await store.prune_events(before=datetime.now(UTC) + timedelta(days=1))
        provider.failing = False
        again = await _send(server, "turn-1")
        return pruned, again, (await store.load(FORK)).run_epoch == epoch

    pruned, again, unmoved = _in_store(("sqlite", tmp_path, None), scenario)
    assert pruned > 0
    assert _code(again) == "resume_already_admitted"
    assert unmoved


def test_a_key_belongs_to_one_fork_not_to_its_name(session_store_case) -> None:
    async def scenario(store):
        toolset, _server = _controller_toolset()
        provider = ScriptedProvider([_completed(str(n)) for n in range(6)])
        app, _journal = _host_app(store, provider, toolset=toolset)
        await _run_trunk(app)
        await _fork(app)
        server = _controller_server(app)
        first = (await store.load(FORK)).instance_id
        ran = await _send(server, "turn-1")
        await store.delete_session(FORK)
        deleted = await _send(server, "turn-1")
        await _fork(app)
        stale = await _send(server, "turn-1", expected_session_instance_id=first)
        before = len(provider.requests)
        # The fork made again is another session; its first turn under the key runs once.
        remade = [await _send(server, "turn-1") for _ in range(2)]
        return ran, deleted, stale, before, remade, len(provider.requests)

    ran, deleted, stale, before, remade, after = _in_store(session_store_case, scenario)
    assert ran.status_code == 200
    assert deleted.status_code == 403
    assert _code(stale, 422) == "session_status_conflict"
    assert before == 2
    assert remade[0].status_code == 200
    assert _code(remade[1]) == "resume_already_admitted"
    assert after == 3


@pytest.mark.parametrize("guarded", [False, True])
def test_a_fork_replaced_after_the_lookup_is_not_resumed(
    session_store_case, monkeypatch, guarded: bool
) -> None:
    async def scenario(store):
        toolset, _server = _controller_toolset()
        provider = ScriptedProvider([_completed(str(n)) for n in range(4)])
        app, _journal = _host_app(store, provider, toolset=toolset)
        await _run_trunk(app)
        await _fork(app)
        server = _controller_server(app)
        resume = app.resume
        guard = (
            {"expected_session_instance_id": (await store.load(FORK)).instance_id}
            if guarded
            else {}
        )

        async def replaced(request):
            monkeypatch.setattr(app, "resume", resume)
            await store.delete_session(FORK)
            await _fork(app)
            async for event in resume(request):
                yield event

        monkeypatch.setattr(app, "resume", replaced)
        overtaken = await _send(server, "turn-1", **guard)
        before = len(provider.requests)
        answers = [await _send(server, "turn-1") for _ in range(2)]
        return overtaken, before, answers, len(provider.requests)

    overtaken, before, answers, after = _in_store(session_store_case, scenario)
    assert _code(overtaken, 422) == "session_status_conflict"
    assert before == 1
    assert answers[0].status_code == 200
    assert _code(answers[1]) == "resume_already_admitted"
    assert after == 2


_INTENTS = "prompt_anatomy_transition_intents"


async def _statuses(store, session_id: str = "trunk") -> list[str]:
    checkpoint = await store.load_checkpoint(session_id) or {}
    return [
        record["status"] for record in checkpoint.get(_INTENTS, {"records": {}})["records"].values()
    ]


def _new_prompt_fork(name: str):
    return _fork_request(name, system_prompt_policy="current_agent", copy_checkpoint=False)


def _prompt_app(store, *, answers: int = 4):
    toolset, _server = _controller_toolset()
    provider = ScriptedProvider([_completed(str(n)) for n in range(answers)])
    app, _journal = _host_app(
        store,
        provider,
        toolset=toolset,
        environment=Environment(EnvironmentSpec(name="body")),
    )
    return app


async def _host_goes_on(app) -> None:
    events = await _drain(
        app.resume(ResumeRequest(session_id="trunk", messages=[Message.text("user", "Next.")]))
    )
    assert events[-1].type is EventType.SESSION_COMPLETED


def test_a_fork_refused_at_the_limit_leaves_the_source_free(session_store_case) -> None:
    async def scenario(store):
        app = _prompt_app(store)
        await _run_trunk(app)
        _set_max_forks(app, 1)
        access = app.fork_controller_access(SUBJECT)
        results = await asyncio.gather(
            *(_drain(access.fork(_new_prompt_fork(name))) for name in ("one", "two")),
            return_exceptions=True,
        )
        refused = [result for result in results if isinstance(result, BaseException)]
        assert len(refused) == 1, results
        assert isinstance(refused[0], ForkRefused)
        assert refused[0].reason is ForkRefusalReason.MAX_FORKS_REACHED
        intents = (await store.load_checkpoint("trunk"))[_INTENTS]["records"]
        assert [record["status"] for record in intents.values()] == ["completed"]
        with pytest.raises(ForkRefused):
            await _drain(access.fork(_new_prompt_fork("three")))
        await _host_goes_on(app)

    _in_store(session_store_case, scenario)


def _expired() -> ExecutionDeadlineExceeded:
    return ExecutionDeadlineExceeded(ExecutionDeadline(), "private")


class _AnsweringStore(InMemorySessionStore):
    """Answers the next fork with ``error``, before or after the child is created."""

    invocation_lifecycle_command_version = 1
    error: BaseException | None = None
    commits = False

    async def create_profiled_fork(self, *args, **kwargs):
        error, self.error = self.error, None
        if error is None or self.commits:
            result = await super().create_profiled_fork(*args, **kwargs)
        if error is not None:
            raise error
        return result


@pytest.mark.parametrize(
    "error",
    [
        ValueError("Session identity was retired by closure."),
        SessionRunFenced("The source moved."),
        _expired(),
    ],
    ids=lambda error: type(error).__name__,
)
def test_every_refusal_of_a_fork_leaves_the_source_free(error) -> None:
    async def scenario() -> None:
        store = _AnsweringStore()
        app = _prompt_app(store)
        await _run_trunk(app)
        store.error = error
        with pytest.raises(type(error)):
            await _drain(app.fork_controller_access(SUBJECT).fork(_new_prompt_fork("one")))
        assert _INTENTS not in (await store.load_checkpoint("trunk") or {})
        await _host_goes_on(app)

    asyncio.run(scenario())


def test_an_unknown_failure_keeps_the_intent_until_the_request_is_sent_again() -> None:
    async def scenario() -> None:
        store = _AnsweringStore()
        app = _prompt_app(store)
        await _run_trunk(app)
        access = app.fork_controller_access(SUBJECT)
        store.error = ConnectionError("The answer was lost.")
        with pytest.raises(ConnectionError):
            await _drain(access.fork(_new_prompt_fork("one")))
        assert await _statuses(store) == ["prepared"]
        assert await _drain(access.fork(_new_prompt_fork("one")))
        await _host_goes_on(app)

        # A refusal that comes after the child was created is no refusal.
        store.commits = True
        store.error = ValueError("Raised after the commit.")
        assert await _drain(access.fork(_new_prompt_fork("two")))
        await _host_goes_on(app)

    asyncio.run(scenario())


def test_a_crash_before_the_withdrawal_is_cleaned_up_by_the_same_request(monkeypatch) -> None:
    from cayu.runtime import _session_fork

    async def scenario() -> None:
        store = _AnsweringStore()
        app = _prompt_app(store)
        await _run_trunk(app)
        _set_max_forks(app, 1)
        access = app.fork_controller_access(SUBJECT)
        await _drain(access.fork(_fork_request("first")))

        async def died(_self) -> None:
            raise SystemExit("The process died.")

        with monkeypatch.context() as patched:
            patched.setattr(_session_fork._UnusedForkIntent, "take_back", died)
            with pytest.raises(SystemExit):
                await _drain(access.fork(_new_prompt_fork("two")))
        assert await _statuses(store) == ["prepared"]
        with pytest.raises(ForkRefused):
            await _drain(access.fork(_new_prompt_fork("two")))
        await _host_goes_on(app)

    asyncio.run(scenario())


def test_a_fork_completes_after_an_identical_one_withdrew_their_intent() -> None:
    class Withdrawn(InMemorySessionStore):
        invocation_lifecycle_command_version = 1

        async def create_profiled_fork(self, *args, **kwargs):
            result = await super().create_profiled_fork(*args, **kwargs)

            def withdraw(_session, checkpoint):
                return {key: value for key, value in checkpoint.items() if key != _INTENTS}

            await self.publish_checkpoint_and_events(
                "trunk", checkpoint_transform=withdraw, events=[]
            )
            return result

    async def scenario() -> None:
        store = Withdrawn()
        app = _prompt_app(store)
        await _run_trunk(app)
        assert await _drain(app.fork_controller_access(SUBJECT).fork(_new_prompt_fork("one")))
        await _host_goes_on(app)

    asyncio.run(scenario())


_ROUTES: dict[str, dict[str, Any]] = {
    "/fork-controller/sources/{session_id}/snapshot": {},
    "/fork-controller/fork": {"json": _fork_request().model_dump(mode="json")},
    "/fork-controller/resume": {"json": _resume()},
    "/fork-controller/sessions": {},
    "/fork-controller/sessions/{session_id}": {},
    "/fork-controller/sessions/{session_id}/events": {},
    "/fork-controller/events/query": {"json": {}},
    "/fork-controller/supervision-events/query": {
        "json": {"start_at": "2026-01-01T00:00:00Z", "end_at": "2026-01-02T00:00:00Z"}
    },
}


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (ForkControllerDenied("private"), 403, None),
        (KeyError("private"), 403, None),
        (_max_forks_reached("private", 1), 409, "max_forks_reached"),
        (_expired(), 422, "execution_deadline_expired"),
        (
            ExecutionProfileAdoptionRejected.__new__(ExecutionProfileAdoptionRejected),
            409,
            "execution_profile_adoption_rejected",
        ),
        (ForkRequestConflict("private"), 409, "fork_request_conflict"),
        (SessionRunFenced("private"), 409, "session_run_fenced"),
        (SessionStatusConflict("private"), 422, "session_status_conflict"),
        (SessionApprovalCheckpointPending("private"), 409, "session_awaiting_settlement"),
        (SessionInputCheckpointPending("private"), 409, "session_awaiting_settlement"),
        (SessionWakeCheckpointPending("private"), 409, "session_awaiting_settlement"),
        (
            SessionToolEffectPending(tool_name="private", tool_call_id="private"),
            409,
            "session_awaiting_settlement",
        ),
        (SessionInterruptionCascadePending("private"), 409, "interruption_cascade_pending"),
        (ForkWorkspaceUnavailable("private"), 409, "fork_workspace_unavailable"),
        (ApplicationAdmissionsSealed("private"), 503, "shutting_down"),
        (RuntimeError("private"), None, None),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else None,
)
def test_every_route_answers_an_error_alike(monkeypatch, error, status, code) -> None:
    async def fails(*_args, **_kwargs):
        raise error

    async def streams(*_args, **_kwargs):
        raise error
        yield

    for name in (
        "snapshot_source",
        "sessions",
        "session",
        "_query_event_page",
        "_supervision_page_with_anchors",
    ):
        monkeypatch.setattr(ForkControllerAccess, name, fails)
    for name in ("fork", "resume"):
        monkeypatch.setattr(ForkControllerAccess, name, streams)

    async def scenario():
        app, _journal = _host_app(InMemorySessionStore(), ScriptedProvider([]))
        server = _controller_server(app)
        router = create_fork_controller_router(app, authenticate=fails)
        routes = {route.path: route for route in router.routes}
        # The enrollment is read from the registration, not from a session.
        assert routes.keys() - {"/fork-controller/enrollment"} == _ROUTES.keys()
        for path, options in _ROUTES.items():
            (method,) = routes[path].methods
            request = _http(server, method, path.format(session_id=FORK), **options)
            if status is None:
                with pytest.raises(RuntimeError, match="private"):
                    await request
                continue
            answer = await request
            assert answer.status_code == status, (path, answer.text)
            assert "private" not in answer.text
            if code is not None:
                assert answer.json()["detail"]["code"] == code, path

    asyncio.run(scenario())


def test_a_taken_destination_and_a_blank_key_are_refused() -> None:
    async def scenario():
        toolset, _server = _controller_toolset()
        app, _journal = _host_app(
            InMemorySessionStore(), ScriptedProvider([_completed("closed")]), toolset=toolset
        )
        await _run_trunk(app)
        await _fork(app)
        server = _controller_server(app)
        body = _fork_request(transcript_cursor=1, copy_checkpoint=False).model_dump(mode="json")
        taken = await _http(server, "POST", "/fork-controller/fork", json=body)
        return taken, await _send(server, "")

    taken, blank = asyncio.run(scenario())
    assert _code(taken) == "fork_request_conflict"
    assert taken.json()["detail"]["message"] == (
        "The fork destination exists with a different request."
    )
    assert blank.status_code == 422


def test_max_forks_counts_the_forks_that_exist(session_store_case) -> None:
    async def scenario(store):
        toolset, _server = _controller_toolset()
        provider = ScriptedProvider([_completed(str(n)) for n in range(4)])
        app, _journal = _host_app(store, provider, toolset=toolset)
        await _run_trunk(app)
        server = _controller_server(app)

        async def fork(name: str):
            body = _fork_request(name).model_dump(mode="json")
            return await _http(server, "POST", "/fork-controller/fork", json=body)

        unlimited = (await _http(server, "GET", "/fork-controller/enrollment")).json()
        assert (await fork("one")).status_code == 200
        _set_max_forks(app, 3)
        limited = (await _http(server, "GET", "/fork-controller/enrollment")).json()
        assert "max_forks" not in unlimited and limited["max_forks"] == 3
        # Two places are left, for four forks at once.
        names = ("two", "three", "four", "five")
        answers = dict(zip(names, await asyncio.gather(*map(fork, names)), strict=True))
        made = [name for name in names if answers[name].status_code == 200]
        refused = [name for name in names if name not in made]
        assert len(made) == 2
        assert [_code(answers[name]) for name in refused] == ["max_forks_reached"] * 2
        assert [await store.load(name) for name in refused] == [None, None]
        # The same request again is the same fork, at the limit too.
        assert (await fork("one")).status_code == 200
        # A lower limit keeps every fork and refuses new ones.
        _set_max_forks(app, 1)
        kept = await _http(
            server,
            "POST",
            "/fork-controller/resume",
            json={**_resume(), "session_id": made[0]},
        )
        assert kept.status_code == 200
        assert _code(await fork(refused[0])) == "max_forks_reached"
        # A deleted fork gives its place back.
        _set_max_forks(app, 3)
        await store.delete_session(made[1])
        assert (await fork(refused[0])).status_code == 200
        assert _code(await fork(refused[1])) == "max_forks_reached"
        # The host's own forks are not the controller's.
        from cayu.sessions import ForkSessionRequest

        await _drain(
            app.fork_session(ForkSessionRequest(source_session_id="trunk", session_id="hosts"))
        )

    _in_store(session_store_case, scenario)


def test_max_forks_is_validated_and_needs_a_store_that_counts() -> None:
    from cayu import AgentSpec, CayuApp
    from cayu.server.fork_controller import fork_controller_from_environment

    base: dict[str, Any] = {"name": CONTROLLER, "subjects": (SUBJECT,), "agents": (HOST_AGENT,)}
    assert ForkController(**base).max_forks is None
    for wrong_type in (True, 2.0, "2"):
        with pytest.raises(TypeError, match="max_forks must be a whole number"):
            ForkController(**base, max_forks=wrong_type)
    with pytest.raises(ValueError, match="max_forks must be a whole number of at least 1"):
        ForkController(**base, max_forks=0)

    environment = {
        "CAYU_FORK_CONTROLLER_NAME": CONTROLLER,
        "CAYU_FORK_CONTROLLER_AGENTS": HOST_AGENT,
        "CAYU_FORK_CONTROLLER_TOKEN_SHA256": "0" * 64,
    }
    for raw, expected in (("", None), ("7", 7)):
        configured = fork_controller_from_environment(
            {**environment, "CAYU_FORK_CONTROLLER_MAX_FORKS": raw}
        )
        assert configured is not None and configured.controller.max_forks == expected
    with pytest.raises(ValueError, match="CAYU_FORK_CONTROLLER_MAX_FORKS must be a whole number"):
        fork_controller_from_environment({**environment, "CAYU_FORK_CONTROLLER_MAX_FORKS": "0"})

    class UncountedStore(InMemorySessionStore):
        supports_controller_fork_limit = False

    app = CayuApp(session_store=UncountedStore(), enable_logging=False)
    app.register_agent(AgentSpec(name=HOST_AGENT, model="fake-model"))
    with pytest.raises(ValueError, match="max_forks needs a session store"):
        app.enroll_fork_controller(ForkController(**base, max_forks=1))
