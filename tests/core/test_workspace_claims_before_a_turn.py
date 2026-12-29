"""A turn that couldn't have its workspace doesn't begin, so what was open stays open."""

import asyncio
from functools import partial

import pytest
from pydantic import SecretStr
from tests.core import late_copy_back_support
from tests.core.late_copy_back_support import Worker
from tests.core.test_active_invocation_execution_profiles import RecordingAdoptionPolicy
from tests.core.test_ended_run_lets_go import PAUSED, Calls, decide, pause, stored
from tests.core.test_late_copy_back import _files
from tests.core.test_owed_files_before_next_turn import Source, _goes_on, _turn
from tests.core.test_owed_files_before_next_turn import _worker as _with_agents
from tests.core.test_provider_operation_offline_recovery import (
    _OfflineOperationProvider,
    _prepare_explicit_fallback_resolution,
)
from tests.core.test_recovery_owner_settlement import _External
from tests.core.test_recovery_owner_settlement import _Reconciler as _Found
from tests.core.test_shutdown_cut_runs import _shut_down_when
from tests.core.test_tool_effect_reconciliation_registration import _Reconciler as _NotFound
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.core.test_workspace_claims import _recover, _status
from tests.core.test_workspace_claims import place as place

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.approvals.tools import (
    ResolutionActor,
    ResolutionActorSource,
    ToolApprovalDecision,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import UserInputResponse
from cayu.environments import WorkspaceInUse
from cayu.providers import ModelStreamEvent, ProviderOperationStatus
from cayu.runtime._foreground_child_continuation import continue_foreground_parent
from cayu.runtime._session_drives import drive_session
from cayu.runtime.execution_profiles import ExecutionProfileAdoptionIntent
from cayu.runtime.provider_operations import ProviderOperationResolutionAction
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.session_metadata import ISOLATED_WORKSPACE_METADATA_KEY
from cayu.sessions import InMemorySessionStore, PendingActionQuery, SessionQuery
from cayu.sessions.idempotent_runs import run_once
from cayu.sessions.recovery import SessionOwesFiles
from cayu.sessions.requests import ResumeRequest
from cayu.tasks import DispatchRequest, DispatchStatus, InMemoryTaskStore, TaskStoreDispatcher
from cayu.tasks.dispatch import DispatchAlreadyStarted
from cayu.tasks.session_wakes import SessionWakeOutcome, deliver_session_wake
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool


@pytest.fixture(autouse=True)
def tasks(monkeypatch):
    monkeypatch.setattr(Worker, "tasks", InMemoryTaskStore())


def _worker(place, asks="approve", **options):
    """A session on ``source`` and ``target``, with agents that pause."""

    worker = _with_agents(lambda: place.worker("source", **options), asks)
    (worker.source / "source.txt").unlink(missing_ok=True)
    (worker.source / "kept.txt").write_text("kept")
    return worker


async def _refused(worker, call):
    before = await stored(worker)
    with pytest.raises(WorkspaceInUse) as refused:
        await call()
    assert await stored(worker) == before
    return refused.value


@pytest.mark.parametrize("asks", ["approve", "deny", "answer", "wake"])
def test_what_a_session_waits_for_stays_open_while_another_has_its_workspace(place, asks):
    async def scenario():
        worker = _worker(place, asks)
        await (_turn(worker, "sleeper") if asks == "wake" else pause(worker))
        assert await _status(worker) is SessionStatus.INTERRUPTED
        # Two seconds are more than the nap takes.
        await asyncio.sleep(2 if asks == "wake" else 0)
        async with place.other("model", source="other-source") as other:
            for _ in range(2):
                refused = await _refused(worker, lambda: _goes_on(worker, asks))
                assert refused.holder_session_id == other.session_id
            await other.finish()
        done = SessionWakeOutcome.CONTINUED if asks == "wake" else EventType.SESSION_COMPLETED
        assert await _goes_on(worker, asks) == done
        assert _files(worker).items() >= PAUSED.items()
        await worker.close()

    asyncio.run(scenario())


def test_a_lost_session_keeps_an_approval_waiting_until_it_is_recovered(place):
    async def scenario():
        worker = _worker(place)
        await pause(worker)
        async with place.other("model", source="other-source") as other:
            await other.kill()
        await _refused(worker, lambda: decide(worker, "approve"))
        await _recover(place, other.session_id)
        assert (await decide(worker, "approve"))[-1] is EventType.SESSION_COMPLETED
        await worker.close()

    asyncio.run(scenario())


def test_a_new_message_is_refused_before_its_turn_begins(place):
    async def scenario():
        worker = _worker(place)
        await worker.run()
        async with place.other("model", source="other-source") as other:
            await _refused(worker, worker.resume)
            await other.finish()
        assert (await worker.resume())[-1].type is EventType.SESSION_COMPLETED
        await worker.close()

    asyncio.run(scenario())


def test_a_queued_dispatch_waits_until_the_workspace_is_free(place, monkeypatch):
    recovered = []

    async def scenario():
        waits = _worker(place)
        dispatcher = TaskStoreDispatcher(Worker.tasks)
        recover = dispatcher._recover_stalled_session

        async def noted(*args, **kwargs):
            recovered.append(args)
            return await recover(*args, **kwargs)

        monkeypatch.setattr(dispatcher, "_recover_stalled_session", noted)
        await waits.run()

        async def send(worker):
            await dispatcher.submit(
                worker.app,
                DispatchRequest(
                    session_id=worker.session_id, messages=[Message.text("user", "go on")]
                ),
            )

        async def next_one():
            return await dispatcher.process_next(waits.app, worker_id="queue")

        async with place.other("model", source="other-source") as other:
            await send(waits)
            before = await stored(waits)
            handle = await next_one()
            assert handle.metadata["requeued"] and handle.status is DispatchStatus.SUBMITTED
            assert await stored(waits) == before
            assert recovered == []
            # It isn't claimed again as long as the other session has the workspace.
            assert await next_one() is None
            assert await stored(waits) == before
            await other.finish()
        assert (await next_one()).status is DispatchStatus.COMPLETED
        assert await _status(waits) is SessionStatus.COMPLETED
        await waits.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("sends", ["message", "dispatch"])
def test_a_turn_waits_until_the_files_of_a_lost_run_are_saved(place, monkeypatch, sends):
    """The lost run owes them, so it keeps the workspace, except from its own next turn."""

    source = Source(monkeypatch)

    async def scenario():
        waits = _worker(place)
        dispatcher = TaskStoreDispatcher(Worker.tasks)
        await waits.run()
        if sends == "dispatch":
            message = Message.text("user", "go on")
            await dispatcher.submit(
                waits.app, DispatchRequest(session_id=waits.session_id, messages=[message])
            )

        async def goes_on():
            if sends == "message":
                return (await waits.resume())[-1].type is EventType.SESSION_COMPLETED
            handle = await dispatcher.process_next(waits.app, worker_id="queue")
            return handle is not None and handle.status is DispatchStatus.COMPLETED

        async def still_waits():
            if sends == "message":
                assert (await _refused(waits, goes_on)).holder_session_id == lost.session_id
                return
            before = await stored(waits)
            assert not await goes_on()
            assert await stored(waits) == before

        async with place.other("model", source="other-source") as other:
            await other.kill()
        (place.root / "target" / "draft.txt").write_text("of the lost run")
        lost = place.worker(source="other-source", session_id=other.session_id)
        await still_waits()
        # Its recovery ends the run and can't save its files, whoever asks for it.
        source.away = True
        with pytest.raises(SessionOwesFiles):
            await lost.resume()
        await still_waits()
        source.away = False
        # Its own claim doesn't keep it from going on.
        assert (await lost.resume())[-1].type is EventType.SESSION_COMPLETED
        assert (place.root / "other-source" / "draft.txt").read_text() == "of the lost run"
        assert await goes_on()
        await lost.close()
        await waits.close()

    asyncio.run(scenario())


def test_a_stored_decision_is_carried_out_once_the_workspace_is_free(place):
    async def scenario():
        first = _worker(place)
        await pause(first)
        reached, answer = asyncio.Event(), asyncio.Event()
        append = first.store.append_events

        async def holds(session_id, events):
            if any(event.type is EventType.TOOL_CALL_STARTED for event in events):
                reached.set()
                await answer.wait()
                raise RuntimeError("The process is shutting down.")
            return await append(session_id, events)

        first.store.append_events = holds
        assert await _shut_down_when(
            first, lambda: drive_session(first.app, decide(first, "approve")), reached, answer
        )
        later = _worker(place, session_id=first.session_id)
        async with place.other("model", source="other-source") as other:
            before = await stored(later)
            assert "approval_resolution_request" in before[2]
            for _ in range(2):
                await later.app.finish_stored_approvals()
                assert await stored(later) == before
            await other.finish()
        await later.app.finish_stored_approvals()
        assert await _status(later) is SessionStatus.COMPLETED
        await _once_more_while_held(place, later, later.app.finish_stored_approvals)
        await later.close()

    asyncio.run(scenario())


def test_a_parent_waits_with_its_childs_answer_until_its_workspace_is_free(place):
    async def scenario():
        worker = _worker(place)
        app, store = worker.app, worker.store
        call = {"agent": "writer", "task": "work"}

        def respond(request):
            if any(message.role == "tool" for message in request.messages):
                return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
            return [
                ModelStreamEvent.tool_call(id="spawn", name="subagent", arguments=call),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]

        app.register_provider(Calls(response_factory=respond, name="spawns"))
        spec = SubagentSpec(agent_name="writer", environment_name="plain")
        app.register_agent(
            AgentSpec(name="parent", model="fake-model", provider_name="spawns"),
            tools=[
                SubagentTool(
                    app,
                    agents={"writer": spec},
                    execution_profile_identity=worker.identity,
                )
            ],
        )
        await _turn(worker, "parent")
        [child] = (
            await store.list_sessions(SessionQuery(parent_session_id=worker.session_id))
        ).sessions
        [waiting] = (
            await store.query_pending_actions(PendingActionQuery(session_id=child.id))
        ).actions
        async with place.other("model", source="other-source") as other:
            before = await stored(worker)
            assert before[0] is SessionStatus.INTERRUPTED
            stream = app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id=child.id,
                    approval_id=waiting.approval_id,
                    tool_round_id=waiting.round_id,
                    tool_call_id=waiting.tool_call_id,
                    decision=ToolApprovalDecision.DENY,
                )
            )
            async for _ in stream:
                pass
            assert await _status(worker, child.id) is SessionStatus.COMPLETED
            await app.recover_persisted_event_side_effects()
            assert await stored(worker) == before
            # Going on, it would take up the delivery, and it doesn't have the parent's agent.
            await other.kill()
        await _recover(place, other.session_id)
        await app.recover_persisted_event_side_effects()
        assert await _status(worker) is SessionStatus.COMPLETED

        async def not_again(_step):
            raise AssertionError("The parent has its answer.")

        end = (await store.summarize_outcome(child.id)).terminal_event.event
        assert await _once_more_while_held(
            place, worker, lambda: continue_foreground_parent(app, end, run=not_again)
        )
        await worker.close()

    asyncio.run(scenario())


async def _once_more_while_held(place, worker, send):
    """What ``send`` gives while another session has the workspace. It changes nothing."""

    async with place.other("model", source="other-source") as other:
        before = await stored(worker)
        given = await send()
        assert await stored(worker) == before
        await other.finish()
    return given


@pytest.mark.parametrize("asks", ["approve", "deny", "answer"])
def test_what_is_settled_is_answered_while_another_session_has_the_workspace(place, asks):
    async def scenario():
        worker = _worker(place, asks)
        await pause(worker)
        query = PendingActionQuery(session_id=worker.session_id)
        [waiting] = (await worker.store.query_pending_actions(query)).actions

        async def send():
            if asks == "answer":
                stream = worker.app.resolve_user_input(
                    UserInputResponse(
                        session_id=worker.session_id, input_id=waiting.input_id, answer="A"
                    )
                )
            else:
                stream = worker.app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id=worker.session_id,
                        approval_id=waiting.approval_id,
                        tool_round_id=waiting.round_id,
                        tool_call_id=waiting.tool_call_id,
                        decision=ToolApprovalDecision(asks),
                    )
                )
            return [event async for event in stream]

        assert (await send())[-1].type is EventType.SESSION_COMPLETED
        [closed] = await _once_more_while_held(place, worker, send)
        assert closed.type is EventType.SESSION_CHECKPOINTED
        await worker.close()

    asyncio.run(scenario())


def test_a_wake_that_was_delivered_says_so_while_another_session_has_the_workspace(place):
    async def scenario():
        worker = _worker(place, "wake")
        await _turn(worker, "sleeper")
        wake_id = (await stored(worker))[2]["pending_wake"]["continuation"]["input_id"]
        await asyncio.sleep(2)

        async def send():
            return await deliver_session_wake(
                worker.app, session_id=worker.session_id, wake_id=wake_id
            )

        assert await send() is SessionWakeOutcome.CONTINUED
        again = await _once_more_while_held(place, worker, send)
        assert again is SessionWakeOutcome.ALREADY_DELIVERED
        await worker.close()

    asyncio.run(scenario())


def test_work_that_ran_is_answered_while_another_session_has_the_workspace(place, monkeypatch):
    async def scenario():
        worker = _worker(place)
        app = worker.app

        async def runs():
            message = Message.text("user", "answer")
            request = RunRequest(
                agent_name="assistant", session_id=worker.session_id, messages=[message]
            )
            return await run_once(app, request)

        first = await runs()
        assert first.ok

        async def dispatches():
            request = DispatchRequest(
                dispatch_id="chosen",
                session_id=worker.session_id,
                messages=[Message.text("user", "go on")],
            )
            return [event async for event in app.dispatch_inline(request)]

        async with place.other("model", source="other-source") as other:
            before = await stored(worker)
            assert (await runs()).final_text == first.final_text
            assert await stored(worker) == before
            await _refused(worker, dispatches)
            await other.finish()
        assert (await dispatches())[-1].type is EventType.SESSION_COMPLETED

        async def again():
            with pytest.raises(DispatchAlreadyStarted) as started:
                await dispatches()
            return started.value.status

        assert await _once_more_while_held(place, worker, again) is DispatchStatus.COMPLETED

        # A worker that is lost before it settles its task leaves the dispatch to be run again.
        dispatcher = TaskStoreDispatcher(Worker.tasks)
        dispatch, envelopes = app._dispatch_queued, []

        def noted(envelope):
            envelopes.append(envelope)
            return dispatch(envelope)

        async def lost(*_args, **_kwargs):
            pass

        monkeypatch.setattr(app, "_dispatch_queued", noted)
        monkeypatch.setattr(app, "_acknowledge_queued_dispatch", lost)
        await dispatcher.submit(
            app,
            DispatchRequest(session_id=worker.session_id, messages=[Message.text("user", "more")]),
        )
        assert (await dispatcher.process_next(app, worker_id="queue")).status is (
            DispatchStatus.COMPLETED
        )

        async def queued():
            return [event.type async for event in dispatch(envelopes[0])]

        assert await _once_more_while_held(place, worker, queued) == [EventType.SESSION_COMPLETED]
        await worker.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("approval", [False, True], ids=["ordinary", "approval"])
@pytest.mark.parametrize("outcome", ["not_found", "completed"])
def test_a_lookup_that_was_made_is_answered_while_another_session_has_the_workspace(
    place, outcome, approval
):
    async def scenario():
        worker = _worker(place)
        app, store, session_id = worker.app, worker.store, worker.session_id
        keys = PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr("A" * 43)})
        app._public_authority_alias_codec = PublicAuthorityAliasCodec(keys)

        def respond(request):
            if any(message.role == "tool" for message in request.messages):
                return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
            return [
                ModelStreamEvent.tool_call(id="sent", name="record", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]

        app.register_provider(Calls(response_factory=respond, name="sends"))
        app.register_agent(
            AgentSpec(name="sender", model="fake-model", provider_name="sends"),
            tools=[_External()],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["record"]) if approval else None,
            tool_effect_reconcilers={
                "record": ToolEffectReconciliationRegistration(
                    reconciler=_NotFound() if outcome == "not_found" else _Found(),
                    spec=_spec(supports_lookup=True),
                )
            },
        )
        await _turn(worker, "sender")
        if approval:
            await decide(worker, "approve")
        [started] = [
            event
            for event in await store.load_events(session_id)
            if event.type is EventType.TOOL_CALL_STARTED
        ]

        async def new():
            target = await app.inspect_tool_effect(
                session_id,
                tool_round_id=started.payload["tool_round_id"],
                tool_call_id=started.payload["tool_call_id"],
            )
            return ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)

        request = await new()

        async def send():
            return [event async for event in app.reconcile_tool_effect(request)]

        async with place.other("model", source="other-source") as other:
            await _refused(worker, send)
            await other.finish()
        first = await send()
        ended = outcome == "completed"
        assert first[-1].type is (
            EventType.SESSION_COMPLETED if ended else EventType.SESSION_INTERRUPTED
        )
        [again] = await _once_more_while_held(place, worker, send)
        assert again.id in {event.id for event in first}
        if not ended:
            request = await new()
            async with place.other("model", source="other-source") as other:
                await _refused(worker, send)
                await other.finish()
        await worker.close()

    asyncio.run(scenario())


def test_a_resume_that_already_ran_is_answered_while_another_session_has_the_workspace(
    place, monkeypatch
):
    with_policy = partial(CayuApp, execution_profile_policy=RecordingAdoptionPolicy())
    monkeypatch.setattr(late_copy_back_support, "CayuApp", with_policy)

    async def scenario():
        worker = _worker(place)
        await worker.run()

        def adopts(key):
            return ResumeRequest(
                session_id=worker.session_id,
                messages=[Message.text("user", "go on")],
                max_steps=3,
                profile_adoption=ExecutionProfileAdoptionIntent(
                    idempotency_key=key,
                    reason="Fewer steps.",
                    requested_by=ResolutionActor(
                        subject="operator", source=ResolutionActorSource.REQUEST
                    ),
                ),
            )

        async def send(key):
            return [event async for event in worker.app.resume(adopts(key))]

        first = await send("one")
        assert first[-1].type is EventType.SESSION_COMPLETED
        async with place.other("model", source="other-source") as other:
            before = await stored(worker)
            [again] = await send("one")
            assert again.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
            assert again.id in {event.id for event in first}
            assert await stored(worker) == before
            # A new one would begin a turn.
            await _refused(worker, lambda: send("two"))
            await other.finish()
        await worker.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("action", list(ProviderOperationResolutionAction))
def test_only_a_provider_resolution_that_goes_on_needs_the_workspace(monkeypatch, action):
    async def scenario():
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        app, request = await _prepare_explicit_fallback_resolution(
            store, session_id="offline", provider=provider
        )
        request = request.model_copy(update={"action": action})

        held = True

        async def in_use(session, environment):
            if held:
                raise WorkspaceInUse("source", "source", "other")

        claims = app._environment_lifecycle.workspace_claims
        monkeypatch.setattr(claims, "require_free", in_use)
        before = await store.load("offline"), await store.load_checkpoint("offline")
        if action is ProviderOperationResolutionAction.FAIL:
            async for _ in app.resolve_provider_operation(request):
                pass
            assert (await store.load("offline")).status is SessionStatus.FAILED
            return
        with pytest.raises(WorkspaceInUse):
            async for _ in app.resolve_provider_operation(request):
                pass
        assert before == (await store.load("offline"), await store.load_checkpoint("offline"))
        assert provider.adapter.start_calls == 0
        held = False
        first = [event async for event in app.resolve_provider_operation(request)]
        held, before = True, await store.load_checkpoint("offline")
        [again] = [event async for event in app.resolve_provider_operation(request)]
        assert again.id == first[0].id
        assert before == await store.load_checkpoint("offline")

    asyncio.run(scenario())


@pytest.mark.parametrize("branch_of", ["sync", "elsewhere"])
def test_a_fork_has_a_branch_only_in_its_own_environment(place, branch_of):
    async def scenario():
        worker = _worker(place)
        await worker.run()
        mark = {"fork_session_id": "fork", "branch_id": "branch", "environment_name": branch_of}
        session = (await worker.store.load(worker.session_id)).model_copy(
            update={"metadata": {ISOLATED_WORKSPACE_METADATA_KEY: mark}}
        )
        async with place.other("model", source="other-source") as other:
            asks = worker.app._session_recovery._require_free_workspace(session)
            if branch_of == "sync":
                await asks
            else:
                with pytest.raises(WorkspaceInUse):
                    await asks
            await other.finish()
        await worker.close()

    asyncio.run(scenario())
