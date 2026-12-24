"""A failed original interaction settles its standing task even after a restart."""

import asyncio
from functools import partial
from unittest.mock import patch

import pytest
from tests.core.test_answered_delivery import _Owner
from tests.core.test_standing import _app, _Clock, _scope, _stores, _text, _tool_call, _work_once
from tests.core.test_standing_answered_queue import _Script
from tests.core.test_standing_deployment import _Tool

from cayu import EventType, Message, ResumeRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.approvals.user_input import UserInputResponse
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.bindings import SyncBinding
from cayu.runtime._first_delivery import (
    _deliver_first_text_run,
    _FirstDeliveryPin,
    _FirstDeliveryProbeStatus,
    _probe_first_text_delivery,
)
from cayu.sessions import SessionStatus, _invocation_lifecycle
from cayu.standing import StandingEventStatus, register_standing_agent
from cayu.tasks import TaskStatus, run_task_worker
from cayu.tools import UserInputTool
from cayu.workspaces.local import LocalWorkspace


def _fail(request):
    raise ValueError("private provider detail")


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("settled", [False, True], ids=["first", "settled"])
@pytest.mark.parametrize("answered", [False, True], ids=["direct", "answered"])
def test_terminal_failure(backend, settled, answered, tmp_path):
    async def scenario():
        clock = _Clock()
        sessions, tasks, steps = _stores(backend, tmp_path, clock)
        outcomes, calls = [], []

        def respond(request):
            calls.append(request)
            if settled and len(calls) == 1:
                return _text("seeded")
            if answered and len(calls) == 1 + settled:
                return _tool_call("ask_user", {"question": "Which?"}, "ask")
            if len(calls) == 1 + settled + answered:
                _fail(request)
            return _text("done")

        async with _app(
            sessions, tasks, steps, _Script(response_factory=respond), tools=[UserInputTool()]
        ) as app:
            agent = register_standing_agent(
                app, "triage", scope=_scope(), defer_seconds=30, on_outcome=outcomes.append
            )
            sid = agent.session_id("thread")

            async def work():
                assert (
                    await run_task_worker(
                        app,
                        tasks,
                        agent.handler,
                        worker_id="worker",
                        query=agent.query,
                        max_tasks=1,
                    )
                    == 1
                )

            async def send(event, thread="thread"):
                task = await agent.enqueue(app, thread_key=thread, event_id=event, text=event)
                await work()
                assert outcomes[-1].event_id == event
                return await tasks.load_task(task.id)

            if settled:
                assert (await send("seed")).status is TaskStatus.COMPLETED
            row = await send("original")
            if answered:
                admitted = outcomes[-1]
                assert admitted.status is StandingEventStatus.ADMITTED
                assert row.status is TaskStatus.PENDING
                (action,) = (await sessions.query_pending_actions_for_sessions([sid])).actions
                async for _ in app.resolve_user_input(
                    UserInputResponse(session_id=sid, input_id=action.input_id, answer="blue")
                ):
                    pass
                clock.now = row.available_at
                with patch.object(sessions, "load_runtime_publication_receipt", return_value=None):
                    await work()
                assert outcomes[-1].status is StandingEventStatus.ADMITTED
                retry = await tasks.load_task(row.id)
                assert retry.status is TaskStatus.PENDING
                clock.now = retry.available_at
                await work()
                row = await tasks.load_task(row.id)
                assert not outcomes[-1].elected
                assert outcomes[-1].interaction_id == admitted.interaction_id

            failure = outcomes[-1]
            assert failure.status is StandingEventStatus.FAILED
            assert failure.reason == "interaction_failed"
            assert failure.interaction_id and failure.completion_event_id is None
            assert failure.session_instance_id == (await sessions.load(sid)).instance_id
            assert failure.admitted_run_epoch == (3 if settled else 1)
            assert failure.released_run_epoch == failure.admitted_run_epoch + 1 + 2 * answered
            assert row.status is TaskStatus.FAILED and row.error == failure.to_result_dict()
            assert "private provider detail" not in str(row.error)
            clock.advance(60)
            assert await tasks.claim_task("peer", query=agent.query) is None
            later = await send("later")
            assert later.status is TaskStatus.PENDING and not await steps.list_steps(later.id)
            assert outcomes[-1].reason == "elected_event_failed"
            assert (await send("unrelated", "other")).status is TaskStatus.COMPLETED
            assert len(calls) == 2 + settled + answered

    asyncio.run(scenario())


@pytest.mark.parametrize(("backend", "settled"), [("memory", False), ("sqlite", True)])
def test_failed_copy_back_waits_for_its_release(tmp_path, backend, settled):
    async def scenario():
        source, target = tmp_path / "source", tmp_path / "target"
        source.mkdir()
        target.mkdir()
        clock = _Clock()
        sessions, tasks, steps = _stores(backend, tmp_path, clock)
        tool = _Tool("record")
        outcomes, calls = [], []

        def respond(request):
            calls.append(request)
            if len(calls) == 1:
                if settled:
                    return _text("seed")
                return _tool_call("record", {"value": "go"}, "call")
            if len(calls) == 2:
                (target / "result").write_bytes(b"too large")
            return _text("done")

        async with _app(
            sessions, tasks, steps, _Script(response_factory=respond), tools=[tool]
        ) as app:
            app.register_environment(
                Environment(
                    EnvironmentSpec(name="local"),
                    workspace=LocalWorkspace(source, workspace_id="source"),
                    binding=SyncBinding(
                        target_workspace=LocalWorkspace(target, workspace_id="target"),
                        max_file_bytes=len(b"fixed"),
                    ),
                ),
                default=True,
            )
            agent = register_standing_agent(
                app, "triage", scope=_scope(), defer_seconds=30, on_outcome=outcomes.append
            )
            sid = agent.session_id("thread")
            if settled:
                await agent.enqueue(app, thread_key="thread", event_id="seed", text="seed")
                await _work_once(app, tasks, agent, "worker")
                assert outcomes[-1].status is StandingEventStatus.COMPLETED
            job = await agent.enqueue(app, thread_key="thread", event_id="save", text="save")

            async def pending():
                await _work_once(app, tasks, agent, "worker")
                row = await tasks.load_task(job.id)
                assert row.status is TaskStatus.PENDING
                assert outcomes[-1].status is StandingEventStatus.ADMITTED
                clock.now = row.available_at

            await pending()
            original = outcomes[-1]
            (target / "result").write_bytes(b"fixed")
            await pending()
            failed = await sessions.load(sid)
            assert failed.status is SessionStatus.FAILED
            assert failed.run_epoch == original.admitted_run_epoch
            assert not (source / "result").exists()
            assert await app.drain_environment_cleanups()
            assert (source / "result").read_bytes() == b"fixed"
            released = await sessions.load(sid)
            assert released.status is SessionStatus.FAILED
            assert released.run_epoch == failed.run_epoch + 1
            if settled:
                async for _ in app.resume(
                    ResumeRequest(session_id=sid, messages=[Message.text("user", "later")])
                ):
                    pass
                assert (await sessions.load(sid)).status is SessionStatus.COMPLETED
            events = await sessions.load_events(sid)
            load = sessions._load_historical_interaction_settlement_record
            reads = 0

            async def missing(session_id, event_id, *, terminal=False):
                nonlocal reads
                if terminal:
                    reads += 1
                    if reads == 2:
                        return None
                return await load(session_id, event_id, terminal=terminal)

            with patch.object(sessions, "_load_historical_interaction_settlement_record", missing):
                await pending()
            await _work_once(app, tasks, agent, "worker")
            failure = outcomes[-1]
            assert failure.status is StandingEventStatus.FAILED and not failure.elected
            assert failure.released_run_epoch == released.run_epoch
            assert (
                failure.interaction_id == original.interaction_id
                and not failure.completion_event_id
            )
            row = await tasks.load_task(job.id)
            assert row.status is TaskStatus.FAILED and row.error == failure.to_result_dict()
            assert reads == 2 and await sessions.load_events(sid) == events
            assert len(calls) == 2 + settled and len(tool.calls) == (0 if settled else 1)

    asyncio.run(scenario())


def test_replay_failed_acknowledgement_after_later_success(tmp_path):
    async def scenario():
        sessions, tasks, steps = _stores("memory", tmp_path, _Clock())
        outcomes, calls = [], []

        def respond(request):
            calls.append(request)
            if len(calls) == 1:
                _fail(request)
            return _text("later success")

        async with _app(sessions, tasks, steps, _Script(response_factory=respond)) as app:
            agent = register_standing_agent(
                app, "triage", scope=_scope(), defer_seconds=30, on_outcome=outcomes.append
            )
            job = await agent.enqueue(app, thread_key="thread", event_id="original", text="begin")
            claim = await tasks.claim_task("worker", query=agent.query)
            with (
                patch("cayu.standing.fail_managed_task", side_effect=TimeoutError),
                pytest.raises(TimeoutError),
            ):
                await agent.handler(app, claim, "worker")
            first = outcomes[-1]
            assert first.status is StandingEventStatus.FAILED and first.elected
            await tasks.release_task(job.id, "worker", claim_generation=claim.claim_generation)
            async for _ in app.resume(
                ResumeRequest(session_id=first.session_id, messages=[Message.text("user", "next")])
            ):
                pass
            assert (await sessions.load(first.session_id)).status is SessionStatus.COMPLETED
            replay = await tasks.claim_task("peer", query=agent.query)
            await agent.handler(app, replay, "peer")
            assert (await tasks.load_task(job.id)).status is TaskStatus.FAILED
            assert outcomes[-1].to_result_dict() == {**first.to_result_dict(), "elected": False}
            assert len(calls) == 2

    asyncio.run(scenario())


def test_failed_session_requires_matching_retained_evidence(tmp_path):
    async def scenario():
        sessions, tasks, steps = _stores("memory", tmp_path, _Clock())
        pin = _FirstDeliveryPin("sample", "triage", "begin")
        owner = _Owner()
        async with _app(sessions, tasks, steps, _Script(response_factory=_fail)) as app:
            await _deliver_first_text_run(app, owner, pin=pin)
            assert (await sessions.load(pin.session_id)).status is SessionStatus.FAILED

            async def probe():
                return await _probe_first_text_delivery(app, pin=pin, preparation=owner.preparation)

            async def uncertain():
                result = await probe()
                assert result.status is _FirstDeliveryProbeStatus.ADMITTED
                assert result.terminal is None

            baseline = await probe()
            assert baseline.terminal and baseline.completion is None
            load = sessions._load_historical_interaction_settlement_receipt

            async def changed(update, *args, **kwargs):
                receipt = await load(*args, **kwargs)
                return receipt.model_copy(update=update)

            for update in (
                {"recovery_claim_id": "recovery"},
                {"invocation_session_instance_id": "different"},
                {"status_changed": False},
                {"checkpoint_mutation": None},
                {"event": None},
            ):
                with patch.object(
                    sessions,
                    "_load_historical_interaction_settlement_receipt",
                    partial(changed, update),
                ):
                    await uncertain()

            query = sessions.query_events

            async def missing_publication(request):
                return [] if request.event_id else await query(request)

            async def conflicting(request):
                rows = await query(request)
                if request.interaction_id:
                    (row,) = rows
                    other = row.event.model_copy(update={"type": EventType.INTERACTION_COMPLETED})
                    return [row, row.model_copy(update={"event": other})]
                return rows

            async def paused(request):
                # A pause can coexist with FAILED session status.
                rows = await query(request)
                if request.interaction_id:
                    (row,) = rows
                    event = row.event.model_copy(update={"type": EventType.INTERACTION_PAUSED})
                    return [row.model_copy(update={"event": event})]
                return rows

            reads = 0

            async def pruned_on_recheck(request):
                nonlocal reads
                if request.event_id:
                    reads += 1
                    if reads == 2:
                        return []
                return await query(request)

            for variant in (missing_publication, conflicting, paused, pruned_on_recheck):
                with patch.object(sessions, "query_events", variant):
                    await uncertain()

            lookup = _invocation_lifecycle._invocation_lifecycle_receipt_from_checkpoint

            def missing_release(checkpoint, *, command_identity):
                if command_identity.startswith("release:"):
                    return None
                return lookup(checkpoint, command_identity=command_identity)

            with patch.object(
                _invocation_lifecycle,
                "_invocation_lifecycle_receipt_from_checkpoint",
                missing_release,
            ):
                await uncertain()

            resolved = await app._resolve_public_session_authority(pin.session_id)
            with (
                patch.object(
                    app,
                    "_resolve_public_session_authority",
                    side_effect=[resolved, ResourceAccessDenied()],
                ),
                pytest.raises(ResourceAccessDenied),
            ):
                await probe()

    asyncio.run(scenario())
