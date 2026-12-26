"""Host planning uses native retained intent without inventing launch authority."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from tests.core.test_participant_identity import app as make_app
from tests.core.test_participant_identity import stores as stores
from tests.core.test_request_planning_public import complete_plan, scenario

from cayu.collaboration import _planning_coordinator as planning_coordinator
from cayu.collaboration import _planning_store as planning_store
from cayu.collaboration._contracts import CollaborationConflict, ExactMatch, ExactNotFound
from cayu.collaboration._host import CollaborationHost, _HostRegistration, _PlanningRule
from cayu.collaboration._host_ownership import HostOwnershipLimits
from cayu.collaboration._planning_store import retain_plan_in_transaction
from cayu.collaboration._preparation_progress import PreparationProgress, PreparationReadFailure
from cayu.collaboration.participants import CollaborationCapacityExceeded
from cayu.collaboration.requests import RequestTooLarge

pytestmark = pytest.mark.anyio


async def drive_host_plan(application, command, context):
    """Exercise the same host entrance for inert decisions and native FRESH."""
    registration = _HostRegistration(
        limits=HostOwnershipLimits(1, 1, 2, 256 * 1024),
        producer_sources=(),
        producer_rules=(),
        planning_rules=(_PlanningRule(command, context),),
        observation_timeout_s=60,
        shutdown_timeout_s=60,
    )
    async with CollaborationHost(application, registration) as host, asyncio.timeout(180):
        while True:
            state = await host.service_once()
            for outcome in host._owned.inspect().completed:
                if outcome.error is not None:
                    raise outcome.error
            assert state.source_failures == 0, host._source_errors
            found = await application.lookup_collaboration_plan(command, context=context)
            if (
                isinstance(found, ExactMatch)
                and found.receipt.state in ("admitted", "declined", "deferred")
                and not found.receipt.pending_stages
            ):
                return found.receipt


@pytest.mark.parametrize("competing", [False, True])
async def test_host_retains_exact_plan_without_model_dispatch(stores, monkeypatch, competing):
    application, resolver, command, _, provider = await scenario(stores(), "decline")
    monkeypatch.setattr(application._request_coordinator._owners, "observation_timeout", 60)
    context = resolver.recipient.context
    assert isinstance(
        await application.lookup_collaboration_plan(command, context=context), ExactNotFound
    )
    if competing:
        other = make_app(
            stores(),
            application._participant_coordinator._registration,
            collaboration_requests=application._request_coordinator._registration,
        )
        await other.initialize_collaboration()
        monkeypatch.setattr(other._request_coordinator._owners, "observation_timeout", 60)
        retained, second = await asyncio.gather(
            drive_host_plan(application, command, context),
            drive_host_plan(other, command, context),
        )
        assert second == retained
    else:
        retained = await drive_host_plan(application, command, context)
    assert retained.state == "declined"
    assert not provider.requests
    # A new host observes the same terminal decision without evaluating policy
    # again or inventing a successor generation.
    assert await drive_host_plan(application, command, context) == retained
    assert not provider.requests


async def test_planning_observer_cancel_and_close_retain_committed_work(stores, monkeypatch):
    from cayu.collaboration import _host

    store = stores()
    application, resolver, command, _, provider = await scenario(store, "decline")
    owners = application._request_coordinator._owners
    monkeypatch.setattr(owners, "observation_timeout", 1.0)
    entered, release = asyncio.Event(), asyncio.Event()
    original = store._transaction
    blocked = False
    reads = []
    lookup = _host.lookup_host_plan

    async def observed_lookup(*args, **kwargs):
        reads.append(True)
        return await lookup(*args, **kwargs)

    monkeypatch.setattr(_host, "lookup_host_plan", observed_lookup)

    @asynccontextmanager
    async def after_commit(scope, *, write):
        nonlocal blocked
        async with original(scope, write=write) as tx:
            yield tx
        if write and not blocked:
            blocked = True
            entered.set()
            await release.wait()

    monkeypatch.setattr(store, "_transaction", after_commit)
    host = CollaborationHost(
        application,
        _HostRegistration(
            limits=HostOwnershipLimits(1, 1, 2, 256 * 1024),
            producer_sources=(),
            producer_rules=(),
            planning_rules=(_PlanningRule(command, resolver.recipient.context),),
            observation_timeout_s=60,
            shutdown_timeout_s=0.01,
        ),
    )
    observer = asyncio.create_task(host.run())
    try:
        await asyncio.wait_for(entered.wait(), 30)
        observer.cancel()
        assert observer.cancelling() == 1
        with pytest.raises(asyncio.CancelledError):
            await observer
        assert observer.cancelled()
        occupied_reads = len(reads)
        for _ in range(8):
            occupied = await host.service_once()
            assert occupied.uncertain == 1 and occupied.failed == 0
        assert len(reads) == occupied_reads
        # Let the ordinary native client observation bound expire while the
        # committed mutation still owns its acknowledgement. The host must keep
        # awaiting that operation, not convert the client timeout into failure.
        await asyncio.sleep(1.25)
        state = await host.aclose()
        assert state.uncertain == 1 and state.failed == 0
        assert not provider.requests
    finally:
        release.set()
        async with asyncio.timeout(20):
            while (await host.aclose()).pending:
                await asyncio.sleep(0.01)
        if not observer.done():
            await observer
    monkeypatch.setattr(owners, "observation_timeout", 60)
    found = await application.lookup_collaboration_plan(command, context=resolver.recipient.context)
    assert isinstance(found, ExactMatch) and found.receipt.state == "declined"
    assert not provider.requests


async def test_planning_lost_ack_drains_after_exact_readback_recovers(stores, monkeypatch):
    from cayu.collaboration import _host_planning
    from cayu.collaboration._contracts import ExactUnavailable

    application, resolver, command, _, provider = await scenario(stores(), "decline")
    context = resolver.recipient.context
    primary = ExceptionGroup("planning acknowledgement lost", [RuntimeError("lost ack")])
    unavailable = False
    dispatches = []
    service = _host_planning.service_application_plan
    lookup = _host_planning.lookup_host_plan

    async def committed_then_failed(*args, **kwargs):
        nonlocal unavailable
        record = await service(*args, **kwargs)
        dispatches.append(record)
        unavailable = True
        raise primary

    async def temporarily_unavailable(*args, **kwargs):
        if unavailable:
            return ExactUnavailable()
        return await lookup(*args, **kwargs)

    monkeypatch.setattr(_host_planning, "service_application_plan", committed_then_failed)
    monkeypatch.setattr(_host_planning, "lookup_host_plan", temporarily_unavailable)
    host = CollaborationHost(
        application,
        _HostRegistration(
            limits=HostOwnershipLimits(1, 1, 2, 256 * 1024),
            producer_sources=(),
            producer_rules=(),
            planning_rules=(_PlanningRule(command, context),),
            observation_timeout_s=30,
            shutdown_timeout_s=0.01,
        ),
    )
    failures = []
    try:
        async with asyncio.timeout(120):
            while not host.inspect().failed:
                await host.service_once()
        assert len(dispatches) == 1
        assert (await host.aclose()).pending
        assert host.inspect().failed == 1
        # A separate public read proves the native decision committed. The
        # original host still cannot discharge its slot from unavailable evidence.
        found = await application.lookup_collaboration_plan(command, context=context)
        assert isinstance(found, ExactMatch) and found.receipt.state == "declined"
    finally:
        unavailable = False
        async with asyncio.timeout(120):
            while True:
                try:
                    if not (await host.aclose()).pending:
                        break
                except ExceptionGroup as error:
                    failures.append(error)
                await asyncio.sleep(0.01)
    assert failures == [primary]
    assert len(dispatches) == 1
    assert not provider.requests
    assert host.inspect().failed == 0


def one_slot_host(application, context, *commands):
    return CollaborationHost(
        application,
        _HostRegistration(
            limits=HostOwnershipLimits(1, 1, 2, 256 * 1024),
            producer_sources=(),
            producer_rules=(),
            planning_rules=tuple(_PlanningRule(command, context) for command in commands),
            observation_timeout_s=60,
            shutdown_timeout_s=0.05,
        ),
    )


async def settled_failures(host, done):
    """Service passes until ``done``; the errors that settled turns reported."""
    errors = []
    async with asyncio.timeout(120):
        while not await done(errors):
            try:
                await host.service_once()
            except Exception as error:
                errors.extend(error.exceptions if isinstance(error, ExceptionGroup) else (error,))
            await asyncio.sleep(0.01)
    return errors


async def close_host(host):
    async with asyncio.timeout(60):
        while True:
            try:
                if not (await host.aclose()).pending:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("refusal", ["size", "conflict", "stale", "capacity"])
async def test_a_plan_refused_before_retention_frees_its_slot(stores, monkeypatch, refusal):
    application, resolver, command, *_ = await scenario(stores(), "decline", ttl_ms=600_000)
    monkeypatch.setattr(application._request_coordinator._owners, "observation_timeout", 60)
    context = resolver.recipient.context
    initial = await application.initialize_collaboration()
    changes, error = {
        "size": (
            {"limits": command.limits.model_copy(update={"max_record_bytes": 3000})},
            RequestTooLarge,
        ),
        "conflict": ({"policy_sha256": "0" * 64}, CollaborationConflict),
        "stale": ({"expected_revision": 2}, CollaborationConflict),
        "capacity": ({}, CollaborationCapacityExceeded),
    }[refusal]
    refused = command.model_copy(
        update={
            "operation": initial.operation("refused-plan"),
            "admission_operation": initial.operation("refused-plan-admission"),
            **changes,
        }
    )
    if refusal == "capacity":
        require, failures = planning_store.require_capacity, [error("No room is left.")]

        def full_once(anchor, *, ordinary):
            if failures:
                raise failures.pop()
            require(anchor, ordinary=ordinary)

        monkeypatch.setattr(planning_store, "require_capacity", full_once)

    host = one_slot_host(application, context, refused, command)

    async def served(errors):
        found = await application.lookup_collaboration_plan(command, context=context)
        return errors and isinstance(found, ExactMatch) and found.receipt.state == "declined"

    try:
        errors = await settled_failures(host, served)
        assert any(type(found) is error for found in errors), errors
        assert host.inspect().failed == 0
    finally:
        await close_host(host)


@pytest.mark.parametrize("lost", ["decision", "commit"])
async def test_a_failure_after_retention_keeps_its_slot(stores, monkeypatch, lost):
    store = stores()
    application, resolver, command, *_ = await scenario(store, "decline", ttl_ms=600_000)
    monkeypatch.setattr(application._request_coordinator._owners, "observation_timeout", 60)
    context = resolver.recipient.context
    host = one_slot_host(application, context, command)

    async def failed(errors):
        return host.inspect().failed == 1

    try:
        with monkeypatch.context() as failing:
            if lost == "decision":

                async def refuse(*args, **kwargs):
                    raise CollaborationConflict("Planning decision is refused.")

                failing.setattr(planning_coordinator, "retain_decision_in_transaction", refuse)
            else:
                transaction, retain = store._transaction, retain_plan_in_transaction
                retained = False

                async def tracked(*args, **kwargs):
                    nonlocal retained
                    record = await retain(*args, **kwargs)
                    retained = True
                    return record

                @asynccontextmanager
                async def unacknowledged(scope, *, write):
                    nonlocal retained
                    async with transaction(scope, write=write) as tx:
                        yield tx
                    if retained:
                        retained = False
                        raise RuntimeError("The commit has no acknowledgement.")

                failing.setattr(planning_coordinator, "retain_plan_in_transaction", tracked)
                failing.setattr(store, "_transaction", unacknowledged)
            await settled_failures(host, failed)
            assert (await host.aclose()).pending
            assert host.inspect().failed == 1
        found = await application.lookup_collaboration_plan(command, context=context)
        assert isinstance(found, ExactMatch) and found.receipt.state == "evaluating"
    finally:
        # Its exact plan, once settled by another caller, is what frees the slot.
        await complete_plan(application, command, context)
        await close_host(host)
    assert host.inspect().failed == 0


async def test_only_an_error_that_rolled_back_proves_that_nothing_was_stored():
    @asynccontextmanager
    async def transaction(*, commit=None, rollback=None):
        try:
            yield
        except Exception as error:
            if rollback is not None:
                raise ExceptionGroup("rollback failed", [error, rollback]) from None
            raise
        if commit is not None:
            raise commit

    async def outcome(progress, body=None, **failures):
        try:
            async with progress.refusable(transaction(**failures)):
                if body is not None:
                    raise body
        except Exception as error:
            return progress.read_failure(error)

    refusal, lost = ValueError("refused"), RuntimeError("lost")
    assert await outcome(PreparationProgress(), refusal) == PreparationReadFailure(refusal)
    assert await outcome(PreparationProgress(), refusal, rollback=lost) is None
    assert await outcome(PreparationProgress(), commit=lost) is None
    entered = PreparationProgress()
    entered.enter_mutation()
    assert await outcome(entered, refusal) is None
    committed = PreparationProgress()
    await outcome(committed)
    assert committed.read_failure(refusal) is None
    cancelled = PreparationProgress()
    with pytest.raises(asyncio.CancelledError):
        await outcome(cancelled, asyncio.CancelledError())
    assert cancelled.read_failure(refusal) is None
