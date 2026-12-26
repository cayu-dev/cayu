"""Host deployment policy exercised through real standing root deliveries."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import pytest
from tests.core.test_delivery_completion_proof import _PortableTestProvider, _SQLiteOwner
from tests.core.test_execution_profiles import RecordingExecutionProfilePolicy
from tests.core.test_first_delivery_caller import _FULL_SCOPE, _CountingPolicy
from tests.core.test_runtime_tool_exposure import _RecordingTool, _tool_names

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.configuration import CayuConfig, RunDefaults
from cayu.context.thinking import ThinkingConfig
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
    execution_profile_with_tool_capability_ceiling,
)
from cayu.providers import ModelStreamEvent
from cayu.resource_access import ResourceExecutionBinding, encode_grant, execution_access
from cayu.runtime import _settled_delivery
from cayu.runtime._execution_profile_comparison import SessionExecutionProfileUnavailable
from cayu.runtime._first_delivery import _deliver_first_text_run, _FirstDeliveryPin
from cayu.runtime._settled_delivery import (
    _deliver_settled_text_resume,
    _SettledDeliveryConflict,
    _SettledDeliveryElection,
    _SettledDeliveryPin,
    _SettledDeliveryProbeStatus,
    _SettledDeliveryUncertain,
)
from cayu.runtime._standing_adoption import _StandingDeployment, _StandingEnrollment
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionRejected,
    ExecutionProfileMismatchError,
)
from cayu.sessions import InMemorySessionStore, SessionRunFenced, SessionStatus
from cayu.storage import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy, UserInputTool
from cayu.vaults.redaction import SecretRedactor


class _Tool(_RecordingTool):
    def __init__(self, name, setting):
        self.setting = setting
        super().__init__(name)

    @property
    def execution_profile_identity(self):
        return ExecutionProfileBehaviorIdentity(
            name=self.name, behavior_version=self.setting, implementation_version=self.setting
        )

    async def run(self, ctx, args):
        result = await super().run(ctx, args)
        return result.model_copy(update={"content": self.setting})


class _Provider(_PortableTestProvider):
    def __init__(self, invoke=None, *, ask_after=False):
        super().__init__([])
        self.invoke = invoke
        self.ask_after = ask_after
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        if (self.invoke == "ask_user" and len(self.requests) == 1) or (
            self.ask_after and len(self.requests) == 2
        ):
            yield ModelStreamEvent.tool_call(
                id="question", name="ask_user", arguments={"question": "Which?"}
            )
        elif self.invoke and len(self.requests) == 1:
            yield ModelStreamEvent.tool_call(id="call", name=self.invoke, arguments={"value": "go"})
        else:
            yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed()


def _app(store, tools, provider, policy=None, *, thinking=None, tool_policy=None, **options):
    app = CayuApp(
        session_store=store, enable_logging=False, execution_profile_policy=policy, **options
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="plain", model="plain", thinking=thinking),
        tools=tools,
        tool_policy=tool_policy,
    )
    return app


async def _seed(store, path):
    async with _app(store, [_Tool("read", "one"), _Tool("old", "one")], _Provider()) as app:
        owner = _SQLiteOwner(path, kind="first", key=("sessions", "scope", "initial"))
        pin = _FirstDeliveryPin("standing", "plain", "start")
        await _deliver_first_text_run(app, owner, pin=pin)
        result = await _deliver_first_text_run(app, owner, pin=pin)
        assert result and result.completion
        return result.completion


async def _grant(app, previous, *, additions=(), source_catalogue=("read", "old"), creation=None):
    comparison = await app._compare_session_execution_profile("standing")
    session = comparison.session
    pin = _SettledDeliveryPin(
        session.id, session.instance_id, session.run_epoch, "plain", "continue"
    )
    scope = ("tasks", "sessions", "operator", "scope")
    enrollment = _StandingEnrollment(
        scope=scope,
        agent_name="plain",
        creation=previous if creation is None else creation,
        source_catalogue=source_catalogue,
        source_ceiling=session.tool_capability_ceiling.tool_names,
        source_profile=comparison.stored_profile.fingerprint,
        excluded=tuple(
            sorted(set(source_catalogue) - set(session.tool_capability_ceiling.tool_names))
        ),
    )
    target = execution_profile_with_tool_capability_ceiling(
        comparison.candidate_profile,
        [
            name
            for name in app._get_registered_agent("plain").tools
            if name in enrollment.source_ceiling or name in additions
        ],
    )
    return _StandingDeployment(
        enrollment=enrollment,
        additions=additions,
        app=app,
        scope=scope,
        event_key="second",
        pin=pin,
        previous=previous,
        binding=None,
        source_profile=comparison.stored_profile.fingerprint,
        target_profile=target.fingerprint,
        catalogue=tuple(app._get_registered_agent("plain").tools),
        revision="two",
        actor=ResolutionActor(subject="operator", source=ResolutionActorSource.SYSTEM),
        reason="Install reviewed tools.",
        strict=False,
        is_current=lambda grant: True,
    )


def _owner(path):
    return _SQLiteOwner(path, kind="settled", key=("sessions", "scope", "second"))


async def _send(grant, owner):
    return await _deliver_settled_text_resume(grant.app, owner, pin=grant.pin, deployment=grant)


async def _standing_state(store):
    return (
        await store.load("standing"),
        await store.load_checkpoint("standing"),
        await store.load_transcript("standing"),
        await store.load_events("standing"),
    )


@pytest.mark.parametrize("change", ["setting", "remove", "add"])
def test_approved_deployment_runs_once_across_restart(tmp_path, change):
    async def scenario():
        path = tmp_path / "owner.sqlite"
        db = tmp_path / "sessions.sqlite"
        store = SQLiteSessionStore(db)
        try:
            previous = await _seed(store, path)
        finally:
            await store.close()
        store = SQLiteSessionStore(db)
        tool = _Tool("read", "two" if change == "setting" else "one")
        tools = [tool, _Tool("old", "one")] if change == "setting" else [tool]
        if change == "add":
            tool = _Tool("new", "added")
            # A previously excluded name stays excluded when deployed alongside a new tool.
            tools = [*tools, tool, _Tool("excluded", "one")]
        provider = _Provider(tool.name)
        try:
            async with _app(store, tools, provider) as app:
                grant = await _grant(
                    app,
                    previous,
                    additions=("new",) if change == "add" else (),
                    source_catalogue=("read", "old", "excluded")
                    if change == "add"
                    else ("read", "old"),
                )
                visible = ("read", "new") if change == "add" else grant.catalogue
                assert await _send(grant, _owner(path)) is None
                repeat = await _send(grant, _owner(path))
                assert repeat and repeat.completion and repeat.completion.released_run_epoch == 4
                assert tool.calls == [{"value": "go"}]
                assert len(provider.requests) == 2
                assert tool.setting in str(provider.requests[1].messages)
                assert _tool_names(provider.requests[0]) == list(visible)
                session = await store.load("standing")
                assert session is not None and session.status is SessionStatus.COMPLETED
                assert session.tool_capability_ceiling.tool_names == visible
                decisions = [
                    e.payload
                    for e in await store.load_events("standing")
                    if e.type == EventType.SESSION_EXECUTION_PROFILE_DECIDED
                    and e.payload["decision"] == "adopted"
                ]
                assert len(decisions) == 1
                audit = decisions[0]
                assert audit["actor"]["subject"] == "operator" and audit["reason"] == grant.reason
                assert audit["idempotency_identity"] == grant.intent.idempotency_key
                assert audit["authority_decision"] == "authorized"
                assert app.execution_profile_policy_identity is None
        finally:
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_historical_tool_exposure_survives_adoption(tmp_path, backend):
    async def scenario():
        path = tmp_path / "owner.sqlite"
        memory = InMemorySessionStore() if backend == "memory" else None

        def open_app(provider, *names):
            store = (
                memory if memory is not None else SQLiteSessionStore(tmp_path / "sessions.sqlite")
            )
            tools = [UserInputTool(), *(_Tool(name, "one") for name in names)]
            return _app(store, tools, provider, owned_resources=(store,) if memory is None else ())

        first = _SQLiteOwner(path, kind="first", key=("sessions", "scope", "initial"))
        pin = _FirstDeliveryPin("standing", "plain", "start")
        async with open_app(_Provider("new", ask_after=True), "read") as app:
            await _deliver_first_text_run(app, first, pin=pin)
            (question,) = (
                await app.session_store.query_pending_actions_for_sessions(["standing"])
            ).actions
            async for _ in app.resolve_user_input(
                UserInputResponse(session_id="standing", input_id=question.input_id, answer="blue")
            ):
                pass
            creation = (await _deliver_first_text_run(app, first, pin=pin)).completion
            assert creation is not None

        async with open_app(_Provider("other"), "read", "new") as app:
            added = await _grant(
                app, creation, additions=("new",), source_catalogue=("ask_user", "read")
            )
            assert await _send(added, _owner(path)) is None
            middle = (await _send(added, _owner(path))).completion
            assert middle is not None
            assert (await _deliver_first_text_run(app, first, pin=pin)).completion == creation

        provider = _Provider()
        async with open_app(provider, "new") as app:
            removal = await _grant(app, middle, creation=creation, source_catalogue=added.catalogue)
            third = _SQLiteOwner(path, kind="settled", key=("sessions", "scope", "third"))
            assert await _send(replace(removal, event_key="third", revision="three"), third) is None
            store = app._runtime_session_store
            snapshot = await _standing_state(store)
            assert snapshot[0].tool_capability_ceiling.tool_names == ("ask_user", "new")
            assert (await _deliver_first_text_run(app, first, pin=pin)).completion == creation
            prior = replace(added, app=app)
            assert (await _send(prior, _owner(path))).completion == middle
            query = store.query_events

            async def missing(request):
                return [
                    r
                    for r in await query(request)
                    if r.event.type != EventType.TOOL_EXPOSURE_RECORDED
                ]

            with patch.object(store, "query_events", missing):
                result = await _send(prior, _owner(path))
                assert result.status is _SettledDeliveryProbeStatus.ADMITTED
                assert result.completion is None
            assert await _standing_state(store) == snapshot
            assert len(provider.requests) == 1

    asyncio.run(scenario())


def test_redacted_adoption_retry_proves_only_the_original_grant(tmp_path):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        previous = await _seed(store, path)
        provider = _Provider()
        redactor = SecretRedactor(["example-marker", "other-marker"])
        async with CayuApp(
            session_store=store,
            enable_logging=False,
            secret_redactor=redactor,
            config=CayuConfig(run=RunDefaults(max_steps=40)),
        ) as app:
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="plain", model="plain"), tools=[_Tool("read", "two")])
            grant = await _grant(app, previous)
            pin = replace(grant.pin, text="continue example-marker", intent_sha256="")
            grant = replace(grant, pin=pin)
            owner = _owner(path)
            assert await _send(grant, owner) is None
            transcript = await store.load_transcript(pin.session_id)
            assert Message.text("user", redactor.redact_text(pin.text)) in transcript
            assert "example-marker" not in repr(transcript)
            saved = owner.stored_preparation()
            assert saved and saved.intent_sha256 == pin.intent_sha256
            other = replace(pin, text="continue other-marker", intent_sha256="")
            assert redactor.redact_text(other.text) == redactor.redact_text(pin.text)
            with pytest.raises(_SettledDeliveryConflict):
                await _send(replace(grant, pin=other), owner)
            with pytest.raises(PermissionError, match="matching standing adoption decision"):
                await _send(replace(grant, revision="other"), owner)
            result = await _send(grant, owner)
            assert result.completion and result.completion.released_run_epoch == 4
            assert result.interaction_id == saved.interaction_id
            assert len(provider.requests) == 1
            assert await store.load_transcript(pin.session_id) == transcript

        before = await _standing_state(store)
        assert saved.adoption_request_fingerprint
        assert any(
            event.type == EventType.SESSION_EXECUTION_PROFILE_DECIDED
            and event.payload.get("adoption_request_fingerprint")
            == saved.adoption_request_fingerprint
            for event in before[3]
        )
        async with _app(
            store,
            [_Tool("read", "two")],
            provider,
            secret_redactor=redactor,
            config=CayuConfig(run=RunDefaults(max_steps=60)),
        ) as restarted:
            reopened = _owner(path)
            observed = replace(grant, app=restarted)
            with patch.object(reopened, "elect_delivery") as elect:
                assert await _send(observed, reopened) == result
                elect.assert_not_awaited()
            assert (await reopened.lookup_delivery(pin)).preparation == saved
            assert reopened.stored_preparation() == saved
            assert await _standing_state(store) == before
            assert len(provider.requests) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("fingerprint", [None, "0" * 64])
def test_adoption_requires_exact_acknowledged_request(tmp_path, fingerprint):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        previous = await _seed(store, path)
        provider = _Provider()
        async with _app(store, [_Tool("read", "two")], provider) as app:
            grant = await _grant(app, previous)
            owner = _owner(path)
            acknowledge = owner.acknowledge_preparation
            before = await _standing_state(store)

            async def changed_ack(election, preparation):
                saved = await acknowledge(election, preparation)
                return replace(saved, adoption_request_fingerprint=fingerprint)

            with (
                patch.object(owner, "acknowledge_preparation", changed_ack),
                pytest.raises(_SettledDeliveryUncertain, match="did not match"),
            ):
                await _send(grant, owner)
            assert (await _send(grant, _owner(path))).status is _SettledDeliveryProbeStatus.UNKNOWN
            assert await _standing_state(store) == before
            assert not provider.requests

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("phase", "policy", "action"),
    [
        ("allowed", "distinct", None),
        ("allowed", "shared", None),
        ("history", "caller", "execute"),
        ("history", "app", "execute"),
        ("answered", "caller", "inspect_state"),
        ("answered", "app", "inspect_state"),
        ("dispatch", "caller", "inspect_state"),
        ("dispatch", "caller", "execute"),
        ("dispatch", "caller", "read"),
        ("dispatch", "app", "inspect_state"),
        ("dispatch", "app", "execute"),
        ("dispatch", "app", "read"),
        ("dispatch", "shared", "inspect_state"),
    ],
)
def test_standing_admission_keeps_both_policies_through_dispatch(tmp_path, phase, policy, action):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        app_policy = _CountingPolicy()
        caller = app_policy if policy == "shared" else _CountingPolicy()
        binding = ResourceExecutionBinding(
            authority=caller.authority, subject="t-a", admitted_json=encode_grant(_FULL_SCOPE)
        )
        answered = phase == "answered"
        initial = _Provider("ask_user" if answered else None)
        tools = [UserInputTool(), _Tool("read", "one")]
        async with (
            _app(store, tools, initial, resource_access_policy=app_policy) as app,
            execution_access(binding, caller, {}),
        ):
            first = _SQLiteOwner(path, kind="first", key=("sessions", "scope", "initial"))
            pin = _FirstDeliveryPin("standing", "plain", "start")
            await _deliver_first_text_run(app, first, pin=pin)
            if answered:
                (question,) = (
                    await store.query_pending_actions_for_sessions([pin.session_id])
                ).actions
                async for _ in app.resolve_user_input(
                    UserInputResponse(
                        session_id=pin.session_id, input_id=question.input_id, answer="blue"
                    )
                ):
                    pass
            previous = (await _deliver_first_text_run(app, first, pin=pin)).completion
            assert previous.released_run_epoch == (4 if answered else 2)

        provider, owner = _Provider(), _owner(path)
        before = await _standing_state(store)
        async with _app(
            store, [_Tool("read", "two")], provider, resource_access_policy=app_policy
        ) as app:
            runtime = app._runtime_session_store
            receipt = runtime._load_historical_interaction_settlement_receipt
            dispatch = _settled_delivery.require_dispatch
            reads = 0
            dispatched = False
            target = caller if policy == "caller" else app_policy

            def withdraw():
                target.grant = replace(_FULL_SCOPE, **{action: ()})

            async def read_history(*args, **kwargs):
                nonlocal reads
                result = await receipt(*args, **kwargs)
                if owner.stored_preparation() is not None:
                    reads += 1
                    if phase == "history" or (answered and reads == 2):
                        withdraw()
                return result

            async def check_dispatch(**kwargs):
                nonlocal dispatched
                if reads:
                    dispatched = True
                    if phase == "dispatch":
                        app_policy.on_resolve = lambda _: withdraw()
                try:
                    await dispatch(**kwargs)
                finally:
                    app_policy.on_resolve = None

            async with execution_access(binding, caller, {}, store=store, session_id="standing"):
                grant = replace(
                    await _grant(app, previous, source_catalogue=("ask_user", "read")),
                    binding=binding,
                )
                with (
                    patch.object(
                        runtime, "_load_historical_interaction_settlement_receipt", read_history
                    ),
                    patch.object(_settled_delivery, "require_dispatch", check_dispatch),
                    patch.object(
                        runtime,
                        "apply_invocation_lifecycle_command",
                        wraps=runtime.apply_invocation_lifecycle_command,
                    ) as apply,
                    patch.object(owner, "lookup_delivery") as lookup,
                ):
                    if phase == "allowed":
                        assert await _send(grant, owner) is None
                        assert dispatched and apply.await_count and len(provider.requests) == 1
                        assert (await store.load("standing")).run_epoch == 4
                        return
                    with pytest.raises(ResourceAccessDenied):
                        await _send(grant, owner)
                    apply.assert_not_awaited()
                    lookup.assert_not_awaited()
                if phase == "dispatch":
                    assert dispatched  # Only set after observing post-ack history.
                else:
                    assert reads == (2 if answered else 1)
                    assert not dispatched
                assert owner.stored_preparation() and target.grant != _FULL_SCOPE
                target.grant = _FULL_SCOPE
                retry = await _send(grant, _owner(path))
                assert retry.status is _SettledDeliveryProbeStatus.UNKNOWN
            assert not provider.requests
            assert await _standing_state(store) == before

    asyncio.run(scenario())


def test_strict_add_pending_stale_and_revocation_fail_closed(tmp_path):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        previous = await _seed(store, path)
        provider = _Provider()
        before = await store.load_transcript("standing")
        owner = _owner(path)
        async with _app(
            store, [_Tool("read", "one"), _Tool("old", "one"), _Tool("new", "one")], provider
        ) as app:
            with pytest.raises(PermissionError, match="cannot add"):
                await _send(await _grant(app, previous), owner)
        async with _app(store, [_Tool("read", "two")], provider) as app:
            grant = await _grant(app, previous)
            for denied in (
                replace(grant, strict=True),
                replace(grant, previous=replace(previous, completion_event_id="other")),
                replace(grant, previous=replace(previous, released_run_epoch=0)),
                replace(grant, is_current=lambda _: False),
            ):
                with pytest.raises(PermissionError):
                    await _send(denied, owner)

            async def pending(*args, **kwargs):
                return object()

            with (
                patch.object(store, "load_active_model_completion_stage", pending),
                pytest.raises(PermissionError),
            ):
                await _send(grant, owner)
            current = True
            ack = owner.acknowledge_preparation

            async def revoke(*args):
                nonlocal current
                saved = await ack(*args)
                current = False
                return saved

            with (
                patch.object(owner, "acknowledge_preparation", revoke),
                pytest.raises(PermissionError),
            ):
                await _send(replace(grant, is_current=lambda _: current), owner)
            assert owner.stored_preparation()
            assert not provider.requests
            assert await store.load_transcript("standing") == before
            session = await store.load("standing")
            assert session is not None and session.run_epoch == 2

    asyncio.run(scenario())


def test_configured_veto_and_ordinary_resume(tmp_path):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        previous = await _seed(store, path)
        policy = RecordingExecutionProfilePolicy(
            ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.REJECT, reason="Keep the current deployment."
            )
        )
        provider = _Provider()
        async with _app(store, [_Tool("read", "two")], provider, policy) as app:
            grant = await _grant(app, previous)
            with pytest.raises(ExecutionProfileAdoptionRejected):
                await _send(grant, _owner(path))
            assert len(policy.requests) == 1 and policy.requests[0].intent == grant.intent
        async with _app(store, [_Tool("read", "two")], provider) as app:
            with pytest.raises(ExecutionProfileMismatchError):
                async for _ in app.resume(
                    ResumeRequest(
                        session_id="standing", messages=[Message.text("user", "continue")]
                    )
                ):
                    pass
            session = await store.load("standing")
            assert session is not None and session.run_epoch == 2
            assert not provider.requests

    asyncio.run(scenario())


def test_authorized_addition_requires_live_scope_and_atomic_store_state(tmp_path):
    from cayu.sessions._invocation_lifecycle import AdmitInvocationCommand
    from cayu.sessions._model_stage import MODEL_COMPLETION_ACTIVE_STAGE_STORAGE_KEY
    from cayu.sessions._standing_admission import current_standing_admission
    from cayu.tools.exposure import (
        ToolCapabilityCeiling,
        session_metadata_with_tool_capability_ceiling,
    )

    async def scenario():
        path = tmp_path / "owner.sqlite"
        store = InMemorySessionStore()
        previous = await _seed(store, path)
        tool = _Tool("new", "added")
        provider = _Provider("new")
        async with _app(store, [_Tool("read", "one"), tool, _Tool("old", "one")], provider) as app:
            grant = await _grant(app, previous, additions=("new",))
            session = await store.load("standing")
            assert session is not None
            narrowed = session.model_copy(
                update={
                    "metadata": session_metadata_with_tool_capability_ceiling(
                        session.metadata, ToolCapabilityCeiling(tool_names=("read",))
                    )
                }
            )
            restricted = replace(
                grant,
                enrollment=replace(grant.enrollment, source_ceiling=("read",), excluded=("old",)),
            )
            assert restricted.ceiling(narrowed).tool_names == ("read", "new")
            withheld = replace(grant, enrollment=replace(grant.enrollment, excluded=("new",)))
            assert withheld.grant_sha256 != grant.grant_sha256
            with pytest.raises(PermissionError, match="unapproved"):
                withheld.ceiling(session)
            assert replace(withheld, additions=()).ceiling(session).tool_names == ("read", "old")
            with pytest.raises(PermissionError):
                replace(restricted, additions=("new", "old")).ceiling(narrowed)
            for bad in (
                replace(grant, scope=("tasks", "other", "operator", "scope")),
                replace(grant, target_profile="a" * 64),
                replace(grant, strict=True),
                replace(grant, additions=()),
            ):
                with pytest.raises(PermissionError):
                    await _send(bad, _owner(path))

            original = app._runtime_session_store.apply_invocation_lifecycle_command
            captured = []
            before = await store.load_transcript("standing")

            async def race(command):
                if type(command) is not AdmitInvocationCommand:
                    return await original(command)
                captured.append(command)
                records = store._session_operation_records["standing"]
                assert MODEL_COMPLETION_ACTIVE_STAGE_STORAGE_KEY not in records
                records[MODEL_COMPLETION_ACTIVE_STAGE_STORAGE_KEY] = {}
                try:
                    return await original(command)
                finally:
                    del records[MODEL_COMPLETION_ACTIVE_STAGE_STORAGE_KEY]

            with (
                patch.object(
                    app._runtime_session_store, "apply_invocation_lifecycle_command", race
                ),
                pytest.raises(PermissionError, match="boundary"),
            ):
                await _send(grant, _owner(path))
            assert current_standing_admission() is None
            assert len(captured) == 1
            with pytest.raises(ValueError, match="never widened"):
                await original(captured[0])
            assert not provider.requests
            assert await store.load_transcript("standing") == before
            assert await store.load("standing") == session
            retry = await _send(grant, _owner(path))
            assert retry and retry.status.value == "unknown" and not provider.requests
            next_grant = replace(grant, event_key="third")
            next_owner = _SQLiteOwner(path, kind="settled", key=("sessions", "scope", "third"))
            assert await _send(next_grant, next_owner) is None
            assert _tool_names(provider.requests[0]) == ["read", "new", "old"]
            assert tool.calls == [{"value": "go"}]
            session = await store.load("standing")
            assert session is not None and session.run_epoch == 4

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["rollback", "lost_reply"])
def test_atomic_addition_failure(tmp_path, failure):
    import sqlite3

    from cayu.sessions._invocation_lifecycle import AdmitInvocationCommand

    async def scenario():
        path = tmp_path / "owner.sqlite"
        db = tmp_path / "sessions.sqlite"
        store = SQLiteSessionStore(db)
        try:
            previous = await _seed(store, path)
            provider = _Provider("new")
            async with _app(store, [_Tool("read", "one"), _Tool("new", "two")], provider) as app:
                grant = await _grant(app, previous, additions=("new",))
                before = await store.load("standing")
                events = await store.load_events("standing")
                messages = await store.load_transcript("standing")
                if failure == "rollback":
                    store._connection.execute(
                        "CREATE TEMP TRIGGER refuse AFTER INSERT ON cayu_events "
                        "WHEN NEW.event_type = 'interaction.started' "
                        "BEGIN SELECT RAISE(ABORT, 'refuse start'); END"
                    )
                    with pytest.raises(sqlite3.IntegrityError, match="refuse start"):
                        await _send(grant, _owner(path))
                    assert await store.load("standing") == before
                    assert await store.load_events("standing") == events
                    assert await store.load_transcript("standing") == messages
                else:
                    adapter = type(app._runtime_session_store)
                    original = adapter.apply_invocation_lifecycle_command

                    async def lost(self, command):
                        result = await original(self, command)
                        if type(command) is AdmitInvocationCommand:
                            raise RuntimeError("lost reply")
                        return result

                    with (
                        patch.object(adapter, "apply_invocation_lifecycle_command", lost),
                        pytest.raises(RuntimeError, match="lost reply"),
                    ):
                        await _send(grant, _owner(path))
                    session = await store.load("standing")
                    assert session is not None and session.status is SessionStatus.INTERRUPTED
                    assert session.tool_capability_ceiling.tool_names == grant.catalogue
                    assert len(await store.load_transcript("standing")) == len(messages) + 1
                retry = await _send(grant, _owner(path))
                assert retry and retry.status.value == (
                    "unknown" if failure == "rollback" else "admitted"
                )
                assert not provider.requests
        finally:
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("followup", [None, "plain", "approval"])
def test_deployment_after_answered_creation(tmp_path, followup):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        policy = AlwaysRequireApprovalToolPolicy(tools=["read"])
        tools = [UserInputTool(), _Tool("read", "one")]
        first = _SQLiteOwner(path, kind="first", key=("sessions", "scope", "initial"))
        pin = _FirstDeliveryPin("standing", "plain", "start")
        async with _app(store, tools, _Provider("ask_user"), tool_policy=policy) as app:
            await _deliver_first_text_run(app, first, pin=pin)
            (question,) = (await store.query_pending_actions_for_sessions([pin.session_id])).actions
            assert question.input_id is not None
            async for _ in app.resolve_user_input(
                UserInputResponse(
                    session_id=pin.session_id, input_id=question.input_id, answer="blue"
                )
            ):
                pass
            created = await _deliver_first_text_run(app, first, pin=pin)
            assert created and created.completion
            creation = created.completion
            assert (creation.admitted_run_epoch, creation.released_run_epoch) == (1, 4)

        previous = creation
        if followup:
            provider = _Provider("read" if followup == "approval" else None)
            async with _app(store, tools, provider, tool_policy=policy) as app:
                middle = _SQLiteOwner(path, kind="settled", key=("sessions", "scope", "middle"))
                settled = _SettledDeliveryPin(
                    pin.session_id,
                    creation.session_instance_id,
                    creation.released_run_epoch,
                    "plain",
                    "middle",
                )
                await _deliver_settled_text_resume(app, middle, pin=settled)
                if followup == "approval":
                    (action,) = (
                        await store.query_pending_actions_for_sessions([pin.session_id])
                    ).actions
                    assert action.approval_id and action.round_id and action.tool_call_id
                    async for _ in app.resolve_tool_approval(
                        ToolApprovalRequest(
                            session_id=pin.session_id,
                            approval_id=action.approval_id,
                            tool_round_id=action.round_id,
                            tool_call_id=action.tool_call_id,
                            decision=ToolApprovalDecision.APPROVE,
                        )
                    ):
                        pass
                resumed = await _deliver_settled_text_resume(app, middle, pin=settled)
                assert resumed and resumed.completion
                previous = resumed.completion
                assert previous.admitted_run_epoch == 5
                assert previous.released_run_epoch == (8 if followup == "approval" else 6)

        provider = _Provider()
        async with _app(
            store, [UserInputTool(), _Tool("read", "two")], provider, tool_policy=policy
        ) as app:
            grant = await _grant(
                app, previous, source_catalogue=("ask_user", "read"), creation=creation
            )
            session = await store.load(pin.session_id)
            bad_creation = (
                replace(creation, released_run_epoch=6)
                if followup
                else replace(creation, completion_event_id="other")
            )
            with pytest.raises(PermissionError, match="enrollment"):
                replace(grant, enrollment=replace(grant.enrollment, creation=bad_creation)).ceiling(
                    session
                )
            owner = _owner(path)
            with pytest.raises(PermissionError, match="predecessor completion"):
                await _send(
                    replace(grant, previous=replace(previous, completion_event_id="other")), owner
                )
            assert await _send(grant, owner) is None
            proof = (await _send(grant, owner)).completion
            assert proof.admitted_run_epoch == previous.released_run_epoch + 1
            assert proof.interaction_id != previous.interaction_id
            assert len(provider.requests) == 1

    asyncio.run(scenario())


def test_incomplete_comparison_refused_before_election(tmp_path):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        previous = await _seed(store, path)
        owner = _owner(path)
        before = await store.load_transcript("standing")
        provider = _Provider()
        tools = [_Tool("read", "two"), _Tool("old", "one")]
        async with _app(store, tools, provider, thinking=ThinkingConfig(effort="high")) as app:
            comparison = await app._compare_session_execution_profile("standing")
            assert ExecutionProfileComponentClass.PROVIDER_REQUEST_POLICY in dict(
                comparison.not_compared
            )
            grant = await _grant(app, previous)
            with patch.object(owner, "elect_delivery", wraps=owner.elect_delivery) as elect:
                with pytest.raises(PermissionError, match="approved direct tool change"):
                    await _send(grant, owner)
                elect.assert_not_awaited()
            assert not provider.requests
            assert await store.load_transcript("standing") == before
            unchanged = await store.load("standing")
            assert unchanged and unchanged.run_epoch == previous.released_run_epoch

        async with _app(store, tools, provider) as app:
            assert await _send(await _grant(app, previous), owner) is None
            assert len(provider.requests) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "phase", ["recheck", "candidate", "closure", "pending", "split", "split_running"]
)
def test_duplicate_probes_winner_during_deployment_preflight(tmp_path, phase):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        previous = await _seed(store, path)
        running = phase in {"closure", "split_running"}
        entered, finish = asyncio.Event(), asyncio.Event()
        calls = []
        tools: list[_Tool | UserInputTool] = [_Tool("read", "two")]
        if phase == "pending":
            tools.append(UserInputTool())
        if running:
            provider = _PortableTestProvider(calls, gate_call=1, entered=entered, release=finish)
        else:
            provider = _Provider("ask_user" if phase == "pending" else None)
            calls = provider.requests
        async with _app(store, tools, provider) as app:
            grant = await _grant(
                app, previous, additions=("ask_user",) if phase == "pending" else ()
            )
            winner, duplicate = _owner(path), _owner(path)
            paused, release = asyncio.Event(), asyncio.Event()
            runtime = app._runtime_session_store
            target, method = {
                "recheck": (_settled_delivery, "_load_authorized_no_write_snapshot"),
                "candidate": (app, "_compare_session_execution_profile"),
                "closure": (runtime, "validate_session_closure_admission"),
                "pending": (runtime, "query_pending_actions_for_sessions"),
                "split": (runtime, "load_checkpoint"),
                "split_running": (runtime, "load_checkpoint"),
            }[phase]
            read = getattr(target, method)
            reads = 0

            async def delay_read(*args, **kwargs):
                nonlocal reads
                reads += 1
                # First snapshot starts preflight. The second rechecks the predecessor.
                if reads == (2 if phase == "recheck" else 1):
                    paused.set()
                    await release.wait()
                return await read(*args, **kwargs)

            with (
                patch.object(duplicate, "elect_delivery") as elect,
                patch.object(
                    duplicate, "lookup_delivery", wraps=duplicate.lookup_delivery
                ) as lookup,
            ):
                async with asyncio.TaskGroup() as group:
                    with patch.object(target, method, delay_read):
                        pending = group.create_task(_send(grant, duplicate))
                        await asyncio.wait_for(paused.wait(), 10)
                    try:
                        winning = group.create_task(_send(grant, winner))
                        if running:
                            await asyncio.wait_for(entered.wait(), 10)
                        else:
                            assert await winning is None
                        transcript = await store.load_transcript("standing")
                        release.set()
                        await pending
                        assert await store.load_transcript("standing") == transcript
                    finally:
                        release.set()
                        finish.set()
            result = pending.result()
            elect.assert_not_awaited()
            lookup.assert_awaited_once_with(grant.pin)
            assert result.status is _SettledDeliveryProbeStatus.ADMITTED
            assert result.interaction_id == winner.stored_preparation().interaction_id
            if running or phase == "pending":
                assert result.completion is None
            else:
                assert result.completion and result.completion.released_run_epoch == 4
            assert len(calls) == 1

    asyncio.run(scenario())


def test_advanced_deployment_requires_current_grant_and_saved_owner(tmp_path):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        previous = await _seed(store, path)
        provider = _Provider()
        async with _app(store, [_Tool("read", "two")], provider) as app:
            grant = await _grant(app, previous)
            owner = _owner(path)
            with (
                patch.object(owner, "lookup_delivery") as lookup,
                patch.object(owner, "elect_delivery") as elect,
            ):
                with pytest.raises(PermissionError, match="approved direct tool change"):
                    await _send(replace(grant, target_profile="0" * 64), owner)
                with (
                    patch.object(
                        app,
                        "_compare_session_execution_profile",
                        side_effect=ResourceAccessDenied(),
                    ),
                    pytest.raises(ResourceAccessDenied),
                ):
                    await _send(grant, owner)
                for target, method, failure in (
                    (
                        app._runtime_session_store,
                        "validate_session_closure_admission",
                        ValueError("Session closure requires a non-running target."),
                    ),
                    (
                        app,
                        "_compare_session_execution_profile",
                        SessionExecutionProfileUnavailable("unavailable"),
                    ),
                ):
                    with (
                        patch.object(target, method, side_effect=failure),
                        pytest.raises(type(failure)) as error,
                    ):
                        await _send(grant, owner)
                    assert error.value is failure
                lookup.assert_not_awaited()
                elect.assert_not_awaited()

            snapshot = _settled_delivery._load_authorized_no_write_snapshot
            before = await snapshot(app, pin=grant.pin, context=None)
            assert await _send(grant, owner) is None
            after = await snapshot(app, pin=grant.pin, context=None)
            with (
                patch.object(owner, "lookup_delivery") as lookup,
                patch.object(owner, "elect_delivery") as elect,
            ):
                for confirmation in (None, before):
                    with (
                        patch.object(
                            _settled_delivery,
                            "_load_authorized_no_write_snapshot",
                            side_effect=[after, confirmation],
                        ),
                        pytest.raises(SessionRunFenced),
                    ):
                        await _send(grant, owner)
                with (
                    patch.object(
                        _settled_delivery,
                        "_load_authorized_no_write_snapshot",
                        side_effect=[after, ResourceAccessDenied()],
                    ),
                    pytest.raises(ResourceAccessDenied),
                ):
                    await _send(grant, owner)
                elect.assert_not_awaited()
                lookup.assert_not_awaited()

            saved = await owner.lookup_delivery(grant.pin)
            assert saved and saved.preparation
            for changed in (
                replace(grant, revision="other"),
                replace(grant, previous=replace(previous, completion_event_id="other")),
                replace(grant, reason="Different approval."),
            ):
                with pytest.raises(PermissionError, match="matching standing adoption decision"):
                    await _send(changed, owner)
            with patch.object(_StandingDeployment, "require_observed_decision") as verify:
                replay = await _deliver_settled_text_resume(app, owner, pin=grant.pin)
                assert replay and replay.completion
                assert replay.interaction_id == saved.preparation.interaction_id
                verify.assert_not_awaited()
            other = _owner(tmp_path / "other.sqlite")
            with patch.object(other, "elect_delivery") as elect, pytest.raises(SessionRunFenced):
                await _send(grant, other)
            elect.assert_not_awaited()
            assert await other.lookup_delivery(grant.pin) is None

            with patch.object(owner, "elect_delivery") as elect:
                fresh = _SettledDeliveryElection(True, "new", "nonce")
                with (
                    patch.object(owner, "lookup_delivery", return_value=fresh),
                    pytest.raises(SessionRunFenced),
                ):
                    await _send(grant, owner)
                empty = replace(saved, preparation=None)
                with patch.object(owner, "lookup_delivery", return_value=empty):
                    result = await _send(grant, owner)
                    assert result.status is _SettledDeliveryProbeStatus.UNKNOWN
                different = replace(
                    saved, preparation=replace(saved.preparation, intent_sha256="0" * 64)
                )
                with (
                    patch.object(owner, "lookup_delivery", return_value=different),
                    pytest.raises(_SettledDeliveryConflict),
                ):
                    await _send(grant, owner)

                current = True

                async def revoke(pin):
                    nonlocal current
                    current = False
                    return saved

                with (
                    patch.object(owner, "lookup_delivery", revoke),
                    pytest.raises(PermissionError, match="no longer authorized"),
                ):
                    await _send(replace(grant, is_current=lambda _: current), owner)
                elect.assert_not_awaited()
            assert len(provider.requests) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["none", "revision", "target", "revoked"])
def test_losing_election_checks_the_winning_deployment(tmp_path, change):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        previous = await _seed(store, path)
        provider = _Provider()
        setting = "other" if change == "target" else "two"
        async with (
            _app(
                store,
                [_Tool("read", "two")],
                provider,
                config=CayuConfig(run=RunDefaults(max_steps=40)),
            ) as app,
            _app(
                store,
                [_Tool("read", setting)],
                _Provider(),
                config=CayuConfig(run=RunDefaults(max_steps=60)),
            ) as observer,
        ):
            winner, loser = _owner(path), _owner(path)
            grant = await _grant(app, previous)
            current = True
            duplicate = replace(
                await _grant(observer, previous),
                revision="other" if change == "revision" else grant.revision,
                is_current=lambda _: current,
            )

            async def lose(pin):
                nonlocal current
                assert await _send(grant, winner) is None
                current = change != "revoked"
                saved = await _owner(path).elect_delivery(pin)
                assert not saved.elected and saved.preparation == winner.stored_preparation()
                return saved

            with patch.object(loser, "elect_delivery", side_effect=lose) as election:
                if change == "none":
                    result = await _send(duplicate, loser)
                    assert result.completion and result.completion.released_run_epoch == 4
                elif change == "target":
                    with pytest.raises(_SettledDeliveryConflict, match="approved deployment"):
                        await _send(duplicate, loser)
                else:
                    reason = "no longer authorized" if change == "revoked" else "adoption decision"
                    with pytest.raises(PermissionError, match=reason):
                        await _send(duplicate, loser)
                election.assert_awaited_once_with(grant.pin)
            assert len(provider.requests) == 1

    asyncio.run(scenario())


def test_observer_requires_the_native_decision_for_the_pinned_request(tmp_path):
    async def scenario():
        store = InMemorySessionStore()
        path = tmp_path / "owner.sqlite"
        previous = await _seed(store, path)
        provider = _Provider()
        async with _app(store, [_Tool("read", "two")], provider) as app:
            grant = await _grant(app, previous)
            owner = _owner(path)
            runtime = app._runtime_session_store
            pending = await runtime.query_pending_actions_for_sessions(["standing"])
            with (
                patch.object(
                    runtime,
                    "query_pending_actions_for_sessions",
                    return_value=pending.model_copy(update={"has_more": True}),
                ),
                patch.object(owner, "lookup_delivery") as lookup,
                patch.object(owner, "elect_delivery") as elect,
                pytest.raises(PermissionError, match="pending actions"),
            ):
                await _send(grant, owner)
            lookup.assert_not_awaited()
            elect.assert_not_awaited()
            with patch.object(_StandingDeployment, "require_observed_decision") as verify:
                assert await _send(grant, owner) is None
                verify.assert_not_awaited()
            record = await owner.lookup_delivery(grant.pin)
            assert record and record.preparation and record.preparation.adoption_request_fingerprint
            with pytest.raises(ValueError, match="adoption_request_fingerprint"):
                replace(record.preparation, adoption_request_fingerprint="invalid")
            for fingerprint, error, reason in (
                (None, PermissionError, "request fingerprint"),
                ("0" * 64, ValueError, "different request"),
            ):
                changed = replace(record.preparation, adoption_request_fingerprint=fingerprint)
                with (
                    patch.object(
                        owner, "lookup_delivery", return_value=replace(record, preparation=changed)
                    ),
                    pytest.raises(error, match=reason),
                ):
                    await _send(grant, owner)
            query = runtime.query_events
            current = True

            async def altered(request, *, fault):
                nonlocal current
                records = await query(request)
                assert request.event_id and len(records) == 1
                event = records[0].event
                assert event.payload["idempotency_identity"] == grant.intent.idempotency_key
                if fault == "missing":
                    return []
                if fault == "revoked":
                    current = False
                    return records
                payload = dict(event.payload)
                if fault == "rejected":
                    payload.update(decision="rejected", authority_decision="denied")
                    event = event.model_copy(
                        update={"type": EventType.SESSION_EXECUTION_PROFILE_REJECTED}
                    )
                else:
                    payload["adoption_request_fingerprint"] = "0" * 64
                event = event.model_copy(update={"payload": payload})
                return [records[0].model_copy(update={"event": event})]

            for fault, error, reason in (
                ("missing", PermissionError, "matching standing adoption decision"),
                ("request", ValueError, "different request"),
                ("rejected", PermissionError, "approved decision"),
                ("revoked", PermissionError, "no longer authorized"),
            ):
                with (
                    patch.object(runtime, "query_events", partial(altered, fault=fault)),
                    pytest.raises(error, match=reason),
                ):
                    await _send(replace(grant, is_current=lambda _: current), owner)
            assert len(provider.requests) == 1

    asyncio.run(scenario())
