"""What of a model catalog identifies a session that compacts adaptively."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_automatic_recall_identity import _policy as recall_policy
from tests.core.test_execution_profiles import RecordingExecutionProfilePolicy

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.budgets.pricing import ModelCatalog, ModelInfo, Provenance
from cayu.context import (
    AdaptiveCompactionContextPolicy,
    ContextPolicy,
    ModelCompactor,
    PlanContextPolicy,
    TranscriptDigestCompactor,
    UsageTriggeredContextPolicy,
)
from cayu.evals import ScriptedModelProvider
from cayu.events import EventType
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfileComponentClass,
    ExecutionProfileIdentity,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.memory import AutomaticRecallMode
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_profiles import (
    ExecutionProfileMismatchError,
    changed_execution_profile_components,
    execution_profile_from_session_metadata,
)
from cayu.sessions import (
    ForkExecutionProfileSelection,
    ForkSessionRequest,
    InMemorySessionStore,
    ModelFailoverPolicy,
    ModelTarget,
)

CONTEXT = ExecutionProfileComponentClass.CONTEXT_SELECTION
TARGET = ExecutionProfileComponentClass.PROVIDER_TARGET
SESSION_ID = "sess_catalog"
RUNTIME_VERSION = "cayu.runtime._execution_profile_continuation._runtime_version"


def model(name: str, *, window: int = 60_000, output: int = 500, **fields) -> ModelInfo:
    return ModelInfo(
        provider_name="fake",
        model=name,
        context_window=window,
        max_output_tokens=output,
        provenance=Provenance(source="test", url="https://example.com/models", as_of="2026-01-01"),
        **fields,
    )


def catalog(*models: ModelInfo, version: str = "one") -> ModelCatalog:
    return ModelCatalog(catalog_version=version, generated_at="2026-01-01", models=models)


BASE = catalog(model("small"), model("large", window=90_000), model("writer"))
OTHER_MODEL_ADDED = catalog(*BASE.models, model("newest", window=500_000), version="two")
OTHER_MODEL_CHANGED = catalog(
    model("small"), model("large", window=95_000), model("writer"), version="two"
)
UNREAD_FIELDS_CHANGED = catalog(
    model("small", family="renamed", reasoning=True, release_date="2026-02-02"),
    *BASE.models[1:],
    version="two",
)
WINDOW_CHANGED = catalog(model("small", window=70_000), *BASE.models[1:], version="two")
OUTPUT_CHANGED = catalog(model("small", output=600), *BASE.models[1:], version="two")
WRITER_CHANGED = catalog(*BASE.models[:2], model("writer", output=600), version="two")


@pytest.fixture
def bundle(monkeypatch):
    """Make a catalog the one the running Cayu release bundles."""

    def install(value: ModelCatalog) -> None:
        monkeypatch.setattr("cayu.context.adaptive.default_model_catalog", lambda: value)

    return install


def scripted() -> ScriptedModelProvider:
    reply = [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({})]
    return ScriptedModelProvider([list(reply) for _ in range(4)], name="fake")


def adaptive(**config) -> AdaptiveCompactionContextPolicy:
    config.setdefault("compactor", TranscriptDigestCompactor(max_summary_chars=2_000))
    return AdaptiveCompactionContextPolicy(**config)


def new_app(store: InMemorySessionStore, policy: ContextPolicy, **config) -> CayuApp:
    """The application as a new process builds it."""

    app = CayuApp(session_store=store, enable_logging=False, **config)
    app.register_provider(scripted(), default=True)
    app.register_agent(AgentSpec(name="assistant", model="small"), context_policy=policy)
    return app


async def start(app: CayuApp, **request) -> None:
    messages = [Message.text("user", "Hello")]
    run = RunRequest(agent_name="assistant", session_id=SESSION_ID, messages=messages, **request)
    events = [event async for event in app.run(run)]
    assert events[-1].type is EventType.SESSION_COMPLETED


async def resume(
    app: CayuApp, *, session_id: str = SESSION_ID, **request
) -> ExecutionProfileIdentity:
    messages = [Message.text("user", "And again")]
    run = ResumeRequest(session_id=session_id, messages=messages, **request)
    events = [event async for event in app.resume(run)]
    assert events[-1].type is EventType.SESSION_COMPLETED
    return await stored_profile(app, session_id)


async def stored_profile(app: CayuApp, session_id: str = SESSION_ID) -> ExecutionProfileIdentity:
    session = await app.session_store.load(session_id)
    assert session is not None
    return execution_profile_from_session_metadata(session.metadata)


async def refused_components(app: CayuApp, **request):
    with pytest.raises(ExecutionProfileMismatchError) as refused:
        await resume(app, **request)
    return refused.value.changed_component_classes


def wrapped_in_plan() -> ContextPolicy:
    return PlanContextPolicy(adaptive())


def wrapped_in_recall() -> ContextPolicy:
    return recall_policy(base_policy=adaptive(), mode=AutomaticRecallMode.OFF)


def usage_triggered() -> ContextPolicy:
    return UsageTriggeredContextPolicy(triggered_policy=adaptive(), min_input_tokens=1_000)


@pytest.mark.parametrize("build", [adaptive, wrapped_in_plan, wrapped_in_recall, usage_triggered])
@pytest.mark.parametrize(
    ("release", "resumes"),
    [
        (OTHER_MODEL_ADDED, True),
        (OTHER_MODEL_CHANGED, True),
        (UNREAD_FIELDS_CHANGED, True),
        (WINDOW_CHANGED, False),
        (OUTPUT_CHANGED, False),
        (catalog(*BASE.models[1:], version="two"), False),
    ],
    ids=["added", "other-changed", "unread-fields", "window", "output", "removed"],
)
def test_a_stored_session_resumes_under_another_bundled_catalog(bundle, build, release, resumes):
    async def scenario() -> None:
        store = InMemorySessionStore()
        bundle(BASE)
        app = new_app(store, build())
        await start(app)
        before = await stored_profile(app)

        bundle(release)
        upgraded = new_app(store, build())
        if resumes:
            assert await resume(upgraded) == before
        else:
            assert await refused_components(upgraded) == (CONTEXT,)

    asyncio.run(scenario())


def test_an_upgrade_of_cayu_and_its_catalog_needs_no_policy_of_the_application(bundle, monkeypatch):
    async def scenario() -> None:
        store = InMemorySessionStore()
        bundle(BASE)
        monkeypatch.setattr(RUNTIME_VERSION, lambda: "0.0.1")
        app = new_app(store, adaptive())
        await start(app)
        before = await stored_profile(app)

        bundle(OTHER_MODEL_ADDED)
        monkeypatch.setattr(RUNTIME_VERSION, lambda: "0.0.2")
        after = await resume(new_app(store, adaptive()))
        assert changed_execution_profile_components(before, after) == (
            ExecutionProfileComponentClass.RUNTIME,
        )

    asyncio.run(scenario())


def test_the_compactors_model_counts_through_the_summary_reserve(bundle):
    def policy():
        return adaptive(compactor=ModelCompactor(provider=scripted(), model="writer"))

    async def scenario() -> None:
        store = InMemorySessionStore()
        bundle(BASE)
        await start(new_app(store, policy()))
        bundle(OTHER_MODEL_ADDED)
        await resume(new_app(store, policy()))
        bundle(WRITER_CHANGED)
        assert await refused_components(new_app(store, policy())) == (CONTEXT,)

    asyncio.run(scenario())


def test_a_fallback_models_limits_count(bundle, monkeypatch):
    failover = ModelFailoverPolicy(
        fallbacks=(ModelTarget(provider_name="fake", model="large"),), max_total_attempts=2
    )

    async def scenario() -> None:
        store = InMemorySessionStore()
        bundle(BASE)
        await start(new_app(store, adaptive()), failover=failover)
        bundle(OTHER_MODEL_ADDED)
        await resume(new_app(store, adaptive()))
        # Each candidate's profile, Cayu's version included, is part of the request policy.
        with monkeypatch.context() as upgraded:
            upgraded.setattr(RUNTIME_VERSION, lambda: "0.0.2")
            assert set(await refused_components(new_app(store, adaptive()))) == {
                ExecutionProfileComponentClass.PROVIDER_REQUEST_POLICY,
                ExecutionProfileComponentClass.RUNTIME,
            }
        bundle(OTHER_MODEL_CHANGED)
        assert await refused_components(new_app(store, adaptive())) == (
            ExecutionProfileComponentClass.PROVIDER_REQUEST_POLICY,
        )

    asyncio.run(scenario())


def test_an_applications_own_catalog_counts_whole():
    async def scenario() -> None:
        store = InMemorySessionStore()
        await start(new_app(store, adaptive(model_catalog=BASE)))
        await resume(new_app(store, adaptive(model_catalog=BASE)))
        for edited in (OTHER_MODEL_ADDED, UNREAD_FIELDS_CHANGED):
            app = new_app(store, adaptive(model_catalog=edited))
            assert await refused_components(app) == (CONTEXT,)

    asyncio.run(scenario())


def test_a_resume_that_switches_the_model_takes_the_new_models_limits(bundle):
    large = ModelTarget(provider_name="fake", model="large")

    async def scenario() -> None:
        store = InMemorySessionStore()
        bundle(BASE)
        app = new_app(store, adaptive())
        await start(app)
        before = await stored_profile(app)

        # Another release may add models between the two turns.
        bundle(OTHER_MODEL_ADDED)
        switched = await resume(new_app(store, adaptive()), target=large)
        assert set(changed_execution_profile_components(before, switched)) == {CONTEXT, TARGET}

        # The session now depends on the new model's limits and no longer on the old one's.
        bundle(WINDOW_CHANGED)
        await resume(new_app(store, adaptive()))
        bundle(OTHER_MODEL_CHANGED)
        assert await refused_components(new_app(store, adaptive())) == (CONTEXT,)

    asyncio.run(scenario())


def test_a_fork_to_another_model_takes_its_limits(bundle):
    reviewed = RecordingExecutionProfilePolicy(
        ExecutionProfilePolicyResult(
            action=ExecutionProfilePolicyAction.ADOPT,
            reason="The child runs on the large model.",
            authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
        )
    )
    fork = ForkSessionRequest(
        source_session_id=SESSION_ID,
        session_id="sess_child",
        model="large",
        execution_profile_selection=ForkExecutionProfileSelection.CURRENT_CHILD,
        profile_adoption=ExecutionProfileAdoptionIntent(
            idempotency_key="fork-to-large",
            reason="Continue on the large model.",
            requested_by=ResolutionActor(
                subject="maintainer", source=ResolutionActorSource.REQUEST
            ),
        ),
    )

    async def scenario() -> None:
        store = InMemorySessionStore()
        bundle(BASE)
        await start(new_app(store, adaptive()))
        app = new_app(store, adaptive(), execution_profile_policy=reviewed)
        assert [event.type async for event in app.fork_session(fork)] == [EventType.SESSION_FORKED]
        (request,) = reviewed.requests
        assert set(request.changed_component_classes) == {CONTEXT, TARGET}

        # The child depends on its own model's limits, and its parent still on the old one's.
        bundle(WINDOW_CHANGED)
        await resume(new_app(store, adaptive()), session_id="sess_child")
        assert await refused_components(new_app(store, adaptive())) == (CONTEXT,)
        bundle(OTHER_MODEL_CHANGED)
        await resume(new_app(store, adaptive()))
        refused = await refused_components(new_app(store, adaptive()), session_id="sess_child")
        assert refused == (CONTEXT,)

    asyncio.run(scenario())


def test_a_model_switch_does_not_carry_another_context_change(bundle):
    large = ModelTarget(provider_name="fake", model="large")

    async def scenario() -> None:
        store = InMemorySessionStore()
        bundle(BASE)
        await start(new_app(store, adaptive()))
        changed = new_app(store, adaptive(max_context_ratio=0.5))
        assert set(await refused_components(changed, target=large)) == {CONTEXT, TARGET}

    asyncio.run(scenario())
