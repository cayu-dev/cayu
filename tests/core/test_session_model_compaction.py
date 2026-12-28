"""Compaction summarizes with the model a session runs on, not the agent's default.

An agent on a model slot builds its ``ModelCompactor`` from its own model before any
session has resolved the slot. A session whose slot is bound to another model is
summarized, sized and identified with that model; a compactor that names another model,
or pins its model, keeps it.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Callable

import pytest
from tests.core.test_active_invocation_execution_profiles import RecordingAdoptionPolicy
from tests.core.test_model_slots import FakeBroker

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.budgets import ModelCatalog, ModelInfo, Provenance
from cayu.connections import ModelSlots
from cayu.context import (
    AdaptiveCompactionContextPolicy,
    CheckpointCompactionContextPolicy,
    ContextPolicy,
    ContextRequest,
    DefaultContextPolicy,
    ModelCompactor,
    PromptCacheCompactor,
    TranscriptDigestCompactor,
    UnknownModelCapacityError,
    UsageTriggeredContextPolicy,
)
from cayu.context._session_model import session_model_context_policy
from cayu.context.plan import PlanContextPolicy
from cayu.execution_profiles import ExecutionProfileAdoptionIntent, ExecutionProfileComponentClass
from cayu.providers import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.providers.base import ModelContextOverflowError, ModelProviderError
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime._runtime_records import RegisteredAgentState
from cayu.runtime.execution_profiles import (
    ExecutionProfilePolicy,
    execution_profile_from_session_metadata,
)
from cayu.sessions import (
    CompactSessionRequest,
    InMemorySessionStore,
    ModelFailoverPolicy,
    ModelTarget,
    SessionStatus,
    SessionStore,
)
from cayu.sessions.execution import SessionExecutionConfig
from cayu.sessions.outcomes import run_to_completion
from cayu.sessions.records import SessionIdentity
from cayu.storage import SQLiteSessionStore

DEFAULT, BOUND, OTHER = "model-a", "model-b", "model-c"
COMPACTION = ExecutionProfileComponentClass.CONTEXT_COMPACTION
SELECTION = ExecutionProfileComponentClass.CONTEXT_SELECTION


def _text(message: Message) -> str:
    return "".join(getattr(part, "text", "") or "" for part in message.content)


def _is_summary(request: ModelRequest) -> bool:
    return any("You summarize prior agent" in _text(message) for message in request.messages)


class _Provider(ModelProvider):
    def __init__(self, name: str = "scripted") -> None:
        self.name = name
        self.steps: list[str] = []
        self.sent_chars: list[int] = []
        self.summaries: list[str] = []
        self.prefixed: list[bool] = []
        self.overflow_once = False
        self.unavailable: str | None = None
        self.block_summary: asyncio.Event | None = None

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests.session_model_compaction", behavior_version="1", implementation_version="1"
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        if _is_summary(request):
            self.summaries.append(request.model)
            if self.block_summary is not None:
                self.block_summary.set()
                await asyncio.Event().wait()
            yield ModelStreamEvent.text_delta("Earlier work.")
        else:
            self.steps.append(request.model)
            self.prefixed.append(any("Edited prefix" in _text(m) for m in request.messages))
            self.sent_chars.append(sum(len(_text(message)) for message in request.messages))
            if request.model == self.unavailable:
                raise ModelProviderError(
                    "down", provider=self.name, status_code=503, retryable=True
                )
            if self.overflow_once:
                self.overflow_once = False
                raise ModelContextOverflowError("too long", provider=self.name)
            yield ModelStreamEvent.text_delta("ok")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


def _catalog(**limits: tuple[int, int]) -> ModelCatalog:
    return ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=tuple(
            ModelInfo(
                provider_name="scripted",
                model=model.replace("_", "-"),
                context_window=window,
                max_output_tokens=output,
                provenance=Provenance(source="test", url="https://example.com", as_of="2026-01-01"),
            )
            for model, (window, output) in limits.items()
        ),
    )


# The default's window holds the history; the bound model's doesn't.
CATALOG = _catalog(
    model_a=(1_000_000, 2_000),
    model_b=(20_000, 500),
    model_c=(20_000, 500),
    model_d=(1_000_000, 2_000),
)


def _adaptive(compactor: ModelCompactor) -> AdaptiveCompactionContextPolicy:
    return AdaptiveCompactionContextPolicy(compactor=compactor, model_catalog=CATALOG)


def _by_turns(compactor: ModelCompactor) -> CheckpointCompactionContextPolicy:
    return CheckpointCompactionContextPolicy(
        compactor=compactor, max_user_turns=1, compact_after_messages=2
    )


def _app(
    broker: FakeBroker,
    policy=_by_turns,
    *,
    overflow: bool = False,
    edit_overflow: Callable[[CheckpointCompactionContextPolicy], None] | None = None,
    store: SessionStore | None = None,
    profile_policy: ExecutionProfilePolicy | None = None,
    default: str = DEFAULT,
    slot: bool = True,
    **compactor,
) -> tuple[CayuApp, _Provider]:
    app = CayuApp(
        enable_logging=False,
        model_slots=ModelSlots(broker),
        session_execution=SessionExecutionConfig(heartbeat_interval_seconds=0.5, lease_seconds=5),
        session_store=store,
        execution_profile_policy=profile_policy,
    )
    provider = _Provider()
    app.register_provider(provider, default=True)
    app.require_model("primary", default=default)
    spec = AgentSpec(name="assistant", model=default, provider_name="scripted")

    # As the generated projects build them: from the agent's own model.
    def build() -> ModelCompactor:
        return ModelCompactor(provider=provider, **{"model": spec.model, **compactor})

    overflow_policy: CheckpointCompactionContextPolicy | None = None
    if overflow:
        budgeting = _adaptive(build())
        overflow_policy = budgeting.checkpoint_policy(
            budgeting.resolve_agent_budget(spec, provider)
        )
        if edit_overflow is not None:
            edit_overflow(overflow_policy)
    app.register_agent(
        spec,
        model_slot="primary" if slot else None,
        context_policy=None if policy is None else policy(build()),
        context_overflow_policy=overflow_policy,
    )
    return app, provider


def _bound(model: str = BOUND) -> FakeBroker:
    broker = FakeBroker()
    broker.bind("primary", model)
    return broker


def _history(turns: int = 8, words: int = 1_200) -> list[Message]:
    return [
        message
        for turn in range(turns)
        for message in (
            Message.text("user", f"Question {turn}."),
            Message.text("assistant", "word " * words),
        )
    ]


async def _run(app: CayuApp, messages: list[Message], **fields):
    await app.start_model_slots()
    outcome = await run_to_completion(
        app,
        RunRequest(
            agent_name="assistant", messages=[*messages, Message.text("user", "Go.")], **fields
        ),
    )
    assert outcome.ok, outcome.error
    return outcome


async def _resume(app: CayuApp, session_id: str, **fields):
    outcome = await run_to_completion(
        app,
        ResumeRequest(
            session_id=session_id, **{"messages": [Message.text("user", "More.")], **fields}
        ),
    )
    assert outcome.ok, outcome.error
    return outcome


def _summary_models(outcome) -> set[str]:
    return {
        event.payload["requested_model"]
        for event in outcome.events
        if event.type is EventType.MODEL_COMPLETED
        and event.payload.get("purpose") == "context_compaction"
    }


@pytest.mark.parametrize(
    "policy", [_by_turns, _adaptive, lambda c: PlanContextPolicy(_adaptive(c))]
)
def test_automatic_compaction_asks_the_bound_model(policy):
    async def scenario():
        app, provider = _app(_bound(), policy)
        outcome = await _run(app, _history())
        assert set(provider.steps) == {BOUND}
        # The adaptive policy compacts at all only because it is sized for the bound model.
        assert provider.summaries and set(provider.summaries) == {BOUND}
        assert _summary_models(outcome) == {BOUND}
        await app.aclose()

    asyncio.run(scenario())


def test_explicit_compaction_asks_the_bound_model():
    async def scenario():
        app, provider = _app(
            _bound(),
            lambda c: CheckpointCompactionContextPolicy(
                compactor=c, max_user_turns=1, compact_after_messages=1_000
            ),
        )
        outcome = await _run(app, _history(3, 10))
        assert provider.summaries == []
        session = await app.session_store.load(outcome.session_id)
        transcript = await app.session_store.load_transcript(outcome.session_id)
        events = [
            event
            async for event in app.compact_session(
                CompactSessionRequest(
                    session_id=session.id,
                    idempotency_key="compact",
                    expected_run_epoch=session.run_epoch,
                    expected_transcript_cursor=len(transcript),
                )
            )
        ]
        assert any(event.type is EventType.CONTEXT_COMPACTION_COMPLETED for event in events)
        assert provider.summaries == [BOUND]
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("pinned", [False, True])
def test_overflow_compaction_fits_the_bound_models_window(pinned):
    async def scenario():
        app, provider = _app(_bound(), None, overflow=True, pin_model=pinned)
        provider.overflow_once = True
        outcome = await _run(app, _history(24))
        assert any(e.type is EventType.CONTEXT_OVERFLOW_DETECTED for e in outcome.events)
        assert provider.summaries
        assert set(provider.summaries) == {DEFAULT if pinned else BOUND}
        assert set(provider.steps) == {BOUND} and len(provider.steps) == 2
        # Registration budgeted the policy for the default's 1,000,000-token window, half of
        # which would keep far more than the bound model's 20,000 tokens.
        assert provider.sent_chars[0] > 80_000 > provider.sent_chars[1]
        await app.aclose()

    asyncio.run(scenario())


def test_an_overflow_policy_edited_before_registration_keeps_the_edits():
    async def scenario():
        def edit(policy: CheckpointCompactionContextPolicy) -> None:
            policy.compactor = ModelCompactor(provider=policy.compactor.provider, model=OTHER)
            policy.summary_prefix = "Edited prefix"

        app, provider = _app(_bound(), None, overflow=True, edit_overflow=edit)
        provider.overflow_once = True
        await _run(app, _history(24))
        assert set(provider.summaries) == {OTHER}
        assert provider.prefixed == [False, True]
        # Still sized for the bound model.
        assert provider.sent_chars[0] > 80_000 > provider.sent_chars[1]
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("compactor", [{"model": OTHER}, {"pin_model": True}])
def test_a_summary_model_named_on_purpose_is_kept(compactor):
    async def scenario():
        app, provider = _app(_bound(), **compactor)
        await _run(app, _history())
        assert set(provider.steps) == {BOUND}
        assert set(provider.summaries) == {compactor.get("model", DEFAULT)}
        await app.aclose()

    asyncio.run(scenario())


def test_without_a_slot_the_named_model_is_kept():
    async def scenario():
        app, provider = _app(_bound(), slot=False)
        await _run(app, _history(), target=ModelTarget(provider_name="scripted", model=BOUND))
        assert set(provider.steps) == {BOUND}
        assert set(provider.summaries) == {DEFAULT}
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("target", [("scripted", OTHER), ("backup", OTHER), ("backup", DEFAULT)])
def test_an_overflow_on_a_failover_candidate_never_summarizes_with_the_default(target):
    async def scenario():
        app, provider = _app(_bound(), None, overflow=True)
        backup = _Provider("backup")
        app.register_provider(backup)
        provider.unavailable = BOUND
        candidate = provider if target[0] == "scripted" else backup
        candidate.overflow_once = True
        await _run(
            app,
            _history(),
            retry_policy=RetryPolicy(max_attempts=1, initial_delay_s=0),
            failover=ModelFailoverPolicy(
                fallbacks=(ModelTarget(provider_name=target[0], model=target[1]),),
                max_total_attempts=3,
            ),
        )
        assert provider.steps + backup.steps == [BOUND, target[1], target[1]]
        # The compactor stays on its own provider: with the candidate's model when that is
        # the candidate's provider too, else with the session's.
        expected = target[1] if candidate is provider else BOUND
        assert provider.summaries and set(provider.summaries) == {expected}
        assert backup.summaries == []
        await app.aclose()

    asyncio.run(scenario())


def _followed(policy: ContextPolicy, *, provider: str = "scripted") -> ContextPolicy:
    return session_model_context_policy(
        policy,
        agent=AgentSpec(name="assistant", model=DEFAULT),
        request=AgentSpec(name="assistant", model=BOUND, provider_name=provider),
        provider=_Provider(provider),
        targets={provider: BOUND},
    )


def test_every_built_in_policy_and_compactor_that_holds_one_follows():
    def named() -> ModelCompactor:
        return ModelCompactor(provider=_Provider(), model=DEFAULT)

    triggered = UsageTriggeredContextPolicy(
        base_policy=DefaultContextPolicy(),
        triggered_policy=_by_turns(named()),
        min_input_tokens=10,
    )
    followed = _followed(PlanContextPolicy(triggered))
    assert followed.base_policy.triggered_policy.compactor.model == BOUND
    # The registered policies are left alone, for sessions on the agent's own model.
    assert triggered.triggered_policy.compactor.model == DEFAULT

    cached = PromptCacheCompactor(provider=_Provider(), fallback_compactor=named())
    assert _followed(_by_turns(cached)).compactor._fallback.model == BOUND

    kept = _by_turns(named())
    assert _followed(kept, provider="another") is kept
    untouched = _by_turns(TranscriptDigestCompactor())
    assert _followed(untouched) is untouched


def test_the_summary_reserve_is_the_session_models():
    def reserve(**options) -> int | None:
        policy = AdaptiveCompactionContextPolicy(
            compactor=ModelCompactor(provider=_Provider(), model=DEFAULT),
            **{"model_catalog": CATALOG, **options},
        )
        followed = _followed(policy)
        agent = AgentSpec(name="assistant", model=BOUND, provider_name="scripted")
        return followed.resolve_agent_budget(agent, _Provider()).summary_reserve_tokens

    assert reserve() == 500
    # A reserve the application chose stays, raised if this model can write more.
    assert reserve(reserved_summary_tokens=2_500) == 2_500
    longer = _catalog(model_a=(1_000_000, 2_000), model_b=(50_000, 4_000))
    assert reserve(model_catalog=longer, reserved_summary_tokens=2_500) == 4_000
    # Nothing says how much an unlisted model can write.
    unlisted = {"model_catalog": _catalog(model_a=(1_000_000, 2_000))}
    fallback = {"fallback_context_window": 50_000, "fallback_max_output_tokens": 3_000}
    assert reserve(**unlisted, **fallback) == 3_000
    # Not what the default can write, for a model with a known window only.
    windowed = CATALOG.model_copy(
        update={
            "models": tuple(
                info.model_copy(update={"max_output_tokens": None}) if info.model == BOUND else info
                for info in CATALOG.models
            )
        }
    )
    with pytest.raises(UnknownModelCapacityError):
        reserve(model_catalog=windowed)
    with pytest.raises(UnknownModelCapacityError):
        reserve(**unlisted)


class _ServingProvider(_Provider):
    serves_model_limits = True

    async def served_model_catalog(self) -> ModelCatalog:
        return _catalog(model_b=(100_000, 8_000))


def test_the_first_request_reserves_the_served_summary_limit():
    async def scenario():
        policy = AdaptiveCompactionContextPolicy(
            compactor=ModelCompactor(provider=_ServingProvider(), model=DEFAULT),
            reserved_summary_tokens=2_000,
        )
        followed = _followed(policy)
        session = await InMemorySessionStore().create(
            RunRequest(agent_name="assistant", messages=[]),
            identity=SessionIdentity(provider_name="scripted", model=BOUND),
        )
        request = ContextRequest(
            session=session,
            agent=AgentSpec(name="assistant", model=BOUND, provider_name="scripted"),
            messages=[Message.text("user", "Hello.")],
            step=1,
        )
        assert (await followed.aresolve_budget(request)).summary_reserve_tokens == 8_000
        # The identity still holds what was configured, for this copy and later ones.
        for copy in (followed, _followed(policy)):
            assert copy.configuration_material()["summary_reserve_tokens"] == 2_000

    asyncio.run(scenario())


async def _component(app: CayuApp, session_id: str, component):
    session = await app.session_store.load(session_id)
    profile = execution_profile_from_session_metadata(session.metadata)
    assert profile is not None
    return profile.component(component)


def test_the_identity_names_the_sessions_model_not_the_default():
    """A bound session's identity is that of an agent whose own model is the bound one."""

    async def scenario():
        found = []
        for broker, default_model in (
            (_bound(), DEFAULT),
            (FakeBroker(), BOUND),
            (FakeBroker(), DEFAULT),
        ):
            app, _ = _app(broker, _adaptive, default=default_model, overflow=True)
            outcome = await _run(app, _history(1, 1))
            found.append(
                [await _component(app, outcome.session_id, c) for c in (COMPACTION, SELECTION)]
            )
            await app.aclose()
        bound, native, default = found
        assert bound == native
        assert bound[0] != default[0] and bound[1] != default[1]

    asyncio.run(scenario())


@pytest.mark.parametrize("later_default", ["model-d", BOUND])
def test_a_later_binding_and_default_leave_a_session_its_model(later_default):
    async def scenario():
        store = InMemorySessionStore()
        app, _ = _app(_bound(), _adaptive, store=store, overflow=True)
        outcome = await _run(app, _history(1, 1))

        # A redeploy with another default, after the slot was bound to another model.
        app, provider = _app(
            _bound(OTHER), _adaptive, store=store, default=later_default, overflow=True
        )
        await app.start_model_slots()
        await _resume(
            app, outcome.session_id, messages=[Message.text("user", "word " * 1_200)] * 12
        )
        assert set(provider.steps) == {BOUND}
        assert provider.summaries and set(provider.summaries) == {BOUND}
        await app.aclose()

    asyncio.run(scenario())


def test_an_explicit_model_switch_moves_summaries_without_a_policy():
    async def scenario():
        app, provider = _app(_bound())
        outcome = await _run(app, _history(1, 1))
        provider.summaries.clear()
        await _resume(
            app,
            outcome.session_id,
            target=ModelTarget(provider_name="scripted", model=OTHER),
        )
        assert provider.steps[-1] == OTHER
        assert set(provider.summaries) == {OTHER}
        await app.aclose()

    asyncio.run(scenario())


def test_a_crash_during_a_summary_recovers_on_the_same_model(tmp_path):
    async def scenario():
        live, copied = tmp_path / "live.db", tmp_path / "crashed.db"
        app, provider = _app(_bound(), store=SQLiteSessionStore(live))
        provider.block_summary = asyncio.Event()
        await app.start_model_slots()
        running = asyncio.create_task(
            _run(app, _history(), session_id="crashed"),
        )
        await asyncio.wait_for(provider.block_summary.wait(), 30)
        assert provider.summaries == [BOUND]
        # What a process that died here leaves behind.
        with sqlite3.connect(live) as source, sqlite3.connect(copied) as target:
            source.backup(target)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        await app.aclose()

        # Meanwhile the slot was bound to another model.
        app, provider = _app(_bound(OTHER), store=SQLiteSessionStore(copied))
        await app.start_model_slots()
        async with asyncio.timeout(30):
            while (await app.inspect_session_execution("crashed")).state != "owner_lost":
                await asyncio.sleep(0.1)
        await app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert (await app.session_store.load("crashed")).status is SessionStatus.INTERRUPTED
        assert provider.summaries == []
        await _resume(app, "crashed")
        assert set(provider.steps) == {BOUND}
        assert provider.summaries and set(provider.summaries) == {BOUND}
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("bound", [True, False])
def test_a_session_from_before_the_upgrade_adopts_the_change_only_if_it_ran_on_another_model(
    monkeypatch, bound
):
    async def scenario():
        store = InMemorySessionStore()
        broker = _bound() if bound else FakeBroker()
        with monkeypatch.context() as patch:
            # Before: the registered policies, whatever model the session had.
            patch.setattr(
                RegisteredAgentState,
                "session_context_policies",
                lambda self, **_: (self.context_policy, self.context_overflow_policy),
            )
            app, _ = _app(broker, store=store)
            outcome = await _run(app, _history(1, 1))

        app, provider = _app(broker, store=store)
        await app.start_model_slots()
        if not bound:
            await _resume(app, outcome.session_id)
            return
        refused = await run_to_completion(
            app,
            ResumeRequest(session_id=outcome.session_id, messages=[Message.text("user", "More.")]),
        )
        assert not refused.ok
        assert "execution profile changed in: context_compaction." in (refused.error or "")
        assert provider.steps == provider.summaries == []

        app, provider = _app(broker, store=store, profile_policy=RecordingAdoptionPolicy())
        await _resume(
            app,
            outcome.session_id,
            profile_adoption=ExecutionProfileAdoptionIntent(
                idempotency_key="adopt",
                requested_by=ResolutionActor(
                    subject="operator", source=ResolutionActorSource.SYSTEM
                ),
                reason="Summaries follow the session's model.",
            ),
        )
        assert set(provider.summaries) == {BOUND}
        await _resume(app, outcome.session_id)
        await app.aclose()

    asyncio.run(scenario())
