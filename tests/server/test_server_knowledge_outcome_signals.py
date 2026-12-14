"""A failed evaluation of a session's work counts as rejected work when turned on."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from tests.server.test_server_captured_evaluations import _captured_draft
from tests.server.test_server_eval_session_additions import _destination, _review
from tests.server.test_server_evals import _execution_profile_revision
from tests.server.test_server_evaluation_promotion import (
    _AUTH_HEADERS,
    _SESSION_ID,
    _authenticate,
    _PromotionProvider,
)

from cayu import AgentSpec, CayuApp, Event, EventType, Message, RunRequest
from cayu.knowledge import outcome_signals
from cayu.knowledge.outcome_signals import EVAL_FAILED_KIND, KnowledgeOutcomeSignals
from cayu.knowledge.outcomes import knowledge_outcomes
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.project_control_plane import (
    ProjectControlPlaneAccess,
    _create_project_control_plane_context,
)
from cayu.server import DashboardConfig, ServerApiConfig, ServerConfig, create_server
from cayu.storage.evals_sqlite import SQLiteEvalStore

GUIDANCE = KnowledgeRevisionRef(entry_id="discount-guidance", revision=1)
_URL = f"/api/evals/sessions/{_SESSION_ID}/additions"
# The seeded run completes, so expecting it to have failed fails the evaluation.
_FAILING = [{"kind": "root_status", "id": "finished", "expected": "failed"}]
_PASSING = [{"kind": "root_status", "id": "finished", "expected": "completed"}]


async def _seed(signals: KnowledgeOutcomeSignals | None, shown: bool) -> CayuApp:
    app = CayuApp(enable_logging=False, knowledge_outcome_signals=signals)
    app.register_provider(_PromotionProvider(), default=True)
    app.register_agent(AgentSpec(name="assistant", model="promotion-model"))
    request = RunRequest(
        agent_name="assistant",
        session_id=_SESSION_ID,
        messages=[Message.text("user", "promote this completed run")],
    )
    async for _ in app.run(request):
        pass
    if shown:
        # What a read of the guidance records.
        await app.emit_event(
            Event(
                type=EventType.KNOWLEDGE_LOOKUP,
                session_id=_SESSION_ID,
                payload={
                    "namespace": "default",
                    "entry_ids": [],
                    "shown_ids": [GUIDANCE.entry_id],
                    "shown_revisions": [GUIDANCE.revision],
                    "shown_as": ["text"],
                },
            )
        )
    return app


@pytest.fixture
def signal_server(tmp_path):
    contexts = []

    def build(signals: KnowledgeOutcomeSignals | None, *, shown: bool = True):
        store = SQLiteEvalStore(tmp_path / f"signals-{len(contexts)}.db")
        context = _create_project_control_plane_context(
            project_root=Path(__file__).resolve().parents[2],
            project_id="outcome-signal-contract",
            eval_store=store,
            store_backend="sqlite",
            store_source="project",
            access=ProjectControlPlaneAccess.AUTHENTICATED_PRODUCTION,
        )
        contexts.append(context)
        app = asyncio.run(_seed(signals, shown))
        server = create_server(
            app,
            config=ServerConfig.protected(
                _authenticate,
                api=ServerApiConfig(path="/api"),
                dashboard=DashboardConfig(enabled=False),
            ),
            project_context=context,
        )
        return app, server

    yield build
    for context in contexts:
        asyncio.run(context.close())


def _outcomes(client: TestClient, app: CayuApp) -> list:
    # Read on the server's loop, which keeps using the store in the background. A read
    # from a loop of its own can wait on the store's lock and never be woken.
    assert client.portal is not None
    return client.portal.call(knowledge_outcomes, app.session_store)


def _score(client: TestClient, selector: str, assertions: list, key: str) -> dict:
    body, _ = _review(client, selector, mode="score", assertions=assertions)
    saved = client.post(_URL, headers={**_AUTH_HEADERS, "Idempotency-Key": key}, json=body)
    assert saved.status_code == 201, saved.text
    return saved.json()


def test_a_failed_score_counts_once_and_its_replay_records_what_the_first_try_could_not(
    signal_server, monkeypatch
) -> None:
    app, server = signal_server(KnowledgeOutcomeSignals(failed_evals=True))
    record = outcome_signals.record_failed_eval
    attempts = []

    async def fail_once(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("the session store is away")
        return await record(*args, **kwargs)

    monkeypatch.setattr(outcome_signals, "record_failed_eval", fail_once)
    with TestClient(server) as client:
        # Saving the capture scores it with its own assertions, which pass.
        selector, _ = _destination(client, "corpus")
        _score(client, selector, _PASSING, "passing")
        assert _outcomes(client, app) == []
        attempts.clear()
        # The result is saved even though its outcome could not be recorded.
        receipt = _score(client, selector, _FAILING, "failing")
        assert _outcomes(client, app) == []
        assert _score(client, selector, _FAILING, "failing") == receipt
        [outcome] = _outcomes(client, app)
        assert outcome.kind == EVAL_FAILED_KIND
        assert (outcome.session_id, outcome.refs) == (_SESSION_ID, (GUIDANCE,))
        assert outcome.signal is not None
        assert outcome.signal.eval_result == receipt["plan"]["captured_result_revision"]
        _score(client, selector, _FAILING, "failing-again")
        assert _outcomes(client, app) == [outcome]


def test_unchanged_work_evaluated_through_every_route_is_one_outcome(signal_server) -> None:
    app, server = signal_server(KnowledgeOutcomeSignals(failed_evals=True))
    preview_url = f"/api/evals/sessions/{_SESSION_ID}/evaluation/preview"

    def failing(client: TestClient, expected: str) -> dict:
        initial = client.post(preview_url, headers=_AUTH_HEADERS, json={})
        assert initial.status_code == 200, initial.text
        draft = _captured_draft(initial.json()["candidate"])
        draft["case"]["assertions"].append(
            {"id": "answer-text", "kind": "final_output_contains", "expected": expected}
        )
        edited = client.post(preview_url, headers=_AUTH_HEADERS, json={"draft": draft})
        assert edited.status_code == 200, edited.text
        assert edited.json()["captured_score"]["status"] == "failed"
        return edited.json()["candidate"]

    with TestClient(server) as client:
        candidate = failing(client, "a refund")
        # A preview stores nothing, so it is no evaluation yet.
        assert _outcomes(client, app) == []
        launched = client.post(
            f"/api/evals/sessions/{_SESSION_ID}/evaluation/launch",
            headers={**_AUTH_HEADERS, "Idempotency-Key": "launch-one"},
            json={
                "expected_candidate_revision": candidate["revision"],
                "candidate": candidate,
                "expected_execution_profile_revision": _execution_profile_revision(
                    client, candidate["target_key"]
                ),
                "trial_request": {"trials": 1, "timeout_seconds": 30},
                "max_concurrency": 1,
                "max_steps": 3,
            },
        )
        assert launched.status_code == 202, launched.text
        [outcome] = _outcomes(client, app)
        assert outcome.kind == EVAL_FAILED_KIND and outcome.refs == (GUIDANCE,)
        assert outcome.signal is not None
        assert outcome.signal.eval_result == launched.json()["captured"]["record"]["revision"]
        # Edited and saved, and scored into a suite: other results of the same work.
        edited = failing(client, "a discount")
        saved = client.post(
            f"/api/evals/sessions/{_SESSION_ID}/evaluation/save",
            headers=_AUTH_HEADERS,
            json={"expected_candidate_revision": edited["revision"], "candidate": edited},
        )
        assert saved.status_code == 201, saved.text
        selector, _ = _destination(client, "corpus")
        _score(client, selector, _FAILING, "failing")
        assert _outcomes(client, app) == [outcome]


@pytest.mark.parametrize(
    ("signals", "shown"),
    [(None, True), (KnowledgeOutcomeSignals(failed_evals=True), False)],
)
def test_a_failed_evaluation_records_nothing_when_off_or_nothing_was_shown(
    signal_server, signals, shown
) -> None:
    app, server = signal_server(signals, shown=shown)
    with TestClient(server) as client:
        selector, _ = _destination(client, "corpus")
        _score(client, selector, _FAILING, "failing")
        assert _outcomes(client, app) == []
