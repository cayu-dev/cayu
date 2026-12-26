"""A producer runs in an environment that a factory without an allocation scope makes."""

import pytest
from tests.core.test_participant_identity import CONTEXT
from tests.core.test_prepared_admission_public import native_stores as native_stores
from tests.core.test_producer_unsaved_workspace import ANSWER, answering_producer

from cayu import CayuApp
from cayu.approvals import UserInputResponse
from cayu.environments import Environment
from cayu.environments.factory import (
    EnvironmentFactory,
    EnvironmentFactoryOperation,
    EnvironmentFactoryResult,
)
from cayu.environments.local_workspace import LocalWorkspaceEnvironmentFactory
from cayu.events import EventType
from cayu.providers.base import ModelStreamEvent
from cayu.sessions.event_queries import EventQuery
from cayu.tools.user_input import UserInputTool


class PlainFactory(EnvironmentFactory):
    def __init__(self, spec):
        self.spec = spec

    async def create(self, request):
        return EnvironmentFactoryResult(
            environment=Environment(self.spec), reconnect_metadata={"place": "one"}
        )


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["plain", "local_workspace"])
async def test_producer_answers_after_a_pause_in_a_factory_environment(
    native_stores, monkeypatch, tmp_path, kind
):
    operations = []

    def register_factory(app, environment, *, default):
        # The shared scenario registers a fixed environment; make it with a factory.
        if kind == "plain":
            factory = PlainFactory(environment.spec)
        else:
            factory = LocalWorkspaceEnvironmentFactory(
                allowed_roots=[tmp_path], root_from_request=lambda request: tmp_path
            )
        create = factory.create

        async def observed(request):
            assert factory.allocation_scope(request) is None
            operations.append(request.operation)
            return await create(request)

        factory.create = observed
        app.register_environment_factory(environment.spec, factory, default=default)

    monkeypatch.setattr(CayuApp, "register_environment", register_factory)
    question = ModelStreamEvent.tool_call(
        name="ask_user", id="question", arguments={"question": "Continue?"}
    )
    app, _, session, _, command, execute = await answering_producer(
        native_stores,
        monkeypatch,
        None,
        provider_events=((question, ModelStreamEvent.completed()), ANSWER),
        tools=(UserInputTool(),),
    )
    await execute()
    pending = await native_stores[1].query_events(
        EventQuery(session_id=session.id, event_types=(EventType.SESSION_AWAITING_USER_INPUT,))
    )
    assert len(pending) == 1
    assert operations == [EnvironmentFactoryOperation.CREATE]

    events = [
        event.type
        async for event in app.resolve_user_input(
            UserInputResponse(
                session_id=session.id, input_id=pending[0].event.payload["input_id"], answer="yes"
            ),
            context=CONTEXT,
        )
    ]
    assert events[-1] is EventType.SESSION_COMPLETED
    assert operations == [
        EnvironmentFactoryOperation.CREATE,
        EnvironmentFactoryOperation.RECONNECT,
    ]
    completion = await app.retain_producer_completion(command, context=CONTEXT)
    assert completion.output.disposition == "answer"
