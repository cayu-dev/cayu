"""One participant source session with real turns, published, selected and forked."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

from tests.core.test_participant_identity import CONTEXT, app, create, registration

from cayu.agents import AgentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions._model_completion_publication import model_step_publication_from_checkpoint
from cayu.sessions.context_views import (
    ContextViewLimits,
    ContextViewOwnershipRequest,
    ContextViewPublicationRequest,
    ContextViewSelectionRequest,
    ParticipantSessionCreationRequest,
    ParticipantSessionExecutionRequest,
    RecipientSessionCreationRequest,
)
from cayu.sessions.requests import ResumeRequest, RunRequest
from cayu.tools import Tool, ToolResult, ToolSpec


def says(text):
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def calls(call_id, query):
    return [
        ModelStreamEvent.tool_call(id=call_id, name="lookup", arguments={"query": query}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


class Lookup(Tool):
    spec = ToolSpec(
        name="lookup",
        description="Look something up.",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:fork-history-lookup", behavior_version="1", implementation_version="1"
        ),
    )

    async def run(self, ctx, args):
        return ToolResult(content=f"found {args['query']}")


def open_stores(backend, tmp_path, dsn):
    if backend == "memory":
        from cayu.collaboration.memory import InMemoryCollaborationStore
        from cayu.sessions.memory import InMemorySessionStore

        return InMemorySessionStore(), InMemoryCollaborationStore()
    if backend == "sqlite":
        from cayu.storage.collaboration_sqlite import SQLiteCollaborationStore
        from cayu.storage.sqlite import SQLiteSessionStore

        return (
            SQLiteSessionStore(tmp_path / "history.sqlite"),
            SQLiteCollaborationStore(tmp_path / "history-collaboration.sqlite"),
        )
    from cayu.storage.collaboration_postgres import PostgresCollaborationStore
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.postgres import PostgresSessionStore

    return (
        PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE),
        PostgresCollaborationStore(dsn, schema_mode=SchemaMode.CREATE),
    )


class Source:
    """Drive one source session and the forks made from it."""

    def __init__(
        self,
        sessions,
        collaboration,
        script,
        *,
        context_policy=None,
        context_overflow_policy=None,
        system_prompt="Source instructions.",
        **app_options,
    ):
        self.sessions, self.collaboration = sessions, collaboration
        self.registration = registration()
        self.provider = (
            ScriptedModelProvider(response_factory=script)
            if callable(script)
            else ScriptedModelProvider(script)
        )
        self.context_policy = context_policy
        self.context_overflow_policy = context_overflow_policy
        self.system_prompt = system_prompt
        self.app_options = app_options
        self.application = self.new_application()
        self.participant = None
        self.session = None

    def new_application(self, sessions=None, collaboration=None):
        value = app(
            collaboration or self.collaboration,
            self.registration,
            session_store=sessions or self.sessions,
            **self.app_options,
        )
        value.register_provider(self.provider, default=True)
        value.register_agent(
            AgentSpec(name="reviewer", model="model", system_prompt=self.system_prompt),
            tools=[Lookup()],
            context_overflow_policy=self.context_overflow_policy,
            **({} if self.context_policy is None else {"context_policy": self.context_policy}),
        )
        return value

    async def start(self, text="first question", **run):
        initialized = await self.application.initialize_collaboration()
        _, created = await create(self.application, initialized)
        self.participant = created.participants[0].reference
        creation = ParticipantSessionCreationRequest(
            RunRequest(agent_name="reviewer", messages=[Message.text("user", text)], **run),
            "source",
        )
        self.session, _ = await self.application.create_participant_session(
            creation, participant=self.participant, context=CONTEXT
        )
        return await self.execute(creation.request, self.session, "source-run")

    async def execute(self, request, session, key, application=None):
        execution = ParticipantSessionExecutionRequest(
            request=request.model_copy(update={"session_id": session.id}),
            session_instance_id=session.instance_id,
            execution_key=key,
        )
        return [
            event
            async for event in (application or self.application).execute_participant_session(
                execution, participant=self.participant, context=CONTEXT
            )
        ]

    async def resume(self, text, **options):
        return [
            event
            async for event in self.application.resume(
                ResumeRequest(
                    session_id=self.session.id, messages=[Message.text("user", text)], **options
                ),
                context=CONTEXT,
            )
        ]

    async def append(self, *messages):
        await self.sessions.append_transcript_messages(
            self.session.id, list(messages), interaction_id=None
        )

    async def publication(self, schema, key="view", **changes):
        pointer = model_step_publication_from_checkpoint(
            await self.sessions.load_checkpoint(self.session.id)
        )
        completion = next(
            event
            for event in await self.sessions.load_events(self.session.id)
            if event.id == pointer.completion_event_id
        )
        return ContextViewPublicationRequest(
            **{
                "source_session_id": self.session.id,
                "source_session_instance_id": self.session.instance_id,
                "view_id": key,
                "interaction_id": completion.interaction_id,
                "boundary_id": pointer.logical_step_id,
                "publication_key": "publish-" + key,
                "projection_schema": schema,
                **changes,
            }
        )

    async def publish(self, schema, key="view", application=None, **changes):
        return await (application or self.application).publish_completed_context_view(
            await self.publication(schema, key, **changes),
            participant=self.participant,
            context=CONTEXT,
        )

    async def select(self, manifest, key="selection", limits=None, application=None):
        return await (application or self.application).select_context_view(
            ContextViewSelectionRequest(
                source_owner=self.participant.owner,
                source_session_id=self.session.id,
                source_session_instance_id=self.session.instance_id,
                selector="exact",
                exact_view_id=manifest.view_id,
                projection_schema=manifest.projection_schema,
                extension_set_commitment=manifest.extension_set_commitment,
                limits=limits or ContextViewLimits(),
                selection_key=key,
            ),
            participant=self.participant,
            context=CONTEXT,
        )

    async def transition(self, selected, operation):
        owner = {} if operation == "release" else {"destination_owner": self.participant.owner}
        return await self.application.transition_context_view_ownership(
            ContextViewOwnershipRequest(
                selection_key=selected.selection_key,
                view_id=selected.view.view_id,
                pin_commitment=selected.pin_commitment,
                expected_state=selected.state,
                expected_revision=selected.ownership_revision,
                operation=operation,
                current_owner=self.participant.owner,
                operation_key=f"{operation}-{selected.selection_key}",
                **owner,
            ),
            participant=self.participant,
            destination_participant=None if operation == "release" else self.participant,
            context=CONTEXT,
        )

    async def fork_request(self, manifest, *messages, key="fork"):
        adopted = await self.transition(await self.select(manifest, "select-" + key), "adopt")
        return RecipientSessionCreationRequest(
            request=RunRequest(
                agent_name="reviewer",
                messages=list(messages) or [Message.text("user", "fork question")],
            ),
            creation_key=key,
            recipient=self.participant,
            mode="fork",
            selected_view=adopted,
        )

    async def fork(self, manifest, *messages, key="fork"):
        creation = await self.fork_request(manifest, *messages, key=key)
        session, receipt = await self.application.create_recipient_session(
            creation, context=CONTEXT
        )
        return creation, session, receipt

    def last_request_text(self):
        return json.dumps(
            [message.model_dump(mode="json") for message in self.provider.requests[-1].messages]
        )


@asynccontextmanager
async def source(backend, tmp_path, dsn, script, **options):
    sessions, collaboration = open_stores(backend, tmp_path, dsn)
    try:
        yield Source(sessions, collaboration, script, **options)
    finally:
        if backend != "memory":
            await sessions.close()
            await collaboration.close()
