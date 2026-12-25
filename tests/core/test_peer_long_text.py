"""Peer text that does not fit its contract, named by digest and passed beside it."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from uuid import uuid4

import pytest
from tests.core._execution_profile_fixtures import versioned_test_provider_identity
from tests.core.external_content_support import overwrite_bodies
from tests.core.test_participant_identity import CONTEXT, app, create, registration
from tests.core.test_peer_content import (
    QualificationPeerExposurePolicy,
    QualifiedPeerProvider,
    _delivery_request,
    _payload,
)
from tests.core.test_session_creation_fence import _collaboration_factory, _store_factory
from tests.core.test_targeted_tool_grants import _codec

from cayu.agents import AgentSpec
from cayu.collaboration._contracts import MAX_ENVELOPE_BYTES, MAX_EXCHANGED_TEXT_BYTES
from cayu.collaboration.exports import (
    ExportLimits,
    SessionExportDenied,
    SessionExportRegistration,
)
from cayu.collaboration.peer_content import (
    PeerContentConflict,
    PeerContentReference,
    PeerContentUnavailable,
    projected_peer_texts,
)
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.sessions._external_content import ExternalContentUnavailable
from cayu.sessions.context_views import (
    ParticipantSessionCreationRequest,
    ParticipantSessionExecutionRequest,
)
from cayu.sessions.invocation import InvocationOriginClaim
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.vaults.redaction import SecretRedactor

pytestmark = pytest.mark.anyio
TEXT = 'finding: "é\n\x01' * 9_000


class RestartableProvider(QualifiedPeerProvider):
    @property
    def execution_profile_identity(self):
        return versioned_test_provider_identity(self)


class Case:
    def __init__(self, factory, collaboration):
        self.factory, self.collaboration = factory, collaboration
        self.policy = QualificationPeerExposurePolicy()
        self.config = registration()
        self.stores = []
        self.provider = RestartableProvider(
            [[ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]]
        )
        # The PostgreSQL database is shared, and these keys are unique in it.
        self.run = uuid4().hex

    async def open(self, **options):
        store = self.factory()
        self.stores.append(store)
        result = app(
            self.collaboration,
            self.config,
            session_store=store,
            **options,
            session_exports=SessionExportRegistration(
                owner=self.policy.ref.owner,
                policy=self.policy,
                projectors=(),
                limits=ExportLimits(max_exports=8, max_pending=4, max_retained_bytes=65536),
            ),
        )
        result.register_provider(self.provider, default=True)
        result.register_agent(AgentSpec(name="reviewer", model="model"))
        self.initialized = await result.initialize_collaboration()
        self.app, self.store = result, store
        return result

    async def participant(self, key):
        _, record = await create(self.app, self.initialized, key=f"{key}-{self.run}")
        participant = record.participants[0].reference
        self.target_request = RunRequest(
            agent_name="reviewer",
            messages=[Message.text("user", key)],
            invocation_origin=InvocationOriginClaim(subject=CONTEXT.principal),
        )
        session, _ = await self.app.create_participant_session(
            ParticipantSessionCreationRequest(
                request=self.target_request,
                creation_key=f"{key}-{self.run}",
            ),
            participant=participant,
            context=CONTEXT,
        )
        return participant, session

    def delivery(self, suffix, *, text=TEXT, pending=True):
        value = _delivery_request(
            source=self.source,
            target=self.target,
            sender=self.sender,
            consumer=self.consumer,
            suffix=f"{suffix}-{self.run}",
            payload=PeerContentReference.of(text),
        )
        self.policy.allowed_receipts.add(value.occurrence.producer_receipt_id)
        if pending:
            # A cursor the target has not reached yet keeps the append pending.
            value = value.model_copy(
                update={
                    "attempt_key": value.attempt_key.model_copy(
                        update={"target_transcript_cursor": 1}
                    )
                }
            )
        return value

    async def kept(self, delivery):
        return await self.store.load_external_content(
            "peer_content", delivery.operation_key, delivery.occurrence.payload.content
        )


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def case(request, tmp_path):
    collaboration = _collaboration_factory(request.param, tmp_path, request)()
    value = Case(_store_factory(request.param, tmp_path, request, codec=_codec()), collaboration)
    value.kind = request.param
    await value.open()
    value.sender, value.source = await value.participant("source")
    value.consumer, value.target = await value.participant("target")
    try:
        yield value
    finally:
        if request.param != "memory":
            for store in value.stores:
                await store.close()
            await collaboration.close()


async def queued(case):
    await case.store.deliver_queued_session_messages(case.target.id, include_on_idle=True)
    return [
        part.text
        for message in await case.store.load_transcript(case.target.id)
        for part in message.content
        if part.type == "peer_content"
    ]


async def test_delivered_text_is_exact_and_not_kept_twice(case):
    delivery = case.delivery("now", pending=False)
    assert len(delivery.model_dump_json()) < MAX_ENVELOPE_BYTES
    receipt = await case.app.append_peer_content(delivery, context=CONTEXT, text=TEXT)
    assert receipt.status == "appended"
    # A replay needs no text, and nothing was kept beside the delivered copy.
    replay = await case.app.append_peer_content(delivery, context=CONTEXT)
    assert replay.replayed and replay.model_copy(update={"replayed": False}) == receipt
    with pytest.raises(ExternalContentUnavailable):
        await case.kept(delivery)
    await case.store.update_status(case.target.id, SessionStatus.RUNNING)
    assert await queued(case) == [TEXT]


async def test_pending_text_survives_restart_and_belongs_to_the_sender(case):
    delivery = case.delivery("later")
    with pytest.raises(PeerContentUnavailable):
        await case.app.append_peer_content(delivery, context=CONTEXT)
    assert await case.store.read_peer_content(delivery.append_key) is None
    for _ in range(2):
        receipt = await case.app.append_peer_content(delivery, context=CONTEXT, text=TEXT)
        assert receipt.status == "pending"
    if case.kind != "memory":
        await case.store.close()
        case.stores.remove(case.store)
        await case.open()
    assert (await case.app.append_peer_content(delivery, context=CONTEXT)).status == "pending"
    case.policy.revoked = True
    with pytest.raises(SessionExportDenied):
        await case.app.append_peer_content(delivery, context=CONTEXT)
    case.policy.revoked = False
    serviced = await case.app.service_pending_peer_content(case.target.id, context=CONTEXT)
    assert [item.status for item in serviced] == ["appended"]
    with pytest.raises(ExternalContentUnavailable):
        await case.kept(delivery)


async def test_undelivered_text_ends_with_exclusion_or_its_sender(case):
    excluded, orphaned = case.delivery("excluded"), case.delivery("orphaned")
    for delivery in (excluded, orphaned):
        await case.app.append_peer_content(delivery, context=CONTEXT, text=TEXT)
        await case.kept(delivery)
    result = await case.app.exclude_peer_content(excluded, reason="withdrawn", context=CONTEXT)
    assert result.status == "excluded"
    with pytest.raises(ExternalContentUnavailable):
        await case.kept(excluded)
    # Deleting the target leaves the sender's text with the sender.
    await case.store.delete_session(case.target.id)
    await case.kept(orphaned)
    await case.store.delete_session(case.source.id)
    with pytest.raises(ExternalContentUnavailable):
        await case.kept(orphaned)
    final = await case.app.append_peer_content(orphaned, context=CONTEXT)
    assert (final.status, final.reason) == ("excluded", "source_or_target_unavailable")


@pytest.mark.parametrize("body", [None, '{"text":"finding"}'], ids=["missing", "changed"])
async def test_damaged_pending_text_is_never_delivered(case, body):
    delivery = case.delivery("damaged")
    await case.app.append_peer_content(delivery, context=CONTEXT, text=TEXT)
    assert await overwrite_bodies(case.store, body, case.source.id) == 1
    with pytest.raises(PeerContentUnavailable):
        await case.app.service_pending_peer_content(case.target.id, context=CONTEXT)
    assert (await case.store.read_peer_content(delivery.append_key)).status == "pending"
    # The sender can supply the same text again.
    if body is None:
        await case.app.append_peer_content(delivery, context=CONTEXT, text=TEXT)
        [receipt] = await case.app.service_pending_peer_content(case.target.id, context=CONTEXT)
        assert receipt.status == "appended"


async def test_append_accepts_only_the_named_text(case):
    delivery = case.delivery("other", pending=False)
    with pytest.raises(PeerContentUnavailable):
        await case.app.append_peer_content(delivery, context=CONTEXT, text=TEXT + "x")
    inline = _delivery_request(
        source=case.source,
        target=case.target,
        sender=case.sender,
        consumer=case.consumer,
        suffix=f"inline-{case.run}",
    )
    case.policy.allowed_receipts.add(inline.occurrence.producer_receipt_id)
    with pytest.raises(PeerContentConflict):
        await case.app.append_peer_content(inline, context=CONTEXT, text="other")
    assert (await case.app.append_peer_content(inline, context=CONTEXT)).status == "appended"


@pytest.mark.parametrize("character", ["x", '"', "\x01", "é"])
def test_reference_limit_and_commitment(character):
    whole = character * (MAX_EXCHANGED_TEXT_BYTES // len(character.encode()))
    reference = PeerContentReference.of(whole)
    assert reference.require_text(whole) == whole
    for other in (whole[:-1], whole[:-1] + "y", None):
        with pytest.raises(PeerContentUnavailable):
            reference.require_text(other)
    with pytest.raises(ValueError, match="byte limit"):
        PeerContentReference.of(whole + "x")
    # A host computes one digest for a text, however it is carried.
    assert PeerContentReference.of("finding").content_sha256 == _payload().content_sha256


def test_released_reference_is_only_the_items_own_text():
    from types import SimpleNamespace

    reference = PeerContentReference.of(TEXT)
    item = SimpleNamespace(occurrence=SimpleNamespace(payload=reference))
    other = PeerContentReference.of(TEXT + "x")
    assert projected_peer_texts((reference,), [item], [TEXT]) == (TEXT,)
    assert projected_peer_texts((_payload(),), [item], [TEXT]) == ("finding",)
    assert projected_peer_texts((reference,), [item], [TEXT + "x"]) is None
    assert projected_peer_texts((reference,), [item], [None]) is None
    assert projected_peer_texts((other,), [item], [TEXT + "x"]) is None
    assert projected_peer_texts((), [item], [TEXT]) is None


@pytest.mark.parametrize("changed", [False, True], ids=["delivered", "changed"])
async def test_text_is_checked_as_delivered_and_disclosed_redacted(case, monkeypatch, changed):
    secret = "finding-canary"
    text = f"before {secret} after " * 4_000
    delivery = case.delivery("redacted", text=text, pending=False)
    await case.app.append_peer_content(delivery, context=CONTEXT, text=text)
    # The recipient restarts and now knows part of the delivered text as a secret.
    if case.kind != "memory":
        await case.store.close()
        case.stores.remove(case.store)
    await case.open(secret_redactor=SecretRedactor(secret))
    if changed:
        load = case.store.load_transcript

        async def load_changed(*args, **kwargs):
            return [
                message.model_copy(
                    update={
                        "content": tuple(
                            part.model_copy(update={"text": part.text + "!"})
                            if part.type == "peer_content"
                            else part
                            for part in message.content
                        )
                    }
                )
                for message in await load(*args, **kwargs)
            ]

        monkeypatch.setattr(case.store, "load_transcript", load_changed)
    events = [
        event
        async for event in case.app.execute_participant_session(
            ParticipantSessionExecutionRequest(
                request=case.target_request.model_copy(update={"session_id": case.target.id}),
                session_instance_id=case.target.instance_id,
                execution_key=f"redacted-{case.run}",
            ),
            participant=case.consumer,
            context=CONTEXT,
        )
    ]
    if changed:
        assert events[-1].type is EventType.SESSION_FAILED
        assert events[-1].payload["error_type"] == "PeerContentUnavailable"
        assert case.provider.requests == []
        return
    assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
    [request] = case.provider.requests
    [disclosed] = [
        part.text
        for message in request.messages
        for part in message.content
        if part.type == "peer_content"
    ]
    assert disclosed.count("before ") == 4_000
    assert secret not in request.model_dump_json() and secret not in repr(vars(request))
    assert secret not in repr(request.__pydantic_private__)


@pytest.mark.parametrize("case", ["postgres"], indirect=True)
async def test_crossing_pending_texts_do_not_deadlock(case, monkeypatch):
    from cayu.storage import _postgres_peer_content as peer_store

    forward = case.delivery("forward")
    case.source, case.target = case.target, case.source
    case.sender, case.consumer = case.consumer, case.sender
    backward = case.delivery("backward")
    delete = peer_store.external_content_ops.postgres_delete
    arrived, both = [], asyncio.Event()

    async def meet(*args):
        # Each transaction now holds its target. Wait for the other, unless the locks
        # already keep it out.
        arrived.append(args)
        if len(arrived) == 2:
            both.set()
        with suppress(TimeoutError):
            await asyncio.wait_for(both.wait(), 2)
        await delete(*args)

    monkeypatch.setattr(peer_store.external_content_ops, "postgres_delete", meet)
    receipts = await asyncio.gather(
        *(
            case.app.append_peer_content(delivery, context=CONTEXT, text=TEXT)
            for delivery in (forward, backward)
        )
    )
    assert [receipt.status for receipt in receipts] == ["pending", "pending"]
    for delivery in (forward, backward):
        await case.kept(delivery)
