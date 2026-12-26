"""Exported text up to the exchanged-text limit, inline or beside its record."""

from __future__ import annotations

import asyncio
import json
import threading
from hashlib import sha256

import pytest
from tests.core.external_content_support import overwrite_bodies
from tests.core.test_session_export_content_release import ReviewOwner, reviewed_request
from tests.core.test_session_exports import CONTEXT, SECRET, Projector, harness, published
from tests.core.test_session_exports import backend as backend

from cayu.collaboration._contracts import MAX_ENVELOPE_BYTES, MAX_EXCHANGED_TEXT_BYTES
from cayu.collaboration._preparation import contract_bytes
from cayu.collaboration._session_export_store import (
    EXPORT_RESERVATION_BYTES,
    ExportRecord,
    ExportRoot,
    operation_key,
    read_scope,
)
from cayu.collaboration.exports import (
    ExportLimits,
    SessionExportCapacityExceeded,
    SessionExportDenied,
    SessionExportSettlementRequest,
    SessionExportUnavailable,
)
from cayu.messages import Message
from cayu.sessions._external_content import (
    ExternalContentRef,
    ExternalContentUnavailable,
    operation_content_key,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.vaults.redaction import SecretRedactor

pytestmark = pytest.mark.anyio


class TextProjector(Projector):
    def __init__(self, text=None):
        super().__init__()
        self.text = text

    def project(self, source):
        super().project(source)
        text = source[0].message.content[0].text if self.text is None else self.text
        return {"text": text}

    def validate(self, source, output, audience):
        return True


async def raw_record(store, request):
    with read_scope(request.ref.session_id):
        return await store.load_session_operation(
            request.ref.session_id, operation_key(request.ref.operation)
        )


async def raw_root(store, session_id):
    return ExportRoot.model_validate((await store.load_checkpoint(session_id))["session_exports"])


async def test_long_export_publishes_replays_and_survives_restart(backend):
    text = "long report " * 8_534  # 100 KiB, also over a contract's own envelope
    async with harness(backend) as case:
        projector = TextProjector()
        app, store, _, _ = case.app(projectors=(projector,))
        await case.create(store)
        await store.update_status(case.session_id, SessionStatus.RUNNING)
        await store.append_transcript_messages(case.session_id, [Message.text("user", text)])
        request = (await case.request(app)).model_copy(update={"source_indices": (1,)})
        receipt = await app.export_session(request, context=CONTEXT)
        assert await app.export_session(request, context=CONTEXT) == receipt
        raw = await raw_record(store, request)
        body = json.dumps({"text": text}, separators=(",", ":"))
        assert raw["payload_json"] == ExternalContentRef.of(body).model_dump(mode="json")
        assert receipt.expected.intent.output_commitment == sha256(body.encode()).hexdigest()
        assert len(json.dumps(raw)) < MAX_ENVELOPE_BYTES
        root = await raw_root(store, case.session_id)
        assert root.retained_bytes == EXPORT_RESERVATION_BYTES + len(body)
        await app.drain_session_exports()
        if backend[0] != "memory":
            await store.close()
            case.stores.remove(store)
        reopened, _, _, _ = case.app(projectors=())
        assert await reopened.export_session(request, context=CONTEXT) == receipt
        assert await reopened.read_session_export(request, context=CONTEXT) == {"text": text}
        assert projector.calls == 1


@pytest.mark.parametrize("character", ["x", '"', "\\", "\x01", "\n", "é", "\U0001f600"])
async def test_limit_counts_utf8_text_however_it_is_escaped(character):
    whole = character * (MAX_EXCHANGED_TEXT_BYTES // len(character.encode()))
    assert len(whole.encode()) == MAX_EXCHANGED_TEXT_BYTES
    memory = InMemorySessionStore()
    async with harness(("memory", lambda store_type=None: memory)) as case:
        projector = TextProjector(whole)
        app, store, _, _ = case.app(projectors=(projector,))
        await case.create(store)
        request = await case.request(app)
        await app.export_session(request, context=CONTEXT)
        assert await app.read_session_export(request, context=CONTEXT) == {"text": whole}
        projector.text = whole + "x"
        over = await case.request(app, "over")
        with pytest.raises(SessionExportCapacityExceeded) as raised:
            await app.export_session(over, context=CONTEXT)
        assert raised.value.reason == "projection_too_large"
        assert len(await published(store, case.session_id)) == 1


async def test_source_limit_counts_selected_text(backend):
    async with harness(backend) as case:
        app, store, _, _ = case.app(projectors=(TextProjector("short"),))
        await case.create(store)
        await store.update_status(case.session_id, SessionStatus.RUNNING)
        text = "é" * (MAX_EXCHANGED_TEXT_BYTES // 2)
        await store.append_transcript_messages(
            case.session_id, [Message.text("user", text), Message.text("user", text + "x")]
        )
        request = (await case.request(app)).model_copy(update={"source_indices": (1,)})
        await app.export_session(request, context=CONTEXT)
        over = (await case.request(app, "over")).model_copy(update={"source_indices": (2,)})
        with pytest.raises(SessionExportCapacityExceeded) as raised:
            await app.export_session(over, context=CONTEXT)
        assert raised.value.reason == "source_too_large"


async def test_short_export_keeps_the_released_record(backend):
    async with harness(backend) as case:
        app, store, _, _ = case.app(projectors=(TextProjector("x" * 6_000),))
        await case.create(store)
        request = await case.request(app)
        await app.export_session(request, context=CONTEXT)
        raw = await raw_record(store, request)
        # Released versions forbid any other field and any other type in these.
        assert raw.keys() == {
            "receipt",
            "payload_json",
            "state",
            "settlement",
            "reserved_bytes",
            "admission",
        }
        assert raw["payload_json"] == json.dumps({"text": "x" * 6_000}, separators=(",", ":"))
        assert raw["reserved_bytes"] == EXPORT_RESERVATION_BYTES
        # Digests taken of the whole record still match the ones already retained.
        assert json.loads(
            contract_bytes(ExportRecord.model_validate(raw), redactor=SecretRedactor())
        ) == json.loads(json.dumps(raw))
        assert await overwrite_bodies(store, None, case.session_id) == 0


async def test_export_with_the_released_reservation_replays_after_a_restart(backend):
    """Literal sizes: a changed constant must not strand the records already stored."""
    text = "x" * (8_192 - len('{"text":""}'))  # The most output earlier versions stored.
    async with harness(backend) as case:
        projector = TextProjector(text)
        app, store, _, _ = case.app(projectors=(projector,))
        await case.create(store)
        request = await case.request(app)
        receipt = await app.export_session(request, context=CONTEXT)
        raw = await raw_record(store, request)
        assert raw == {
            "receipt": receipt.model_dump(mode="json"),
            "payload_json": '{"text":"' + text + '"}',
            "state": "pending",
            "settlement": None,
            "reserved_bytes": 65_536,
            "admission": None,
        }
        assert (await raw_root(store, case.session_id)).retained_bytes == 65_536
        await app.drain_session_exports()
        if backend[0] != "memory":
            await store.close()
            case.stores.remove(store)
        reopened, store, _, _ = case.app(projectors=())
        assert await reopened.export_session(request, context=CONTEXT) == receipt
        assert await reopened.read_session_export(request, context=CONTEXT) == {"text": text}
        assert await raw_record(store, request) == raw
        assert projector.calls == 1
        # A replay that worked but could not settle would hold its capacity for good.
        settlement = SessionExportSettlementRequest(
            request=request,
            mode="retire",
            operation=request.ref.operation.model_copy(update={"caller_key": "retire"}),
        )
        settled = await reopened.settle_session_export(settlement, context=CONTEXT)
        assert await reopened.settle_session_export(settlement, context=CONTEXT) == settled
        assert (await raw_record(store, request))["reserved_bytes"] == 65_536


async def test_output_beside_a_full_record_is_stored_beside_it(backend):
    """Output that is short enough can still not fit beside its receipts."""
    async with harness(backend) as case:
        # Escaped twice inside the record: once in its own JSON, once in the record's.
        text = "\x01" * 1_360
        app, store, _, _ = case.app(projectors=(TextProjector(text),))
        await case.create(store)
        request = await case.request(app)
        coordinator = app._session_export_coordinator
        preflight = coordinator.preflight_settlement

        def crowded(record):
            if isinstance(record.payload_json, str):
                raise SessionExportCapacityExceeded("record_too_large")
            preflight(record)

        coordinator.preflight_settlement = crowded
        await app.export_session(request, context=CONTEXT)
        assert type((await raw_record(store, request))["payload_json"]) is dict
        assert await app.read_session_export(request, context=CONTEXT) == {"text": text}


async def test_concurrent_identical_long_exports_store_one_body(backend):
    async with harness(backend) as case:
        projector = TextProjector("y" * 50_000)
        projector.barrier = threading.Barrier(2)
        first, store, _, _ = case.app(projectors=(projector,))
        second, _, _, _ = case.app(projectors=(projector,))
        await case.create(store)
        request = await case.request(first)
        receipts = await asyncio.gather(
            first.export_session(request, context=CONTEXT),
            second.export_session(request, context=CONTEXT),
        )
        assert receipts[0] == receipts[1] and projector.calls == 2
        assert len(await published(store, case.session_id)) == 1
        assert (await raw_root(store, case.session_id)).export_count == 1
        assert await second.read_session_export(request, context=CONTEXT) == {"text": "y" * 50_000}


async def test_deleting_the_session_erases_long_text(backend):
    async with harness(backend) as case:
        app, store, _, _ = case.app(projectors=(TextProjector("y" * 50_000),))
        await case.create(store)
        request = await case.request(app)
        await app.export_session(request, context=CONTEXT)
        await app.settle_session_export(
            SessionExportSettlementRequest(
                request=request,
                mode="retire",
                operation=request.ref.operation.model_copy(update={"caller_key": "retire"}),
            ),
            context=CONTEXT,
        )
        with pytest.raises(SessionExportUnavailable):
            await app.read_session_export(request, context=CONTEXT)
        raw = await raw_record(store, request)
        await store.delete_session(case.session_id)
        key = operation_content_key(case.session_id, operation_key(request.ref.operation))
        with read_scope(case.session_id), pytest.raises(ExternalContentUnavailable):
            await store.load_external_content(
                "session_operation", key, ExternalContentRef.model_validate(raw["payload_json"])
            )


async def test_revoked_reader_gets_no_long_text(backend, monkeypatch):
    async with harness(backend) as case:
        app, store, policy, _ = case.app(projectors=(TextProjector("y" * 50_000),))
        await case.create(store)
        request = await case.request(app)
        await app.export_session(request, context=CONTEXT)
        load, loads = store.load_external_content, []

        async def counted(*args):
            loads.append(args)
            return await load(*args)

        monkeypatch.setattr(store, "load_external_content", counted)
        policy.denied.add("expose")
        with pytest.raises(SessionExportDenied):
            await app.read_session_export(request, context=CONTEXT)
        assert not loads
        policy.denied.clear()
        coordinator = app._session_export_coordinator
        check_time = coordinator.check_time

        def expired_after_read(*args):
            if loads:
                raise SessionExportDenied()
            return check_time(*args)

        monkeypatch.setattr(coordinator, "check_time", expired_after_read)
        with pytest.raises(SessionExportDenied):
            await app.read_session_export(request, context=CONTEXT)
        assert len(loads) == 1


@pytest.mark.parametrize(
    "body",
    [None, '{"text":"yyyy"}', '{"text":"' + "z" * 50_000 + '"}'],
    ids=["missing", "short", "changed"],
)
async def test_missing_or_corrupt_text_is_refused_whole(backend, body):
    async with harness(backend) as case:
        app, store, _, _ = case.app(projectors=(TextProjector("y" * 50_000),))
        await case.create(store)
        request = await case.request(app)
        receipt = await app.export_session(request, context=CONTEXT)
        assert await overwrite_bodies(store, body, case.session_id) == 1
        with pytest.raises(SessionExportUnavailable):
            await app.read_session_export(request, context=CONTEXT)
        # The receipt is evidence of its own, and discloses no text.
        assert await app.export_session(request, context=CONTEXT) == receipt


@pytest.mark.parametrize(
    "text", [SECRET, SECRET + "y" * 50_000, "y" * 50_000 + SECRET], ids=["inline", "start", "end"]
)
async def test_long_text_with_a_workload_secret_is_refused(backend, text):
    async with harness(backend) as case:
        app, store, _, _ = case.app(
            projectors=(TextProjector(text),), redactor=SecretRedactor([SECRET])
        )
        await case.create(store)
        request = await case.request(app)
        with pytest.raises(Exception) as raised:
            await app.export_session(request, context=CONTEXT)
        assert SECRET not in str(raised.value)
        assert not await published(store, case.session_id)
        assert await overwrite_bodies(store, None, case.session_id) == 0


async def test_long_text_counts_against_retained_bytes(backend):
    async with harness(backend) as case:
        limits = ExportLimits(max_exports=4, max_pending=4, max_retained_bytes=160 * 1024)
        app, store, _, _ = case.app(projectors=(TextProjector("y" * 90_000),), limits=limits)
        await case.create(store)
        await app.export_session(await case.request(app), context=CONTEXT)
        with pytest.raises(SessionExportCapacityExceeded) as raised:
            await app.export_session(await case.request(app, "second"), context=CONTEXT)
        assert raised.value.reason == "retained_capacity"
        assert await overwrite_bodies(store, None, case.session_id) == 1


async def test_reviewed_text_shares_the_limit(backend):
    whole = "é" * (MAX_EXCHANGED_TEXT_BYTES // 2)
    async with harness(backend) as case:
        owner = ReviewOwner()
        app, store, _, _ = case.app(release_readers=(owner,))
        await case.create(store)
        request, approval = await reviewed_request(case, app, store, owner, text=whole)
        await app.export_session(request, context=CONTEXT)
        assert await app.read_session_export(request, context=CONTEXT) == {"text": approval.text}
        owner.revoked = True
        with pytest.raises(SessionExportDenied):
            await app.read_session_export(request, context=CONTEXT)
        owner.revoked = False
        over, _ = await reviewed_request(case, app, store, owner, text=whole + "x")
        over = over.model_copy(
            update={
                "ref": over.ref.model_copy(
                    update={
                        "operation": over.ref.operation.model_copy(update={"caller_key": "over"})
                    }
                )
            }
        )
        with pytest.raises(SessionExportCapacityExceeded) as raised:
            await app.export_session(over, context=CONTEXT)
        assert raised.value.reason == "projection_too_large"


async def test_the_validator_sees_the_json_that_readers_get(backend):
    seen = []

    class WholeNumbers(Projector):
        def project(self, source):
            super().project(source)
            return {"count": 1.0, "nested": [2.0, 0.5]}

        def validate(self, source, output, audience):
            seen.append(output)
            return True

    async with harness(backend) as case:
        app, store, _, _ = case.app(projectors=(WholeNumbers(),))
        await case.create(store)
        request = await case.request(app)
        await app.export_session(request, context=CONTEXT)
        read = await app.read_session_export(request, context=CONTEXT)
    # 1 == 1.0, so compare the types as a strict validator would.
    assert repr(seen) == repr([read]) == "[{'count': 1, 'nested': [2, 0.5]}]"
