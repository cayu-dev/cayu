"""A session that a deletion detached goes on, and only with the parent it really had."""

from __future__ import annotations

import asyncio
import copy

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime.session_closure import SessionClosureChildPolicy
from cayu.session_metadata import RUN_LINEAGE_METADATA_KEY
from cayu.sessions import InMemorySessionStore, ResumeRequest
from cayu.sessions import _checkpoint_preservation as checkpoint_preservation
from cayu.sessions._invocation_lifecycle import (
    INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY,
    _InvocationLifecycleCommandReceipt,
    _InvocationLifecycleReceiptLedger,
    active_invocation_execution_profile_from_checkpoint,
    require_released_invocation_command_authority,
)
from cayu.storage import SQLiteSessionStore

MESSAGES = [Message.text("user", "go")]


async def _run(app, session_id, parent=None):
    request = RunRequest(
        agent_name="writer", session_id=session_id, parent_session_id=parent, messages=MESSAGES
    )
    _ = [event async for event in app.run(request)]


async def _resume(app, session_id):
    request = ResumeRequest(session_id=session_id, messages=MESSAGES)
    return [event.type async for event in app.resume(request)]


def _forged(checkpoint, **changes):
    """The checkpoint with its receipts saying something else about their session, resealed."""

    forged = copy.deepcopy(checkpoint)
    ledger = forged[INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY]
    receipts = []
    for receipt in ledger["receipts"]:
        lineage = changes.get("lineage")
        fields = {name: value for name, value in changes.items() if name != "lineage"}
        receipt["result_session"].update(fields)
        if lineage is not None:
            receipt["result_session"]["metadata"][RUN_LINEAGE_METADATA_KEY] = lineage
        receipt["record_sha256"] = ""
        receipts.append(
            _InvocationLifecycleCommandReceipt.model_validate(receipt).model_dump(mode="json")
        )
    ledger.update(receipts=receipts, record_sha256="")
    forged[INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY] = (
        _InvocationLifecycleReceiptLedger.model_validate(ledger).model_dump(mode="json")
    )
    return forged


def _require(session, checkpoint):
    profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
    assert profile is not None
    require_released_invocation_command_authority(
        session,
        checkpoint,
        session_id=session.id,
        session_instance_id=session.instance_id,
        active_profile=profile,
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_detached_session_is_continued_only_with_the_parent_it_had(tmp_path, backend) -> None:
    async def scenario() -> None:
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "sessions.sqlite")
        )
        app = CayuApp(session_store=store, enable_logging=False)
        answer = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        app.register_provider(ScriptedModelProvider([answer] * 8), default=True)
        app.register_agent(AgentSpec(name="writer", model="scripted-model"))
        try:
            for name in ("parent", "other"):
                await _run(app, name)
            await _run(app, "child", "parent")
            await _run(app, "sibling", "parent")
            await _run(app, "others", "other")

            async def stored(session_id):
                session = await store.load(session_id)
                checkpoint = await store.load_checkpoint(session_id)
                assert session is not None and checkpoint is not None
                return session, checkpoint

            others_lineage = (await stored("others"))[0].metadata[RUN_LINEAGE_METADATA_KEY]
            child_lineage = (await stored("child"))[0].metadata[RUN_LINEAGE_METADATA_KEY]

            async def refuses_every_forgery():
                session, checkpoint = await stored("child")
                _require(session, checkpoint)
                sibling, siblings = await stored("sibling")
                for changes in (
                    {"id": "sibling"},
                    {"instance_id": sibling.instance_id},
                    # A parent it never had, alone and with that parent's own true lineage.
                    {"parent_session_id": "other"},
                    {"parent_session_id": "other", "lineage": others_lineage},
                ):
                    with pytest.raises((RuntimeError, ValueError)):
                        _require(session, _forged(checkpoint, **changes))
                # Another session's receipts, as they are.
                with pytest.raises((RuntimeError, ValueError)):
                    _require(session, siblings)
                # One that never had a parent, by the lineage of one that had.
                root, roots = await stored("other")
                _require(root, roots)
                for changes in (
                    {"parent_session_id": "parent"},
                    {"parent_session_id": "parent", "lineage": child_lineage},
                ):
                    with pytest.raises(RuntimeError, match="forged session authority"):
                        _require(root, _forged(roots, **changes))

            await refuses_every_forgery()
            # Attached, it must be the parent it has, and not none.
            session, checkpoint = await stored("child")
            with pytest.raises(RuntimeError, match="forged session authority"):
                _require(session, _forged(checkpoint, parent_session_id=None))

            await app.delete_session("parent", child_policy=SessionClosureChildPolicy.DETACH)
            session, checkpoint = await stored("child")
            assert session.parent_session_id is None
            await refuses_every_forgery()
            # Without its parent, it is the recorded lineage that proves the receipt.
            with pytest.raises(RuntimeError, match="forged session authority"):
                _require(session, _forged(checkpoint, lineage=others_lineage))

            # The same through the store, where a continuation reads it.
            forged = _forged(checkpoint, parent_session_id="other", lineage=others_lineage)
            for held, goes_on in ((forged, False), (checkpoint, True)):
                with checkpoint_preservation._invocation_lifecycle_authority_mutation_scope():
                    await store.transform_checkpoint(
                        "child",
                        lambda _session, _now, held=held: copy.deepcopy(held),
                    )
                if goes_on:
                    assert (await _resume(app, "child"))[-1] is EventType.SESSION_COMPLETED
                else:
                    with pytest.raises(RuntimeError, match="forged session authority"):
                        await _resume(app, "child")
        finally:
            await app.aclose()
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())
