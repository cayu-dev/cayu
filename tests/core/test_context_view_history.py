"""A whole-history view gives a fork everything its source would send its model."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from hashlib import sha256

import pytest
from tests.core._explicit_compaction_fixtures import RecordingCompactor
from tests.core.external_content_support import overwrite_bodies
from tests.core.fork_history_support import Lookup, calls, open_stores, says, source
from tests.core.test_context_views import _manifest, _replace_manifest
from tests.core.test_participant_identity import CONTEXT

from cayu.agents import AgentSpec
from cayu.artifacts.attachments import file_attachment
from cayu.collaboration.access import CollaborationAccessDenied
from cayu.collaboration.lifecycle import ParticipantLifecycleChange
from cayu.context import CheckpointCompactionContextPolicy
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.messages import (
    Message,
    PeerContentPart,
    ProviderStatePart,
    TextPart,
    ThinkingPart,
)
from cayu.providers.base import (
    ModelContextOverflowError,
    ModelProviderError,
    ModelStreamEvent,
)
from cayu.providers.retry_policy import RetryPolicy
from cayu.sessions import ModelFailoverPolicy, ModelTarget
from cayu.sessions._external_content import ExternalContentUnavailable
from cayu.sessions._fork_history import fork_execution_request
from cayu.sessions.context_views import (
    CONTEXT_VIEW_MAX_JSON_BYTES,
    ContextViewExtensionProjection,
    ContextViewExtensionRegistration,
    ContextViewLimits,
    ContextViewOwnershipRequest,
    ContextViewTooLarge,
    require_independent_context_view_material,
)
from cayu.tools import ToolResult
from cayu.vaults import SecretRedactor

HISTORY = "whole-history.v1"

pytestmark = pytest.mark.anyio


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def opened(request, tmp_path):
    """Open one source on each native store."""
    backend = request.param
    dsn = request.getfixturevalue("postgres_test_dsn") if backend == "postgres" else None

    @asynccontextmanager
    async def open_source(script, **options):
        async with source(backend, tmp_path, dsn, script, **options) as value:
            value.reopen = lambda: (
                (value.sessions, value.collaboration)
                if backend == "memory"
                else open_stores(backend, tmp_path, dsn)
            )
            value.backend = backend
            yield value

    return open_source


def texts(messages):
    return json.dumps([message.model_dump(mode="json") for message in messages])


def big(size):
    # Quotes and non-ASCII text grow when a record embeds them as escaped JSON.
    return ('"é\n' * (size // 4 + 1))[:size]


async def test_fork_starts_with_every_turn_and_tool_round(opened):
    script = [
        *(calls(f"c{index}", f"topic {index}") for index in range(6)),
        says("first answer"),
        calls("c6", "topic 6"),
        says("second answer"),
        says("forked answer"),
    ]
    async with opened(script) as value:
        await value.start()
        await value.resume("second question")
        rows = await value.sessions.load_transcript(value.session.id)
        manifest = await value.publish(HISTORY)
        creation, child, _ = await value.fork(manifest)
        assert rows[0].role == "system"
        imported = await value.sessions.load_transcript(child.id)
        assert imported[:-1] == rows[1:]
        assert imported[-1] == Message.text("user", "fork question")
        events = await value.execute(creation.participant_request.request, child, "run")
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert value.provider.requests[-1].messages[1:] == imported


async def test_last_step_view_keeps_its_meaning(opened):
    async with opened([says("first answer"), says("second answer")]) as value:
        await value.start()
        await value.resume("second question")
        manifest = await value.publish("whole-turn.v1")
        assert "content" not in manifest.model_dump(mode="json")
        assert [item["role"] for item in json.loads(manifest.messages_json)] == ["assistant"]
        _, child, _ = await value.fork(manifest)
        imported = texts(await value.sessions.load_transcript(child.id))
        assert "second answer" in imported and "first answer" not in imported


async def test_compacted_source_gives_its_summary_and_everything_after_it(opened):
    policy = CheckpointCompactionContextPolicy(
        compactor=RecordingCompactor(), max_user_turns=1, compact_after_messages=2
    )
    script = [says("first answer"), calls("c1", "late"), says("second answer"), says("forked")]
    async with opened(script, context_policy=policy) as value:
        await value.start()
        await value.resume("second question")
        sent = value.provider.requests[-1].messages
        manifest = await value.publish(HISTORY)
        compaction = json.loads(manifest.compaction_json)
        assert compaction["state"] == "compacted" and compaction["retained_suffix_frontier"] > 1
        _, child, _ = await value.fork(manifest)
        imported = await value.sessions.load_transcript(child.id)
        # The original task, whichever policy wrote the summary, then exactly the
        # source's last model request, its answer and the new input.
        assert imported[0] == Message.text("user", "first question")
        assert imported[1 : len(sent)] == sent[1:]
        assert "Previous session context summary:" in texts(imported)
        assert "first answer" not in texts(imported)
        assert "found late" in texts(imported) and "second answer" in texts(imported)


@pytest.mark.parametrize("system_prompt", ["Check things.", None])
@pytest.mark.parametrize("left_out", [0, 1])
async def test_a_handed_over_summary_leads_the_view(opened, left_out, system_prompt):
    # `left_out` is what a size-based policy keeps beside the summary: the original task.
    script = [says("first answer"), says("forked")]
    async with opened(script, system_prompt=system_prompt) as value:
        await value.start()
        transcript = await value.sessions.load_transcript(value.session.id)
        start = left_out + sum(message.role == "system" for message in transcript)
        await value.sessions.publish_checkpoint_and_events(
            value.session.id,
            checkpoint_transform=lambda _session, current: {
                **(current or {}),
                "context_compaction": {
                    "version": 2,
                    "summary": "Handed over: Monday is done.",
                    "compacted_transcript_cursor": start,
                    "handover_start": start,
                },
            },
            events=[],
        )
        manifest = await value.publish(HISTORY)
        compaction = json.loads(manifest.compaction_json)
        assert (compaction["state"], compaction["retained_suffix_frontier"]) == ("compacted", start)
        require_independent_context_view_material(manifest)
        _, child, _ = await value.fork(manifest)
        imported = await value.sessions.load_transcript(child.id)
        seen = texts(imported)
        assert seen.count("Handed over: Monday is done.") == 1
        assert seen.count("first question") == 1 and seen.count("first answer") == 1
        assert ("first question" in texts(imported[:1])) is bool(left_out)


@pytest.mark.parametrize("last", ["answer", "tool round"])
async def test_summary_boundary_survives_a_model_switch(opened, last):
    policy = CheckpointCompactionContextPolicy(
        compactor=RecordingCompactor(), max_user_turns=1, compact_after_messages=2
    )
    script = [says("first answer"), says("second answer")]
    async with opened(script, context_policy=policy) as value:
        target = ScriptedModelProvider([says("third answer")], name="target")
        value.application.register_provider(target)
        await value.start()
        # The switch drops this row from what the model sees, so every later position moves.
        state = ProviderStatePart(provider="fake", state={"id": "private state"})
        await value.append(Message(role="assistant", content=(state,)))
        await value.resume("second question")
        if last == "tool round":
            # Read as a durable index, the boundary now falls inside this round.
            await value.append(
                Message.tool_call(
                    tool_call_id="late", tool_name="lookup", arguments={"query": "late"}
                ),
                Message.tool_result(
                    tool_call_id="late", tool_name="lookup", content="found late", structured=None
                ),
            )
        await value.resume(
            "third question",
            target=ModelTarget(provider_name="target", model="target-model"),
        )
        manifest = await value.publish(HISTORY)
        rows = await value.sessions.load_transcript(value.session.id)
        compaction = json.loads(manifest.compaction_json)
        assert compaction["retained_suffix_frontier"] == len(rows) - 2
        assert compaction["retained_output_frontier"] == len(rows)
        sent = target.requests[-1].messages
        _, child, _ = await value.fork(manifest)
        assert await value.sessions.load_transcript(child.id) == [
            Message.text("user", "first question"),
            *sent[1:],
            Message.text("assistant", "third answer"),
            Message.text("user", "fork question"),
        ]


@pytest.mark.parametrize("change", ["failover", "switch without an answer"])
async def test_summary_boundary_is_read_with_the_current_projection(opened, change):
    policy = CheckpointCompactionContextPolicy(
        compactor=RecordingCompactor(), max_user_turns=1, compact_after_messages=2
    )

    def answer(request):
        if change == "failover" and "third question" in value.last_request_text():
            raise ModelProviderError("down", provider="scripted", retryable=True, status_code=503)
        return says("answer")

    def backup(request):
        if change == "failover":
            return says("backup answer")
        raise ModelProviderError("down", provider="target", retryable=False, status_code=400)

    async with opened(answer, context_policy=policy) as value:
        target = ScriptedModelProvider(response_factory=backup, name="target")
        value.application.register_provider(target)
        route = ModelTarget(provider_name="target", model="target-model")
        failover = (
            {
                "failover": ModelFailoverPolicy(fallbacks=(route,)),
                "retry_policy": RetryPolicy(max_attempts=1, initial_delay_s=0),
            }
            if change == "failover"
            else {}
        )
        await value.start(**failover)
        state = ProviderStatePart(provider="fake", state={"id": "private state"})
        await value.append(Message(role="assistant", content=(state,)))
        await value.resume("second question", **failover)
        rows = len(await value.sessions.load_transcript(value.session.id))
        await value.resume("third question", **(failover or {"target": route}))
        assert target.requests
        manifest = await value.publish(HISTORY)
        compaction = json.loads(manifest.compaction_json)
        view = await value.sessions.read_context_view(
            manifest.view_id, source_session_id=value.session.id
        )
        # The later run summarized the second answer too, so nothing before it is left.
        assert compaction["retained_suffix_frontier"] == rows
        kept = [item["content"][0]["text"] for item in json.loads(view.messages_json)]
        assert kept[0] == "first question" and "durable compact summary" in kept[1]
        assert kept[2:] == (["third question", "backup answer"] if failover else [])


@pytest.mark.parametrize("compacted", [False, True])
async def test_no_system_message_of_the_source_reaches_the_fork(opened, compacted):
    policy = CheckpointCompactionContextPolicy(
        compactor=RecordingCompactor(), max_user_turns=2, compact_after_messages=2
    )
    script = [says(f"{name} answer") for name in ("first", "second", "third", "forked")]
    async with opened(script, **({"context_policy": policy} if compacted else {})) as value:
        await value.start()
        await value.append(Message.text("system", "summarized rule"))
        await value.resume("second question")
        await value.append(Message.text("system", "later rule"))
        await value.resume("third question")
        manifest = await value.publish(HISTORY)
        compaction = json.loads(manifest.compaction_json)
        assert compaction["state"] == ("compacted" if compacted else "uncompacted")
        assert compaction["omitted_system_messages"] == 3
        creation, child, _ = await value.fork(manifest)
        await value.execute(creation.participant_request.request, child, "run")
        assert "second answer" in texts(await value.sessions.load_transcript(child.id))
        assert "rule" not in manifest.messages_json
        assert "rule" not in value.last_request_text()


@pytest.mark.parametrize("changed", [False, True])
async def test_original_task_survives_a_summary_of_the_overflow_policy(opened, changed):
    def answer(request):
        if len(value.provider.requests) == 2:
            raise ModelContextOverflowError("too long", provider="scripted")
        return says("answer")

    overflow = CheckpointCompactionContextPolicy(
        compactor=RecordingCompactor(),
        compact_after_estimated_context_tokens=60_000,
        max_recent_context_tokens=1_000,
        reserved_summary_tokens=100,
        summary_prefix="Kept by the overflow policy:",
    )
    async with opened(answer, context_overflow_policy=overflow) as value:
        await value.start("ORIGINAL TASK")
        await value.append(Message.text("user", "x" * 9_000), Message.text("assistant", "noted"))
        await value.resume("second question")
        if changed:
            # The agent no longer has the policy that wrote the summary.
            value.context_overflow_policy = None
            value.application = value.new_application()
            await value.application.initialize_collaboration()
        manifest = await value.publish(HISTORY)
        assert json.loads(manifest.compaction_json)["state"] == "compacted"
        assert manifest.messages_json.count("ORIGINAL TASK") == 1
        assert "durable compact summary" in manifest.messages_json
        assert ("Kept by the overflow policy:" in manifest.messages_json) is not changed


@pytest.mark.parametrize("size", [100_000, 3 * 1024 * 1024])
async def test_large_history_is_published_selected_and_forked(opened, size):
    async with opened([says("first answer"), says("second answer"), says("forked")]) as value:
        await value.start()
        for part in range(8):
            await value.append(
                Message.text("user", f"note {part}"),
                Message.text("assistant", big(size // 8)),
            )
        await value.resume("second question")
        rows = await value.sessions.load_transcript(value.session.id)
        manifest = await value.publish(HISTORY)
        assert manifest.messages_json is None and manifest.content.byte_length > size
        assert len(manifest.model_dump_json()) < 16 * 1024
        assert await value.publish(HISTORY) == manifest
        readback = await value.application.read_context_view(
            manifest.view_id,
            source_session_id=value.session.id,
            participant=value.participant,
            context=CONTEXT,
        )
        assert readback.view == manifest
        assert len(json.loads(readback.messages_json)) == len(rows) - 1
        creation, child, receipt = await value.fork(manifest)
        assert len(receipt.model_dump_json()) < 48 * 1024
        assert (await value.sessions.load_transcript(child.id))[:-1] == rows[1:]
        await value.sessions.validate_context_view_compaction(
            value.session.id, manifest.transcript_cursor
        )
        events = await value.execute(creation.participant_request.request, child, "run")
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert value.provider.requests[-1].messages[1:-1] == rows[1:]


async def test_large_last_step_is_published_selected_and_forked(opened):
    async with opened([says(big(100_000)), says("forked")]) as value:
        await value.start()
        manifest = await value.publish("whole-turn.v1")
        assert manifest.content is not None
        creation, child, _ = await value.fork(manifest)
        events = await value.execute(creation.participant_request.request, child, "run")
        assert events[-1].type is EventType.SESSION_COMPLETED


async def test_every_size_around_the_record_limit_can_be_forked(tmp_path):
    kept = set()
    for size in range(30_000, 66_000, 4_000):
        (tmp_path / str(size)).mkdir()
        async with source("memory", tmp_path / str(size), None, [says('"' * size)]) as value:
            await value.start()
            manifest = await value.publish("whole-turn.v1")
            kept.add(manifest.content is None)
            await value.fork(manifest)
    assert False in kept
    async with source("memory", tmp_path, None, [says("a" * 30_000)]) as value:
        await value.start()
        assert (await value.publish("whole-turn.v1")).content is None


async def test_history_over_the_limit_is_refused_with_its_size(opened):
    async with opened([says("first answer"), says("second answer")]) as value:
        await value.start()
        for _ in range(9):
            await value.append(
                Message.text("user", "more"), Message.text("assistant", "x" * 1024 * 1024)
            )
        await value.resume("second question")
        with pytest.raises(ContextViewTooLarge, match="view_bytes") as refused:
            await value.publish(HISTORY)
        assert refused.value.reason == "view_bytes"
        assert refused.value.limit == CONTEXT_VIEW_MAX_JSON_BYTES < refused.value.size
        assert await value.sessions.lookup_context_view_publication("publish-view") is None


async def test_selection_and_fork_name_the_limit_they_exceed(opened):
    async with opened([says("first answer"), says("second answer")]) as value:
        await value.start()
        await value.append(
            Message.text("user", "more"), Message.text("assistant", "x" * 7 * 1024 * 1024)
        )
        await value.resume("second question")
        manifest = await value.publish(HISTORY)
        with pytest.raises(ContextViewTooLarge) as refused:
            await value.select(manifest, "small", ContextViewLimits(max_view_bytes=1024 * 1024))
        assert refused.value.reason == "requested_view_bytes"
        assert refused.value.size > 7 * 1024 * 1024
        with pytest.raises(ContextViewTooLarge) as refused:
            await value.fork(manifest, Message.text("user", "y" * 2 * 1024 * 1024))
        assert refused.value.reason == "fork_input_bytes"


async def test_open_tool_round_is_refused(opened, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    async def waits(self, ctx, args):
        entered.set()
        await release.wait()
        return ToolResult(content="late result")

    async with opened([says("first answer"), calls("c1", "slow"), says("done")]) as value:
        await value.start()
        monkeypatch.setattr(Lookup, "run", waits)
        running = asyncio.create_task(value.resume("second question"))
        try:
            await asyncio.wait_for(entered.wait(), 30)
            with pytest.raises(ValueError, match="partial tool round"):
                await value.publish(HISTORY)
        finally:
            release.set()
            await running
        manifest = await value.publish(HISTORY)
        assert "late result" in manifest.messages_json


@pytest.mark.parametrize("damage", ["missing row", "missing result"])
async def test_history_with_a_gap_is_refused(opened, monkeypatch, damage):
    async with opened([calls("c1", "one"), says("first answer"), says("second")]) as value:
        await value.start()
        await value.resume("second question")
        if damage == "missing row":
            import cayu.sessions._context_view_source as owner

            capture = owner.capture_source

            def gapped(*args, **kwargs):
                args = list(args)
                args[5] = args[5][:2] + args[5][3:]
                return capture(*args, **kwargs)

            monkeypatch.setattr(owner, "capture_source", gapped)
        else:
            original = value.sessions.capture_context_view_publication_source

            async def unanswered(session_id, *, history=False):
                taken = await original(session_id, history=history)
                rows = tuple(row for row in taken.history if row.message.role != "tool")
                return replace(taken, history=rows)

            monkeypatch.setattr(
                value.sessions, "capture_context_view_publication_source", unanswered
            )
        with pytest.raises(ValueError, match="missing rows|without all of its results"):
            await value.publish(HISTORY)
        assert await value.sessions.lookup_context_view_publication("publish-view") is None


async def test_secret_in_an_old_tool_result_is_redacted(opened):
    async with opened(
        [calls("c1", "sk-old-canary"), says("first answer"), says("second")]
    ) as value:
        await value.start()
        await value.resume("second question")
        assert "sk-old-canary" in texts(await value.sessions.load_transcript(value.session.id))
        # The secret became known after the tool result was stored.
        value.application._secret_redactor = SecretRedactor("sk-old-canary")
        manifest = await value.publish(HISTORY)
        assert "sk-old-canary" not in manifest.model_dump_json()
        assert "first answer" in manifest.messages_json
        _, child, _ = await value.fork(manifest)
        assert "sk-old-canary" not in texts(await value.sessions.load_transcript(child.id))


async def test_private_reasoning_and_peer_text_stay_out(opened):
    async with opened([says("first answer"), says("second answer")]) as value:
        await value.start()
        await value.append(
            Message.text("user", "think"),
            Message(
                role="assistant",
                content=(
                    ThinkingPart(text="private thought", provider_state={"signature": "sig"}),
                    ProviderStatePart(provider="fake", state={"id": "private state"}),
                    TextPart(text="spoken"),
                ),
            ),
            Message(role="assistant", content=(ThinkingPart(text="only a private thought"),)),
        )
        await value.resume("second question")
        capture = value.sessions.capture_context_view_publication_source

        async def with_peer(session_id, *, history=False):
            taken = await capture(session_id, history=history)
            peer = PeerContentPart(
                text="peer text",
                sender_participant_id="helper",
                sender_participant_incarnation="1",
                sender_session_id="other",
                sender_session_instance_id="1",
                occurrence_id="o",
                append_key_json="{}",
                operation_key="op",
                projection_id="p",
                provenance_sha256="0" * 64,
            )
            row = taken.history[2]
            row.message.__dict__["content"] = (*row.message.content, peer)
            return taken

        value.sessions.capture_context_view_publication_source = with_peer
        manifest = await value.publish(HISTORY)
        for private in ("private thought", "private state", "sig", "peer text"):
            assert private not in manifest.messages_json
        assert "spoken" in manifest.messages_json
        assert 'participant \\"helper\\" withheld' in manifest.messages_json
        assert json.loads(manifest.compaction_json)["withheld_peer_parts"] == 1


async def test_attachment_in_an_old_turn_needs_its_receipt(opened):
    async with opened([calls("c1", "one"), says("first answer"), says("second")]) as value:
        await value.start()
        await value.resume("second question")
        capture = value.sessions.capture_context_view_publication_source

        async def with_file(session_id, *, history=False):
            taken = await capture(session_id, history=history)
            for row in taken.history:
                if row.message.role == "tool":
                    result = row.message.content[0]
                    attachment = file_attachment(
                        artifact_id="artifact",
                        kind="image",
                        filename="a.png",
                        content_type="image/png",
                        size_bytes=1,
                    )
                    row.message.__dict__["content"] = (
                        result.model_copy(update={"artifacts": [attachment]}),
                    )
            return taken

        value.sessions.capture_context_view_publication_source = with_file
        with pytest.raises(ValueError, match="independently qualified resource"):
            await value.publish(HISTORY)
        # The last step alone still needs none.
        await value.publish("whole-turn.v1", key="step")


async def test_interrupted_first_run_finds_its_history_again(opened):
    async with opened([says("first answer"), says("second"), says("forked")]) as value:
        await value.start()
        await value.append(Message.text("user", big(100_000)))
        await value.resume("second question")
        creation, child, receipt = await value.fork(await value.publish(HISTORY))
        request = creation.participant_request.request
        before = await value.sessions.load_transcript(child.id)
        await value.execute(request, child, "run")
        # The first run put the child's instructions before its input and answered.
        after = await value.sessions.load_transcript(child.id)
        assert after[1 : len(before) + 1] == before and len(after) == len(before) + 2
        running = child.model_copy(update={"status": "running"})
        repeated = await fork_execution_request(
            value.sessions, request, receipt.participant_receipt, running
        )
        assert repeated.messages == before


async def test_everything_replays_after_a_restart(opened):
    async with opened([says("first answer"), says("second"), says("forked")]) as value:
        await value.start()
        await value.append(Message.text("user", big(200_000)))
        await value.resume("second question")
        publication = await value.publication(HISTORY)
        manifest = await value.publish(HISTORY)
        creation, child, receipt = await value.fork(manifest)
        sessions, collaboration = value.reopen()
        try:
            restarted = value.new_application(sessions, collaboration)
            await restarted.initialize_collaboration()
            assert (
                await restarted.publish_completed_context_view(
                    publication, participant=value.participant, context=CONTEXT
                )
                == manifest
            )
            # A committed child needs neither the body nor the source again.
            assert await overwrite_bodies(value.sessions, None) >= 1
            assert await restarted.create_recipient_session(creation, context=CONTEXT) == (
                child,
                receipt,
            )
            events = await value.execute(
                creation.participant_request.request, child, "run", application=restarted
            )
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert "first question" in value.last_request_text()
        finally:
            if value.backend != "memory":
                await sessions.close()
                await collaboration.close()


async def test_concurrent_publication_stores_one_view(opened):
    async with opened([says("first answer"), says("second answer")]) as value:
        await value.start()
        await value.append(Message.text("user", big(100_000)))
        await value.resume("second question")
        first, *others = await asyncio.gather(*(value.publish(HISTORY) for _ in range(4)))
        assert first.content is not None and all(other == first for other in others)
        with pytest.raises(ValueError):
            await value.publish(HISTORY, key="other", view_id="view")
        assert await overwrite_bodies(value.sessions, None) == 1


async def test_source_deletion_waits_for_the_pin_and_leaves_the_fork(opened):
    async with opened([says("first answer"), says("second"), says("forked")]) as value:
        await value.start()
        await value.append(Message.text("user", big(100_000)))
        await value.resume("second question")
        manifest = await value.publish(HISTORY)
        creation, child, _ = await value.fork(manifest)
        with pytest.raises(ValueError, match="retention pin"):
            await value.sessions.validate_context_view_source_closure(value.session.id)
        await value.transition(creation.selected_view, "release")
        await value.sessions.validate_context_view_source_closure(value.session.id)
        await value.sessions.delete_session(value.session.id)
        # The history leaves with its source; the fork keeps its own copy.
        assert await overwrite_bodies(value.sessions, None) == 0
        with pytest.raises((LookupError, ExternalContentUnavailable)):
            await value.sessions.read_context_view(
                manifest.view_id, source_session_id=value.session.id
            )
        events = await value.execute(creation.participant_request.request, child, "run")
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert "first question" in value.last_request_text()


@pytest.mark.parametrize("body", [None, '{"historical_ancestry":{},"messages":[]}'])
async def test_missing_or_corrupt_body_refuses(opened, body):
    async with opened([says("first answer"), says("second answer")]) as value:
        await value.start()
        await value.append(Message.text("user", big(100_000)))
        await value.resume("second question")
        manifest = await value.publish(HISTORY)
        creation = await value.fork_request(manifest)
        assert await overwrite_bodies(value.sessions, body) == 1
        with pytest.raises(ExternalContentUnavailable):
            await value.application.create_recipient_session(creation, context=CONTEXT)
        assert await value.application.lookup_recipient_session(creation, context=CONTEXT) is None
        with pytest.raises(ValueError, match="unavailable for compaction"):
            await value.sessions.validate_context_view_compaction(
                value.session.id, manifest.transcript_cursor
            )


async def test_changed_child_history_refuses_to_run(opened):
    async with opened([says("first answer"), says("second"), says("forked")]) as value:
        await value.start()
        await value.append(Message.text("user", big(100_000)))
        await value.resume("second question")
        creation, child, _ = await value.fork(await value.publish(HISTORY))
        requests = len(value.provider.requests)
        await value.sessions.append_transcript_messages(
            child.id, [Message.text("user", "competing")], interaction_id=None
        )
        with pytest.raises(RuntimeError, match="Initial transcript changed"):
            await value.execute(creation.participant_request.request, child, "run")
        assert len(value.provider.requests) == requests


async def test_extension_of_a_large_view_is_bound_to_its_history(opened):
    seen = []

    def project(projection):
        seen.append(projection)
        return ContextViewExtensionProjection(
            source_commitment=projection.commitment, projection_json='{"note":"kept"}'
        )

    extension = ContextViewExtensionRegistration(
        extension="note", schema_version=1, project=project
    )
    async with opened(
        [says("first answer"), says("second answer")], context_view_extensions=(extension,)
    ) as value:
        await value.start()
        await value.append(Message.text("user", big(100_000)))
        await value.resume("second question")
        manifest = await value.publish(HISTORY)
        assert manifest.extensions[0].source_commitment == seen[-1].commitment
        assert "first question" in seen[-1].messages_json
        await value.fork(manifest)


async def test_fork_compacts_a_long_history_on_its_first_turn(opened):
    async with opened([says("first answer"), says("second"), says("forked")]) as value:
        await value.start()
        await value.append(Message.text("user", big(100_000)), Message.text("assistant", "noted"))
        await value.resume("second question")
        manifest = await value.publish(HISTORY)
        value.context_policy = CheckpointCompactionContextPolicy(
            compactor=RecordingCompactor(), max_user_turns=1, compact_after_messages=2
        )
        value.application = value.new_application()
        await value.application.initialize_collaboration()
        creation, child, _ = await value.fork(manifest)
        await value.execute(creation.participant_request.request, child, "run")
        sent = value.last_request_text()
        assert "Previous session context summary:" in sent and "fork question" in sent
        assert len(sent) < 100_000


def released_view(value, size):
    """A last-step view as earlier releases stored it: always in its record."""
    messages = json.dumps(
        [Message.text("assistant", "x" * size).model_dump(mode="json")],
        sort_keys=True,
        separators=(",", ":"),
    )
    owner = value.participant.owner.model_dump(mode="json")
    return _replace_manifest(
        _manifest(),
        source_owner=owner,
        participant=value.participant.model_dump(mode="json"),
        source_session_id=value.session.id,
        source_session_instance_id=value.session.instance_id,
        messages_json=messages,
        messages_commitment="sha256:" + sha256(messages.encode()).hexdigest(),
        compaction_json=json.dumps(
            {
                "input_frontier": 0,
                "retained_output_frontier": 1,
                "retained_suffix_frontier": 1,
                "state": "uncompacted",
            },
            separators=(",", ":"),
        ),
    )


async def test_view_from_an_earlier_release_is_read_selected_and_forked(opened):
    # The digest an earlier release gave this exact view.
    assert _manifest().manifest_commitment == (
        "sha256:f20714336c2815748eea3c21e16ded7bc12879ec8be5eb976e1cd70e90614708"
    )
    async with opened([says("first answer"), says("forked")]) as value:
        await value.start()
        manifest = released_view(value, 40_000)
        await value.sessions.publish_context_view(manifest, publication_key="released")
        readback = await value.sessions.read_context_view(
            manifest.view_id, source_session_id=value.session.id
        )
        assert readback.view == manifest and readback.messages_json == manifest.messages_json
        assert set(readback.model_dump()) == {"view", "historical_only", "schema_version"}
        creation, child, _ = await value.fork(manifest)
        assert len(creation.participant_request.request.messages) == 2
        events = await value.execute(creation.participant_request.request, child, "run")
        assert events[-1].type is EventType.SESSION_COMPLETED


def stored_bytes(record):
    text = json.dumps(record.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))
    return len(text.encode())


def filled(size):
    """An extension that adds ``size`` bytes to the record of every view."""

    def project(projection):
        return ContextViewExtensionProjection(
            source_commitment=projection.commitment, projection_json=f'{{"note":"{"n" * size}"}}'
        )

    return ContextViewExtensionRegistration(extension="note", schema_version=1, project=project)


async def exact_fill(measure):
    """The fill that makes a record exactly as large as its limit, found on another store."""
    fill = 30_000
    script, options = [says("x" * 70_000)], {"context_view_extensions": (filled(fill),)}
    async with source("memory", None, None, script, **options) as value:
        await value.start()
        return fill + 64 * 1024 - stored_bytes(await measure(value, fill))


@pytest.mark.parametrize("over", [0, 1])
@pytest.mark.parametrize("beside", [False, True])
async def test_selection_at_the_record_limit_can_always_be_released(opened, beside, over):
    async def view(value, size):
        if beside:
            return await value.publish(HISTORY)
        manifest = released_view(value, size)
        return await value.sessions.publish_context_view(manifest, publication_key="released")

    async def select(value, size):
        return await value.select(await view(value, size))

    fill = await exact_fill(select) + over
    async with opened([says("x" * 70_000)], context_view_extensions=(filled(fill),)) as value:
        await value.start()
        manifest = await view(value, fill)
        assert (manifest.content is not None) is beside
        lookup = value.sessions.lookup_context_view_selection
        if over:
            with pytest.raises(ContextViewTooLarge) as refused:
                await value.select(manifest)
            assert (refused.value.reason, refused.value.size) == ("record_bytes", 64 * 1024 + 1)
            assert await lookup("selection") is None
            return
        selected = await value.select(manifest)
        assert stored_bytes(selected) == 64 * 1024
        assert await lookup("selection") == selected
        # An adopter whose name needs more room is refused, and the pin stays as it was.
        longer = selected.owner.model_copy(update={"owner_id": selected.owner.owner_id + "long"})
        taking = ContextViewOwnershipRequest(
            selection_key="selection",
            view_id=manifest.view_id,
            pin_commitment=selected.pin_commitment,
            expected_state="selected",
            expected_revision=1,
            operation="adopt",
            current_owner=selected.owner,
            destination_owner=longer,
            destination_participant=value.participant.model_copy(update={"owner": longer}),
            operation_key="take",
        )
        with pytest.raises(ContextViewTooLarge) as refused:
            await value.sessions.transition_context_view_ownership(taking)
        assert refused.value.reason == "record_bytes"
        assert await lookup("selection") == selected
        adopted = await value.transition(selected, "adopt")
        assert await lookup("selection") == adopted
        released = await value.transition(adopted, "release")
        assert await lookup("selection") == released


@pytest.mark.parametrize("over", [0, 1])
async def test_manifest_at_the_record_limit(opened, over):
    fill = await exact_fill(lambda value, _: value.publish(HISTORY)) + over
    async with opened([says("x" * 70_000)], context_view_extensions=(filled(fill),)) as value:
        await value.start()
        if over:
            with pytest.raises(ContextViewTooLarge) as refused:
                await value.publish(HISTORY)
            assert (refused.value.reason, refused.value.size) == ("record_bytes", 64 * 1024 + 1)
            return
        manifest = await value.publish(HISTORY)
        assert stored_bytes(manifest) == 64 * 1024
        readback = await value.sessions.read_context_view(
            manifest.view_id, source_session_id=value.session.id
        )
        assert readback.view == manifest


async def test_oversized_view_from_an_earlier_release_names_the_record_limit(opened):
    async with opened([says("first answer")]) as value:
        await value.start()
        manifest = released_view(value, 63_600)
        await value.sessions.publish_context_view(manifest, publication_key="released")
        with pytest.raises(ContextViewTooLarge) as refused:
            await value.select(manifest)
        assert (refused.value.reason, refused.value.limit) == ("record_bytes", 64 * 1024)
        assert await value.sessions.lookup_context_view_selection("selection") is None
        selectable = _replace_manifest(
            released_view(value, 58_000), view_id="selectable", boundary_id="other"
        )
        await value.sessions.publish_context_view(selectable, publication_key="selectable")
        with pytest.raises(ContextViewTooLarge) as refused:
            await value.fork(selectable)
        assert refused.value.reason == "record_bytes" and refused.value.size > 64 * 1024


async def writer_fork(value, manifest, prompt, *messages):
    """A fork request for another agent, whose instructions its record repeats."""
    name = f"writer-{prompt}"
    value.application.register_agent(
        AgentSpec(name=name, model="model", system_prompt="p" * prompt), tools=[Lookup()]
    )
    creation = await value.fork_request(manifest, *messages, key=name)
    return replace(creation, request=creation.request.model_copy(update={"agent_name": name}))


async def obligations(value):
    page = await value.application.list_participant_obligations(value.participant, context=CONTEXT)
    return page.obligations


async def retire(value):
    initialized = await value.application.initialize_collaboration()
    current = await value.application.inspect_participant(value.participant, context=CONTEXT)
    revision = current.participant.lifecycle_revision
    for state in ("draining", "disabled", "retired"):
        await value.application.change_participant_lifecycle(
            ParticipantLifecycleChange(
                operation=initialized.operation("retire-" + state),
                participant=value.participant,
                expected_lifecycle_revision=revision,
                state=state,
            ),
            context=CONTEXT,
        )
        revision += 1


@pytest.mark.parametrize("late", [False, True])
async def test_refused_fork_leaves_nothing_to_settle(opened, monkeypatch, late):
    async with opened([says("x" * 36_000)]) as value:
        await value.start()
        manifest = await value.publish("whole-turn.v1")
        assert manifest.content is None
        creation = await writer_fork(value, manifest, 15_000)
        before = await obligations(value)
        if late:
            # The size is measured again when the child is built. A refusal there
            # comes after its admission, which it must exclude and settle.
            monkeypatch.setattr(
                "cayu.sessions._recipient_admission.require_child_record_fits",
                lambda *args: None,
            )
        for _ in range(1 if late else 2):
            with pytest.raises(ContextViewTooLarge) as refused:
                await value.application.create_recipient_session(creation, context=CONTEXT)
            assert refused.value.reason == "record_bytes"
            assert refused.value.size > refused.value.limit == 64 * 1024
        assert await obligations(value) == before
        await value.transition(creation.selected_view, "release")
        await retire(value)


# Around 23,700 characters the child's own receipt fits and the one around it doesn't.
# From about 32,000 its participant binding alone is too large.
@pytest.mark.parametrize("prompts", [range(23_300, 24_500, 100), (31_000, 32_500, 40_000)])
async def test_fork_that_cannot_fit_always_names_the_record(opened, prompts):
    async with opened([says("first answer")]) as value:
        await value.start()
        manifest = await value.publish(HISTORY)
        sizes = []
        for prompt in prompts:
            creation = await writer_fork(value, manifest, prompt)
            try:
                await value.application.create_recipient_session(creation, context=CONTEXT)
            except ContextViewTooLarge as refused:
                assert refused.reason == "record_bytes"
                sizes.append(refused.size)
            else:
                assert not sizes
        assert sizes
        assert min(sizes) > 64 * 1024


@pytest.mark.parametrize("size, prompt", [(5_000, 20_000), (38_000, 6_000), (38_000, 20_000)])
async def test_mid_size_history_forks_with_an_ordinary_agent(opened, size, prompt):
    async with opened([says("first answer"), says("second")]) as value:
        await value.start()
        await value.append(Message.text("assistant", "x" * size))
        await value.resume("second question")
        creation = await writer_fork(value, await value.publish(HISTORY), prompt)
        child, _ = await value.application.create_recipient_session(creation, context=CONTEXT)
        assert "x" * size in texts(await value.sessions.load_transcript(child.id))


async def test_history_of_escaped_text_is_published_and_forked(opened):
    # Embedded in a record as text, this would pass the 8 MiB limit. Beside it, it fits.
    async with opened([says("first answer"), says("second")]) as value:
        await value.start()
        await value.append(Message.text("assistant", '"' * 2_200_000))
        await value.resume("second question")
        _, child, _ = await value.fork(await value.publish(HISTORY))
        assert '"' * 2_200_000 in (
            (await value.sessions.load_transcript(child.id))[2].content[0].text
        )


@pytest.mark.parametrize("schema", [HISTORY, "whole-turn.v1"])
async def test_view_with_many_values_is_published_and_forked(opened, schema):
    lookup = [
        ModelStreamEvent.tool_call(
            id="c1", name="lookup", arguments={"query": "x", "ids": [1] * 9_000}
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]
    async with opened([lookup, says("answer")]) as value:
        # A last-step view keeps the round only while it is the last step.
        await value.start(max_steps=8 if schema == HISTORY else 1)
        manifest = await value.publish(schema)
        assert manifest.content is not None
        _, child, _ = await value.fork(manifest)
        assert texts(await value.sessions.load_transcript(child.id)).count("1, 1, 1") > 2_000


async def test_fork_input_with_too_many_values_names_its_limit(opened):
    async with opened([says("x" * 20_000)]) as value:
        await value.start()
        manifest = await value.publish("whole-turn.v1")
        assert manifest.content is None
        before = await obligations(value)
        creation = await value.fork_request(
            manifest, *(Message.text("user", str(number)) for number in range(2_000))
        )
        with pytest.raises(ContextViewTooLarge) as refused:
            await value.application.create_recipient_session(creation, context=CONTEXT)
        assert (refused.value.reason, refused.value.limit) == ("fork_input_nodes", 8192)
        assert await obligations(value) == before


@pytest.mark.parametrize("operation", ["read_context_view", "read_context_view_lifecycle_events"])
async def test_access_revoked_during_a_read_returns_nothing(opened, monkeypatch, operation):
    async with opened([says("first answer")]) as value:
        await value.start()
        manifest = await value.publish(HISTORY)
        await value.fork_request(manifest)
        policy = type(value.registration.access_policy)
        authorize, read = policy.authorize, value.sessions.read_context_view
        revoked = False

        async def revoked_meanwhile(*args, **kwargs):
            nonlocal revoked
            readback = await read(*args, **kwargs)
            revoked = True
            return readback

        monkeypatch.setattr(
            policy,
            "authorize",
            lambda self, *args, **kwargs: None if revoked else authorize(self, *args, **kwargs),
        )
        monkeypatch.setattr(value.sessions, "read_context_view", revoked_meanwhile)
        with pytest.raises(CollaborationAccessDenied):
            await getattr(value.application, operation)(
                manifest.view_id,
                source_session_id=value.session.id,
                participant=value.participant,
                context=CONTEXT,
            )
        assert revoked
