"""`cayu guide outside-text`: found by the job's words, and each sentence true in a run."""

from __future__ import annotations

import asyncio
import re
from contextlib import aclosing
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from cayu import AgentSpec, CayuApp
from cayu.approvals import (
    HumanReviewContext,
    ResolutionActor,
    ResolutionActorSource,
    ToolArgumentReview,
)
from cayu.cli import main
from cayu.cli.guide import _GUIDES
from cayu.cli.scaffold import project_files
from cayu.messages import Message
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_profiles import ExecutionProfileAdoptionIntent
from cayu.sessions import (
    EnqueueSessionMessageRequest,
    EventQuery,
    ForkSessionRequest,
    ResumeRequest,
    RunRequest,
    SessionApprovalCheckpointPending,
    SessionMessageDeliveryMode,
    SessionQuery,
    SessionStatus,
    SessionStatusConflict,
    run_to_completion,
)
from cayu.testing import RestartHarness
from cayu.tools import SubagentTool, TaintAwareToolPolicy, metadata_with_taint_labels

READ = ("read_mail", {"mail_id": "m-1"})
NO_SUCH_MAIL = ("read_mail", {"mail_id": "m-9"})
CHANGE = ("change_account", {"account": "999"})
LABELS = metadata_with_taint_labels({}, ["mail"])


def _python(text: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", text, re.DOTALL)


@pytest.fixture
def guide(capsys) -> dict[str, Any]:
    assert main(["guide", "outside-text"]) == 0
    snippets = _python(capsys.readouterr().out)
    assert len(snippets) == 2
    namespace: dict[str, Any] = {}
    for snippet in snippets:
        exec(compile(snippet, "outside-text", "exec"), namespace)
    return namespace


def _calls(*calls: tuple[str, dict[str, Any]]) -> list[ModelStreamEvent]:
    return [
        *(ModelStreamEvent.tool_call(name=name, arguments=given) for name, given in calls),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _says(text: str = "Done.") -> list[ModelStreamEvent]:
    return [ModelStreamEvent.text_delta(text), ModelStreamEvent.completed()]


def _run(session_id: str = "s", **options: Any) -> RunRequest:
    messages = [Message.text("user", "Hello.")]
    return RunRequest(agent_name="suppliers", session_id=session_id, messages=messages, **options)


def _resume(session_id: str = "s", **options: Any) -> ResumeRequest:
    return ResumeRequest(
        session_id=session_id, messages=[Message.text("user", "Go on.")], **options
    )


def _check(guide, tmp_path: Path, script, scenario, factory=None) -> None:
    async def run() -> None:
        factory_ = factory or guide["build_app"]
        async with RestartHarness(factory_, store_dir=tmp_path, model_script=script) as harness:
            await scenario(harness)

    asyncio.run(run())


def test_the_guide_is_found_by_the_words_of_the_job(capsys) -> None:
    words = ("outside text", "mail", "wait for a person", "change")
    assert all(word in _GUIDES["outside-text"][1] for word in words)
    assert main(["guide", "outside-text"]) == 0
    heading = capsys.readouterr().out.splitlines()[0].casefold()
    assert all(word in heading for word in words)
    [row] = [
        line
        for line in project_files("demo")["AGENTS.md"].splitlines()
        if "`cayu guide outside-text`" in line
    ]
    assert all(word in row for word in ("outside text", "mail", "wait for a person", "Changes"))


def test_a_change_waits_in_a_later_process_after_a_mail_was_read(guide, tmp_path: Path) -> None:
    async def scenario(harness: RestartHarness) -> None:
        before = await harness.run(_run())
        assert before.completed and len(guide["ACCOUNTS"]) == 1  # No mail was read yet.

        await harness.restart()
        assert (await harness.run(_resume())).completed  # Reads the mail.
        await harness.restart()
        waiting = await harness.run(_resume())
        [approval] = waiting.pending_approvals
        context = approval.approval_context
        assert context is not None
        assert (context.policy, context.matched_taint_labels) == ("taint_aware", ["mail"])
        assert [source.tool_name for source in context.taint_sources] == ["read_mail"]
        assert "999" not in context.model_dump_json()
        assert len(guide["ACCOUNTS"]) == 1

        # Approving runs that step, and the next one waits again.
        await harness.restart()
        again = await harness.approve(approval, actor="ops@example.test")
        assert len(guide["ACCOUNTS"]) == 2 and len(again.pending_approvals) == 1

        # A denial and a compacted transcript clear nothing either.
        denied = await harness.deny(again.pending_approvals[0], actor="ops@example.test")
        assert denied.completed
        await harness.app.session_store.compact_transcript("s", keep_last=1)
        await harness.restart()
        assert len((await harness.run(_resume())).pending_approvals) == 1
        assert len(guide["ACCOUNTS"]) == 2

        # A new session has read nothing.
        assert (await harness.run(_run("other"))).completed
        assert len(guide["ACCOUNTS"]) == 3

    script = [
        *(_calls(CHANGE), _says()),
        *(_calls(READ), _says()),
        *(_calls(CHANGE), _calls(CHANGE), _says()),
        _calls(CHANGE),
        *(_calls(CHANGE), _says()),
    ]
    _check(guide, tmp_path, script, scenario)


@pytest.mark.parametrize(
    ("calls", "waits"),
    [([NO_SUCH_MAIL], False), ([READ, CHANGE], True), ([CHANGE, READ], False)],
)
def test_what_counts_in_one_round(guide, tmp_path: Path, calls, waits: bool) -> None:
    async def scenario(harness: RestartHarness) -> None:
        first = await harness.run(_run())
        if waits:
            # Neither call ran.
            assert len(first.pending_approvals) == 1
            assert not any(e.type == "tool.call.completed" for e in first.events)
            return
        assert first.completed and len(guide["ACCOUNTS"]) == calls.count(CHANGE)
        # The read counts from then on, a failed one too.
        await harness.restart()
        assert len((await harness.run(_resume())).pending_approvals) == 1

    _check(guide, tmp_path, [_calls(*calls), _says(), _calls(CHANGE)], scenario)


OTHER = ("change_account", {"account": "888"})


@pytest.mark.parametrize("decision", ["approve", "deny"])
@pytest.mark.parametrize("calls", [[OTHER, CHANGE], [OTHER, READ, CHANGE]])
def test_one_decision_settles_every_call_of_the_step(
    guide, tmp_path: Path, calls, decision: str
) -> None:
    """With and without a call in it that needed no approval by itself."""

    async def scenario(harness: RestartHarness) -> None:
        metadata = {} if READ in calls else LABELS
        waiting = await harness.run(_run(metadata=metadata))
        [approval] = waiting.pending_approvals
        assert approval.tool_name == "change_account" and guide["ACCOUNTS"] == {}

        settle = harness.approve if decision == "approve" else harness.deny
        done = await settle(approval, actor="ops@example.test")
        assert done.completed
        ran = [e.tool_name for e in done.events if e.type == "tool.call.completed"]
        assert ran == ([name for name, _ in calls] if decision == "approve" else [])
        assert list(guide["ACCOUNTS"].values()) == (["888", "999"] if ran else [])

    _check(guide, tmp_path, [_calls(*calls), _says()], scenario)


def test_a_review_policy_lists_every_call_of_the_step(guide, tmp_path: Path) -> None:
    def build_app(**options) -> CayuApp:
        policy = ToolArgumentReview({"change_account": ("account",)}, binding_key=b"k" * 32)
        guide["CayuApp"] = partial(CayuApp, human_review_policy=policy)
        return guide["build_app"](**options)

    async def scenario(harness: RestartHarness) -> None:
        waiting = await harness.run(_run())
        assert [approval.tool_name for approval in waiting.pending_approvals] == ["change_account"]
        context = HumanReviewContext(recipient="ops", purpose="approvals")
        review = await harness.app.inspect_human_review("s", context=context)
        assert [call.tool_name for call in review.calls] == [
            "change_account",
            "read_mail",
            "change_account",
        ]
        assert [field.text for field in review.fields if field.text in {"888", "999"}] == [
            "888",
            "999",
        ]

    _check(guide, tmp_path, [_calls(OTHER, READ, CHANGE)], scenario, build_app)


@pytest.mark.parametrize("says_so", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_a_reading_tool_can_say_that_a_call_read_nothing(
    guide, tmp_path: Path, says_so: bool, parallel: bool
) -> None:
    class ReadMail(guide["ReadMail"]):
        async def run(self, ctx, args):
            result = await super().run(ctx, args)
            if result.is_error and says_so:
                return result.model_copy(update={"no_outside_content": True})
            return result

    guide["ReadMail"] = ReadMail  # The guide's build_app looks its tools up by name.

    async def scenario(harness: RestartHarness) -> None:
        first = await harness.run(_run())
        assert first.completed
        failed = [event for event in first.events if event.type == "tool.call.failed"]
        assert len(failed) == (2 if parallel else 1)
        for event in failed:
            # Stored only when the tool said it.
            assert event.payload["result"].get("no_outside_content") is (True if says_so else None)

        await harness.restart()
        second = await harness.run(_resume())
        assert len(second.pending_approvals) == (0 if says_so else 1)
        if not says_so:
            return
        assert second.completed and len(guide["ACCOUNTS"]) == 1

        # A mail that was read counts as ever, and the approval names that call.
        assert (await harness.run(_resume())).completed
        [approval] = (await harness.run(_resume())).pending_approvals
        [source] = approval.approval_context.taint_sources
        events = await harness.app.session_store.query_events(
            EventQuery(session_id="s", event_type="tool.call.completed")
        )
        [read] = [r for r in events if r.event.tool_name == "read_mail"]
        assert source.event_sequence == read.sequence

    script = [
        _calls(*([NO_SUCH_MAIL] * (2 if parallel else 1))),
        _says(),
        _calls(CHANGE),
        _says(),
        _calls(READ),
        _says(),
        _calls(CHANGE),
    ]
    _check(guide, tmp_path, script, scenario)


def test_a_fork_takes_the_labels_with_it(guide, tmp_path: Path) -> None:
    async def scenario(harness: RestartHarness) -> None:
        await harness.run(_run())
        fork = harness.app.fork_session(ForkSessionRequest(source_session_id="s", session_id="f"))
        async with aclosing(fork) as events:
            async for _ in events:
                pass
        await harness.restart()
        assert len((await harness.run(_resume("f"))).pending_approvals) == 1

    _check(guide, tmp_path, [_calls(READ), _says(), _calls(CHANGE)], scenario)


@pytest.mark.parametrize("named", [False, True])
def test_what_a_subagent_reads_marks_the_parent_only_when_named(
    guide, tmp_path: Path, named: bool
) -> None:
    def build_app(*, provider, session_store, task_store) -> CayuApp:
        app = CayuApp(session_store=session_store, task_store=task_store)
        app.register_provider(provider, default=True)
        sources = {"read_mail": ["mail"], **({"subagent": ["mail"]} if named else {})}
        policy = TaintAwareToolPolicy(
            taint_sources=sources, protected_tools={"change_account": ["mail"]}
        )
        spec = AgentSpec(name="reader", model="your-model")
        app.register_agent(spec, tools=[guide["ReadMail"]()], tool_policy=policy)
        app.register_agent(
            AgentSpec(name="suppliers", model="your-model"),
            tools=[SubagentTool(app, agents={"reader": "reader"}), guide["ChangeAccount"]()],
            tool_policy=policy,
        )
        return app

    async def scenario(harness: RestartHarness) -> None:
        step = await harness.run(_run())
        assert len(step.pending_approvals) == (1 if named else 0)
        assert len(guide["ACCOUNTS"]) == (0 if named else 1)

    delegate = ("subagent", {"agent": "reader", "task": "Read the mail."})
    script = [_calls(delegate), _calls(READ), _says(), _calls(CHANGE), _says()]
    _check(guide, tmp_path, script, scenario, build_app)


def test_a_subagent_starts_with_the_labels_and_holds_its_own_approval(
    guide, tmp_path: Path
) -> None:
    def build_app(*, provider, session_store, task_store) -> CayuApp:
        app = CayuApp(session_store=session_store, task_store=task_store)
        app.register_provider(provider, default=True)
        policy = TaintAwareToolPolicy(
            taint_sources={"read_mail": ["mail"]}, protected_tools={"change_account": ["mail"]}
        )
        spec = AgentSpec(name="writer", model="your-model")
        app.register_agent(spec, tools=[guide["ChangeAccount"]()], tool_policy=policy)
        app.register_agent(
            AgentSpec(name="suppliers", model="your-model"),
            tools=[SubagentTool(app, agents={"writer": "writer"}), guide["ReadMail"]()],
            tool_policy=policy,
        )
        return app

    async def scenario(harness: RestartHarness) -> None:
        step = await harness.run(_run())
        assert not step.completed and step.pending_approvals == ()
        sessions = await harness.app.session_store.list_sessions(SessionQuery())
        [child] = [session.id for session in sessions.sessions if session.agent_name == "writer"]
        checkpoint = await harness.app.session_store.load_checkpoint(child)
        assert checkpoint is not None and "pending_tool_approval" in checkpoint
        assert guide["ACCOUNTS"] == {}

    delegate = ("subagent", {"agent": "writer", "task": "Change it."})
    _check(guide, tmp_path, [_calls(READ), _calls(delegate), _calls(CHANGE)], scenario, build_app)


def test_a_mail_queued_between_runs_needs_admit_idle(guide, tmp_path: Path) -> None:
    async def scenario(harness: RestartHarness) -> None:
        await harness.run(_run())
        mail = EnqueueSessionMessageRequest(
            session_id="s",
            content="A mail.",
            idempotency_key="m-1",
            delivery_mode=SessionMessageDeliveryMode.NEXT_TURN,
            source_tool="read_mail",
        )
        with pytest.raises(SessionStatusConflict):
            await harness.app.enqueue_session_message(mail)

    _check(guide, tmp_path, [_says()], scenario)


@pytest.mark.parametrize("how", ["run", "queued", "resume"])
def test_text_the_application_brings_in(guide, tmp_path: Path, how: str) -> None:
    async def scenario(harness: RestartHarness) -> None:
        await harness.run(_run(metadata=LABELS if how == "run" else {}))
        if how == "queued":
            await harness.app.enqueue_session_message(
                EnqueueSessionMessageRequest(
                    session_id="s",
                    content="A mail.",
                    idempotency_key="m-1",
                    delivery_mode=SessionMessageDeliveryMode.NEXT_TURN,
                    admit_idle=True,
                    source_tool="read_mail",
                )
            )
        await harness.restart()
        step = await harness.run(_resume(metadata=LABELS if how == "resume" else {}))
        assert len(step.pending_approvals) == 1
        if how == "resume":
            # The labels were that run's only.
            await harness.deny(step.pending_approvals[0], actor="ops@example.test")
            assert (await harness.run(_resume())).pending_approvals == ()
            assert len(guide["ACCOUNTS"]) == 1

    script = [_says(), _calls(CHANGE), _says(), _calls(CHANGE), _says()]
    _check(guide, tmp_path, script, scenario)


@pytest.mark.parametrize("keeps_old_name", [False, True])
def test_a_renamed_reading_tool(guide, tmp_path: Path, capsys, keeps_old_name: bool) -> None:
    assert main(["guide", "diagnostics#next-steps"]) == 0
    adoption: dict[str, Any] = {}
    exec(compile(_python(capsys.readouterr().out)[0], "diagnostics", "exec"), adoption)
    sources = [{"read_mail": ["mail"]}, {"read_inbox": ["mail"]}]
    if keeps_old_name:
        sources[1]["read_mail"] = ["mail"]

    def build_app(*, provider, session_store, task_store) -> CayuApp:
        app = CayuApp(
            session_store=session_store,
            task_store=task_store,
            execution_profile_policy=adoption["AdoptExplicitRequests"](),
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="suppliers", model="your-model"),
            tools=[guide["ReadMail"](), guide["ChangeAccount"]()],
            tool_policy=TaintAwareToolPolicy(
                taint_sources=sources.pop(0), protected_tools={"change_account": ["mail"]}
            ),
        )
        return app

    async def scenario(harness: RestartHarness) -> None:
        await harness.run(_run())
        await harness.restart()
        actor = ResolutionActor(subject="dev", source=ResolutionActorSource.REQUEST)
        intent = ExecutionProfileAdoptionIntent(
            idempotency_key="a", reason="Renamed.", requested_by=actor
        )
        step = await harness.run(_resume(profile_adoption=intent))
        assert len(step.pending_approvals) == (1 if keeps_old_name else 0)
        assert len(guide["ACCOUNTS"]) == (0 if keeps_old_name else 1)

    script = [_calls(READ), _says(), _calls(CHANGE), _says()]
    _check(guide, tmp_path, script, scenario, build_app)


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_a_message_kept_while_a_call_waits_arrives_after_the_decision(
    guide, tmp_path: Path, decision: str
) -> None:
    async def scenario(harness: RestartHarness) -> None:
        waiting = await harness.run(_run())
        with pytest.raises(SessionApprovalCheckpointPending):
            await harness.run(_resume())
        outcome = await run_to_completion(harness.app, _resume())
        assert outcome.status is SessionStatus.FAILED
        assert "SessionApprovalCheckpointPending" in str(outcome.error)

        await guide["keep_for_later"](harness.app, "s", "And the phone number?", "chat-7")
        await harness.restart()
        settle = harness.approve if decision == "approve" else harness.deny
        done = await settle(waiting.pending_approvals[0], actor="ops@example.test")
        assert done.completed and done.final_text == "The number is 1."
        transcript = await harness.app.session_store.load_transcript("s")
        texts = [
            part.text for message in transcript for part in message.content if part.type == "text"
        ]
        assert texts[-2:] == ["And the phone number?", "The number is 1."]
        assert len(guide["ACCOUNTS"]) == (1 if decision == "approve" else 0)

    script = [_calls(READ), _calls(CHANGE), _says("Settled."), _says("The number is 1.")]
    _check(guide, tmp_path, script, scenario)


def test_a_kept_message_waits_through_a_second_pause(guide, tmp_path: Path) -> None:
    async def scenario(harness: RestartHarness) -> None:
        async def delivered() -> bool:
            transcript = await harness.app.session_store.load_transcript("s")
            return any(
                part.type == "text" and part.text == "And the phone number?"
                for message in transcript
                for part in message.content
            )

        step = await harness.run(_run())
        await guide["keep_for_later"](harness.app, "s", "And the phone number?", "chat-7")
        step = await harness.approve(step.pending_approvals[0], actor="ops@example.test")
        assert len(step.pending_approvals) == 1 and not await delivered()
        step = await harness.approve(step.pending_approvals[0], actor="ops@example.test")
        assert step.completed and step.final_text == "The number is 1." and await delivered()

    script = [_calls(READ), _calls(CHANGE), _calls(OTHER), _says("Settled.")]
    _check(guide, tmp_path, [*script, _says("The number is 1.")], scenario)
