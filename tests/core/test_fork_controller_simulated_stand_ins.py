"""A tool author's stand-in answers a simulated call, only where the host trusts it."""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_fork_controller_simulated_calls import (
    NOT_CARRIED_OUT,
    TERMINALS,
    Hooks,
    NeverRun,
    ProcessLoss,
    _app,
    _blocked,
    _events,
    _fork,
    _lose_paused_round_at,
    _lose_process_at,
    _resume,
    _terminals,
    _tools,
    _woken_fork,
)
from tests.core.test_session_fork_overlays import (
    CONTROLLER,
    HOST_AGENT,
    SUBJECT,
    ScriptedProvider,
    _calls,
    _completed,
    _drain,
    _forbidden,
    _run_trunk,
)

from cayu import Message, ResumeRequest, RunRequest
from cayu.configuration import CayuConfig, ToolExecutionConfig
from cayu.events import EventType
from cayu.execution_profiles import ExecutionProfileComponentClass
from cayu.fork_controllers import ForkController, ForkControllerDenied
from cayu.sessions._fork_simulation import FORK_SIMULATED_TOOLS_METADATA_KEY
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.recovery import IncompleteSessionRecoveryAction, IncompleteSessionRecoveryRequest
from cayu.storage import SQLiteSessionStore
from cayu.tools.base import ToolEffect, ToolResult
from cayu.tools.result_projection import ToolResultProjectionPolicy

LEAK = "stand-in-private-detail"
# Stand-ins need a tool timeout; this one is long enough never to cut a quick one short.
TIMED = CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=30))
TRUSTED = ("post_journal",)
SCHEMA = {
    "type": "object",
    "properties": {"entry": {"type": "integer"}, "amount": {"type": "integer"}},
    "required": ["entry"],
}


def _timed_app(*args: Any, **options: Any):
    options.setdefault("config", TIMED)
    return _app(*args, **options)


def _stand_in_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "cayu-stand-in"]


def _join_stand_in_threads(timeout: float) -> list[threading.Thread]:
    """Wait up to ``timeout`` for every stand-in thread to end; return those still running."""

    deadline = time.monotonic() + timeout
    for thread in _stand_in_threads():
        thread.join(max(0.0, deadline - time.monotonic()))
    return _stand_in_threads()


def _free_stand_in_slots() -> int:
    from cayu.runtime import _fork_simulation as simulation

    free = 0
    while simulation._stand_in_slots.acquire(blocking=False):
        free += 1
    for _ in range(free):
        simulation._stand_in_slots.release()
    return free


@pytest.fixture(autouse=True)
def _no_stand_in_left_behind():
    """The stand-in threads, their slots and the sessions' shares are process-wide.

    A test that leaves one running, or a slot or share taken, would make a later
    test on the same worker find no free thread. Each test starts with all of
    them free and must end the same way: one that starts a slow stand-in
    releases and joins it before it returns.
    """

    from cayu.runtime import _fork_simulation as simulation

    # Another module's quick stand-in may still be finishing its last lines.
    assert _join_stand_in_threads(10.0) == [], "a stand-in thread was left running"
    assert simulation._held_by_session == {}
    assert _free_stand_in_slots() == simulation.STAND_IN_CAPACITY
    yield
    # A grace for a thread past its answer; not long enough to hide a slow one.
    left = _join_stand_in_threads(0.5)
    assert left == [], f"the test left {len(left)} stand-in thread(s) running"
    assert simulation._held_by_session == {}, "the test left a session's share taken"
    assert simulation.stand_in_threads()["abandoned"] == 0
    assert _free_stand_in_slots() == simulation.STAND_IN_CAPACITY, "the test left a slot taken"


class PostingStandIn(NeverRun):
    """A journal tool whose author describes the typical answer."""

    def __init__(self, behaviour: str = "answer") -> None:
        super().__init__("post_journal", ToolEffect.EXTERNAL)
        self.spec = self.spec.model_copy(update={"input_schema": SCHEMA})
        self.behaviour = behaviour
        self.stand_ins: list[dict[str, Any]] = []
        self.threads: list[str] = []
        # Set by a test once it is done with a slow stand-in, which then returns.
        self.release = threading.Event()

    def stand_in(self, arguments: Mapping[str, Any]) -> Any:
        self.stand_ins.append(dict(arguments))
        self.threads.append(threading.current_thread().name)
        if self.behaviour == "answer":
            # A copy: changing it changes nothing the session recorded.
            arguments["amount"] = -1  # type: ignore[index]
            return ToolResult(content=f"Posted entry J-{arguments['entry']}.")
        if self.behaviour == "none":
            return None
        if self.behaviour == "raises":
            raise RuntimeError(LEAK)
        if self.behaviour == "wrong_type":
            return {"content": LEAK}
        if self.behaviour == "async":

            async def later() -> ToolResult:
                return ToolResult(content=LEAK)

            return later()
        if self.behaviour == "slow":
            self.release.wait(10)
            return ToolResult(content=LEAK)
        raise AssertionError(self.behaviour)


def _scenario(
    tool: PostingStandIn,
    *,
    stand_ins: tuple[str, ...] = TRUSTED,
    arguments: dict[str, Any] | None = None,
    **app_options: Any,
):
    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _calls("post_journal", arguments or {"entry": 7, "amount": 100}),
                _completed("done"),
            ]
        )
        store = InMemorySessionStore()
        app, _tools_by_name = _timed_app(
            store,
            provider,
            tools={**_tools(), "post_journal": tool},
            stand_ins=stand_ins,
            **app_options,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        enrollment = controller.enrollment()
        await _drain(controller.fork(_fork()))
        ticks = 0

        async def heartbeat() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.05)
                ticks += 1

        beating = asyncio.create_task(heartbeat())
        try:
            events = await _resume(controller)
        finally:
            beating.cancel()
        child = await store.load("compass-child")
        return events, await _events(store, "compass-child"), enrollment, child, ticks

    return asyncio.run(scenario())


def test_a_stand_in_answers_only_where_the_host_trusts_it() -> None:
    untrusted = PostingStandIn()
    _events_seen, stored, enrollment, child, _ticks = _scenario(untrusted, stand_ins=())
    assert untrusted.stand_ins == [] and untrusted.calls == []
    assert _terminals(stored)["post_journal"].payload["simulated_by"] == "not_carried_out"
    assert "stand_in_tools" not in enrollment.model_dump(mode="json")
    assert "stand_ins" not in child.metadata[FORK_SIMULATED_TOOLS_METADATA_KEY]

    trusted = PostingStandIn()
    events, stored, enrollment, child, _ticks = _scenario(trusted)
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert trusted.calls == []
    assert trusted.stand_ins == [{"entry": 7, "amount": 100}]
    # Never on the event loop's thread.
    assert all(name.startswith("cayu-stand-in") for name in trusted.threads)
    terminal = _terminals(stored)["post_journal"]
    assert terminal.payload["simulated_by"] == "author_stand_in"
    assert terminal.payload["result"]["content"] == "Posted entry J-7."
    assert terminal.payload["arguments"] == {"entry": 7, "amount": 100}
    assert enrollment.stand_in_tools == TRUSTED
    assert enrollment.agent_host_tools[0].stand_in_tools == TRUSTED
    assert child.metadata[FORK_SIMULATED_TOOLS_METADATA_KEY]["stand_ins"] == list(TRUSTED)


def test_trusting_a_stand_in_changes_the_forks_profile() -> None:
    async def effects(stand_ins: tuple[str, ...]):
        provider = ScriptedProvider([_completed("closed")])
        store = InMemorySessionStore()
        app, _tools_by_name = _timed_app(
            store,
            provider,
            tools={**_tools(), "post_journal": PostingStandIn()},
            stand_ins=stand_ins,
        )
        await _run_trunk(app)
        await _drain(app.fork_controller_access(SUBJECT).fork(_fork()))
        profiles = await app.inspect_session_execution_profiles("compass-child")
        assert profiles.expected is not None
        return profiles.expected.component(ExecutionProfileComponentClass.EFFECT_AUTHORITY)

    assert asyncio.run(effects(TRUSTED)) != asyncio.run(effects(()))


def test_a_stand_in_that_declines_gives_the_fixed_result() -> None:
    tool = PostingStandIn("none")
    _events_seen, stored, *_rest = _scenario(tool)
    terminal = _terminals(stored)["post_journal"]
    assert tool.stand_ins and tool.calls == []
    assert terminal.payload["simulated_by"] == "not_carried_out"
    assert terminal.payload["result"]["content"] == NOT_CARRIED_OUT


@pytest.mark.parametrize(
    ("behaviour", "reason"),
    [
        ("raises", "stand_in_raised"),
        ("wrong_type", "stand_in_result_invalid"),
        ("async", "stand_in_result_invalid"),
    ],
)
def test_a_failing_stand_in_fails_the_call_without_its_detail(behaviour: str, reason: str) -> None:
    tool = PostingStandIn(behaviour)
    events, stored, *_rest = _scenario(tool)
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert tool.calls == []
    terminal = _terminals(stored)["post_journal"]
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert terminal.payload["simulated_by"] == "author_stand_in"
    assert terminal.payload["result"]["structured"]["error"] == reason
    assert all(LEAK not in str(event.payload) for event in stored)


def test_an_overrunning_stand_in_fails_the_call_and_never_blocks_the_loop() -> None:
    tool = PostingStandIn("slow")
    try:
        events, stored, _enrollment, _child, ticks = _scenario(
            tool, config=CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=0.3))
        )
    finally:
        tool.release.set()
        _join_stand_in_threads(5.0)
    assert events[-1].type is EventType.SESSION_COMPLETED
    terminal = _terminals(stored)["post_journal"]
    assert terminal.payload["result"]["structured"]["error"] == "stand_in_timed_out"
    assert LEAK not in str(terminal.payload)
    # The loop kept running while the stand-in's thread slept.
    assert ticks >= 3


def test_invalid_arguments_never_reach_a_stand_in() -> None:
    tool = PostingStandIn()
    _events_seen, stored, *_rest = _scenario(tool, arguments={"wrong": "x"})
    assert tool.stand_ins == []
    assert _blocked(stored, "post_journal").payload["simulated_by"] == "blocked"


def test_the_live_agent_never_asks_a_stand_in() -> None:
    class RunsForReal(PostingStandIn):
        async def run(self, ctx, args):
            self.calls.append(args)
            return ToolResult(content="posted for real")

    async def scenario(tool: RunsForReal):
        provider = ScriptedProvider(
            [_calls("post_journal", {"entry": 7, "amount": 100}), _completed("done")]
        )
        store = InMemorySessionStore()
        app, _tools_by_name = _timed_app(
            store, provider, tools={**_tools(), "post_journal": tool}, stand_ins=TRUSTED
        )
        await _drain(
            app.run(
                RunRequest(
                    session_id="trunk",
                    agent_name=HOST_AGENT,
                    messages=[Message.text("user", "Post it.")],
                )
            )
        )
        return await _events(store, "trunk")

    tool = RunsForReal()
    stored = asyncio.run(scenario(tool))
    assert tool.stand_ins == []
    assert tool.calls == [{"entry": 7, "amount": 100}]
    assert "simulated" not in _terminals(stored)["post_journal"].payload


@pytest.mark.parametrize(
    ("stop", "arguments"),
    [
        ("started", {"entry": 9, "amount": 1}),
        # The model's call doesn't match the schema; live, it is refused.
        ("planned", {"wrong": "x"}),
    ],
)
def test_recovery_asks_the_stand_in_again_only_for_a_valid_call(
    tmp_path: Path, stop: str, arguments: dict[str, Any]
) -> None:
    database = tmp_path / "sessions.db"

    async def crash():
        provider = ScriptedProvider([_completed("closed"), _calls("post_journal", arguments)])
        app, _tools_by_name = _timed_app(
            SQLiteSessionStore(database),
            provider,
            tools={**_tools(), "post_journal": PostingStandIn()},
            stand_ins=TRUSTED,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, stop, "post_journal")
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def recover():
        tool = PostingStandIn()
        store = SQLiteSessionStore(database)
        app, _tools_by_name = _timed_app(
            store,
            ScriptedProvider([]),
            tools={**_tools(), "post_journal": tool},
            stand_ins=TRUSTED,
        )
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        return tool, result, await _events(store, "compass-child")

    asyncio.run(crash())
    tool, result, events = asyncio.run(recover())
    assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions
    assert tool.calls == []
    if "wrong" in arguments:
        assert tool.stand_ins == []
        blocked = _blocked(events, "post_journal")
        assert blocked.payload["recovered"] is True
        assert blocked.payload["simulated_by"] == "blocked"
        return
    assert tool.stand_ins == [arguments]
    terminal = _terminals(events)["post_journal"]
    assert terminal.payload["recovered"] is True
    assert terminal.payload["simulated_by"] == "author_stand_in"
    assert terminal.payload["result"]["content"] == "Posted entry J-9."


def test_no_longer_trusting_a_stand_in_revokes_the_fork(tmp_path: Path) -> None:
    database = tmp_path / "sessions.db"

    async def create():
        app, _tools_by_name = _timed_app(
            SQLiteSessionStore(database),
            ScriptedProvider([_completed("closed")]),
            tools={**_tools(), "post_journal": PostingStandIn()},
            stand_ins=TRUSTED,
        )
        await _run_trunk(app)
        await _drain(app.fork_controller_access(SUBJECT).fork(_fork()))

    async def after_restart(stand_ins: tuple[str, ...]):
        app, _tools_by_name = _timed_app(
            SQLiteSessionStore(database),
            ScriptedProvider([_completed("done")]),
            tools={**_tools(), "post_journal": PostingStandIn()},
            stand_ins=stand_ins,
        )
        controller = app.fork_controller_access(SUBJECT)
        return (
            await _forbidden(controller.fork(_fork())),
            await _forbidden(
                controller.resume(
                    ResumeRequest(
                        session_id="compass-child", messages=[Message.text("user", "Go.")]
                    )
                )
            ),
        )

    asyncio.run(create())
    refused = asyncio.run(after_restart(()))
    assert all(isinstance(item, BaseException) for item in refused)
    assert asyncio.run(after_restart(TRUSTED)) == (None, None)


def test_stand_ins_need_simulation_and_come_from_the_environment() -> None:
    from tests.server.test_fork_controller_environment import _environment

    from cayu.server.fork_controller import fork_controller_from_environment

    with pytest.raises(ValueError, match="needs simulate_host_tools"):
        ForkController(
            name=CONTROLLER, subjects=(SUBJECT,), agents=(HOST_AGENT,), stand_in_tools=TRUSTED
        )
    enrolled = fork_controller_from_environment(
        _environment(
            CAYU_FORK_CONTROLLER_SIMULATE_HOST_TOOLS="true",
            CAYU_FORK_CONTROLLER_STAND_IN_TOOLS="post_journal,read_ledger",
        )
    )
    assert enrolled is not None
    assert enrolled.controller.stand_in_tools == ("post_journal", "read_ledger")
    with pytest.raises(ValueError, match="needs simulate_host_tools"):
        fork_controller_from_environment(
            _environment(CAYU_FORK_CONTROLLER_STAND_IN_TOOLS="post_journal")
        )


_HUNG_STAND_IN = """
import asyncio, threading
from cayu.runtime._fork_simulation import SimulatedCall, simulated_answer

class Hang:
    def stand_in(self, arguments):
        threading.Event().wait()  # never returns

call = SimulatedCall(policy_coverage="allowed", refusal=None, stand_in=True)
result, _source = asyncio.run(
    simulated_answer(
    call, Hang(), {}, stand_in_trusted=True, time_limit=0.3, result_limit_bytes=1024
)
)
print(result.structured["error"], flush=True)
"""


def test_a_hung_stand_in_never_keeps_the_process_from_exiting() -> None:
    import subprocess
    import sys

    finished = subprocess.run(
        [sys.executable, "-c", _HUNG_STAND_IN], capture_output=True, text=True, timeout=60
    )
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout.strip() == "stand_in_timed_out"


def test_hung_stand_ins_hold_capacity_visibly_until_they_return() -> None:
    from cayu.runtime import _fork_simulation as simulation

    release = threading.Event()

    class Hang:
        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            release.wait()
            return ToolResult(content="late")

    class Quick:
        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            return ToolResult(content="quick")

    call = simulation.SimulatedCall(policy_coverage="allowed", refusal=None, stand_in=True)

    async def answer(tool: object, limit: float):
        result, _source = await simulation.simulated_answer(
            call, tool, {}, stand_in_trusted=True, time_limit=limit, result_limit_bytes=1024
        )
        return result

    async def scenario():
        capacity = simulation.STAND_IN_CAPACITY
        hung = await asyncio.gather(*(answer(Hang(), 0.2) for _ in range(capacity)))
        held = simulation.stand_in_threads()
        blocked = await answer(Quick(), 0.3)
        release.set()
        for _ in range(200):
            if simulation.stand_in_threads()["abandoned"] == 0:
                break
            await asyncio.sleep(0.05)
        after = await answer(Quick(), 5)
        return hung, held, blocked, after

    try:
        hung, held, blocked, after = asyncio.run(scenario())
    finally:
        release.set()
        _join_stand_in_threads(5.0)
    assert {result.structured["error"] for result in hung} == {"stand_in_timed_out"}
    assert held == {
        "capacity": simulation.STAND_IN_CAPACITY,
        "abandoned": simulation.STAND_IN_CAPACITY,
    }
    # A call that never got a thread says only that: the process's counts, which
    # are about other sessions' stand-ins, never reach a fork's model or events.
    assert blocked.structured == {
        "status": "simulated",
        "source": "author_stand_in",
        "error": "stand_in_capacity",
    }
    # Once the hung ones return, stand-ins answer again, with no restart.
    assert after.content == "quick"
    assert simulation.stand_in_threads()["abandoned"] == 0


def test_a_stand_in_runs_in_its_calls_context() -> None:
    import contextvars

    from cayu.runtime import _fork_simulation as simulation

    trace: contextvars.ContextVar[str] = contextvars.ContextVar("trace", default="none")

    class Traced:
        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            return ToolResult(content=trace.get())

    async def scenario():
        trace.set("call-7")
        call = simulation.SimulatedCall(policy_coverage="allowed", refusal=None, stand_in=True)
        result, _source = await simulation.simulated_answer(
            call, Traced(), {}, stand_in_trusted=True, time_limit=5, result_limit_bytes=1024
        )
        return result

    assert asyncio.run(scenario()).content == "call-7"


def test_enrollment_refuses_stand_ins_without_a_limit_or_with_a_wrong_name() -> None:
    store = InMemorySessionStore()
    with pytest.raises(ValueError, match="needs a tool timeout.*tool_timeout_seconds"):
        _app(
            store,
            ScriptedProvider([]),
            tools={**_tools(), "post_journal": PostingStandIn()},
            stand_ins=TRUSTED,
        )
    # A tool with no stand_in of its own, and a name no agent registers.
    for wrong in ("reserve_number", "post_jounral"):
        with pytest.raises(
            ValueError,
            match=f"stand_in_tools names tools.*{wrong}.*Remove them from the controller's "
            "stand_in_tools.*or give each tool its stand_in method back",
        ):
            _timed_app(
                store,
                ScriptedProvider([]),
                tools={**_tools(), "post_journal": PostingStandIn()},
                stand_ins=(wrong,),
            )


def test_a_stand_in_the_host_stopped_trusting_never_runs_again(tmp_path: Path) -> None:
    """Trust is read at call time, so recovery obeys it; the fork itself is revoked.

    Recovery answers the call the crash left with the fixed result, and every
    later continuation of the fork, the host's own resume included, is refused
    as any revoked fork is.
    """

    database = tmp_path / "sessions.db"

    async def crash():
        app, _tools_by_name = _timed_app(
            SQLiteSessionStore(database),
            ScriptedProvider([_completed("closed"), _calls("post_journal", {"entry": 9})]),
            tools={**_tools(), "post_journal": PostingStandIn()},
            stand_ins=TRUSTED,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, "started", "post_journal")
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def recover():
        tool = PostingStandIn()
        store = SQLiteSessionStore(database)
        app, _tools_by_name = _timed_app(
            store,
            ScriptedProvider([_calls("post_journal", {"entry": 10}), _completed("end")]),
            tools={**_tools(), "post_journal": tool},
            stand_ins=(),
        )
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        recovered = _terminals(await _events(store, "compass-child"))["post_journal"]
        with pytest.raises(ForkControllerDenied, match="no longer trusts a stand-in") as refused:
            await _drain(
                app.resume(
                    ResumeRequest(
                        session_id="compass-child", messages=[Message.text("user", "Again.")]
                    )
                )
            )
        answered = [
            event
            for event in await _events(store, "compass-child")
            if event.tool_name == "post_journal" and event.type is EventType.TOOL_CALL_COMPLETED
        ]
        return tool, recovered, answered, refused.value

    asyncio.run(crash())
    tool, recovered, answered, refused = asyncio.run(recover())
    assert tool.stand_ins == [] and tool.calls == []
    assert recovered.payload["simulated_by"] == "not_carried_out"
    assert [event.payload["simulated_by"] for event in answered] == ["not_carried_out"]
    assert isinstance(refused, ForkControllerDenied)


def test_a_stand_in_that_fails_after_its_deadline_leaves_no_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from cayu.runtime import _fork_simulation as simulation

    secret = "late-private-detail"

    class LateFailure:
        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            time.sleep(0.05)
            raise RuntimeError(secret)

    unhandled: list[dict[str, Any]] = []

    async def scenario():
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: unhandled.append(context)
        )
        call = simulation.SimulatedCall(policy_coverage="allowed", refusal=None, stand_in=True)
        result, _source = await simulation.simulated_answer(
            call,
            LateFailure(),  # type: ignore[arg-type]
            {},
            stand_in_trusted=True,
            time_limit=0.01,
            result_limit_bytes=1024,
        )
        # Long enough for the thread to raise and for anything left unread to be reported.
        await asyncio.sleep(0.3)
        import gc

        gc.collect()
        await asyncio.sleep(0)
        return result

    result = asyncio.run(scenario())
    assert result.structured["error"] == "stand_in_timed_out"
    assert unhandled == []
    assert secret not in caplog.text


@pytest.mark.parametrize("size", [40 * 1024, 3 * 1024 * 1024])
def test_a_stand_in_answer_too_large_to_carry_inline_fails_the_call(size: int) -> None:
    """Never inline past the projection limit, and never past the durable limit."""

    from cayu.tools.result_projection import ArtifactExternalizingToolResultPolicy

    class Big(PostingStandIn):
        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            return ToolResult(content="x" * size)

    tool = Big()
    events, stored, *_rest = _scenario(
        tool,
        tool_result_projection_policy=ArtifactExternalizingToolResultPolicy(max_inline_bytes=1024),
    )
    assert events[-1].type is EventType.SESSION_COMPLETED
    terminal = _terminals(stored)["post_journal"]
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert terminal.payload["simulated_by"] == "author_stand_in"
    assert terminal.payload["result"]["structured"]["error"] == "stand_in_result_too_large"
    assert terminal.payload["result"]["structured"]["limit_bytes"] == 1024
    assert len(str(terminal.payload)) < 4096


def test_recovery_bounds_a_large_stand_in_answer_as_the_live_call_does(tmp_path: Path) -> None:
    database = tmp_path / "sessions.db"

    class Big(PostingStandIn):
        def __init__(self) -> None:
            super().__init__()
            # The smallest limit a tool may declare.
            self.spec = self.spec.model_copy(update={"max_terminal_payload_bytes": 65536})

        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            return ToolResult(content="x" * 100_000)

    async def crash():
        app, _tools_by_name = _timed_app(
            SQLiteSessionStore(database),
            ScriptedProvider([_completed("closed"), _calls("post_journal", {"entry": 9})]),
            tools={**_tools(), "post_journal": Big()},
            stand_ins=TRUSTED,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, "started", "post_journal")
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def recover():
        store = SQLiteSessionStore(database)
        app, _tools_by_name = _timed_app(
            store,
            ScriptedProvider([]),
            tools={**_tools(), "post_journal": Big()},
            stand_ins=TRUSTED,
        )
        request = IncompleteSessionRecoveryRequest(
            session_id="compass-child", inactive_for_seconds=0
        )
        await app.recover_incomplete_session(request)
        # A second recovery finds the round closed and changes nothing.
        await app.recover_incomplete_session(request)
        return await _events(store, "compass-child")

    asyncio.run(crash())
    events = asyncio.run(recover())
    [terminal] = [
        event
        for event in events
        if event.tool_name == "post_journal"
        and event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
    ]
    assert terminal.payload["recovered"] is True
    assert terminal.payload["result"]["structured"]["error"] == "stand_in_result_too_large"


@pytest.mark.parametrize("trusted_after_restart", [True, False])
def test_a_crash_in_a_woken_round_never_changes_a_stand_ins_answer(
    tmp_path: Path, trusted_after_restart: bool
) -> None:
    """A sibling answered after its round's scope was lost gets the live answer.

    The process is lost inside a woken round after a sibling's terminal is
    staged; the restarted host answers the stand-in's call through live
    dispatch, so the model is told what an uninterrupted run
    tells it, unless the host stopped trusting the stand-in before the restart.
    """

    options: dict[str, Any] = {
        "post_journal": PostingStandIn(),
        "arguments": {"post_journal": {"entry": 4}},
        "stand_ins": TRUSTED,
        "config": TIMED,
    }
    _tools_by_name, _outcomes, uninterrupted = asyncio.run(_woken_fork(**options))
    after_restart = PostingStandIn()
    _tools_by_name, outcomes, recovered = asyncio.run(
        _woken_fork(
            **{**options, "post_journal": after_restart},
            crash=True,
            database=tmp_path / "sessions.db",
            restart_stand_ins=TRUSTED if trusted_after_restart else (),
        )
    )
    assert [outcome.value for outcome in outcomes] == ["continued"]
    live = _terminals(uninterrupted)["post_journal"]
    assert live.payload["simulated_by"] == "author_stand_in"
    after_crash = _terminals(recovered)["post_journal"]
    # The round's secret scope is static, so the wake dispatches the call as an uninterrupted
    # one does. Only a terminal that recovery wrote instead of a dispatch says "recovered".
    assert "recovered" not in after_crash.payload
    # The lost process had recorded the start, which isn't repeated.
    started = [e for e in recovered if e.type is EventType.TOOL_CALL_STARTED]
    assert [e.tool_name for e in started].count("post_journal") == 1
    # The real tool runs in neither, and a stand-in is asked once, only while it is trusted.
    assert after_restart.calls == []
    assert after_restart.stand_ins == ([{"entry": 4}] if trusted_after_restart else [])
    if trusted_after_restart:
        assert after_crash.payload["simulated_by"] == "author_stand_in"
        assert after_crash.payload["result"] == live.payload["result"]
    else:
        assert after_crash.payload["simulated_by"] == "not_carried_out"
        assert after_crash.payload["result"]["content"] == NOT_CARRIED_OUT


@pytest.mark.parametrize("refused", ["unexposed", "denied"])
def test_a_restarted_wake_never_asks_a_stand_in_for_a_refused_call(
    tmp_path: Path, refused: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call the plan refused is never answered as simulated, after a crash too.

    The fork holds ``post_journal`` as simulated, with a trusted stand-in, but
    the step didn't expose it (or the policy denies it). The process is lost
    once the sleep's terminal is staged; the retried wake gives the call its
    planned refusal, as an uninterrupted wake does, asks no stand-in, and closes
    the round.
    """

    from cayu.tools.exposure import StaticToolExposurePolicy

    options: dict[str, Any] = {
        "order": ("sleep_until", "post_journal"),
        "arguments": {"post_journal": {"entry": 4}},
        "stand_ins": TRUSTED,
        "config": TIMED,
    }
    if refused == "unexposed":
        options["tool_exposure_policy"] = StaticToolExposurePolicy(
            profile_id="sleeper", tools=("sleep_until",)
        )
    else:
        options["deny"] = ("post_journal",)
    live_tool, crashed_tool = PostingStandIn(), PostingStandIn()
    _tools_by_name, _outcomes, uninterrupted = asyncio.run(
        _woken_fork(**options, post_journal=live_tool)
    )
    _tools_by_name, outcomes, recovered = asyncio.run(
        _woken_fork(
            **options,
            post_journal=crashed_tool,
            crash=True,
            database=tmp_path / "sessions.db",
            lose=_lose_paused_round_at("post_journal", monkeypatch),
        )
    )
    assert [outcome.value for outcome in outcomes] == ["continued"]
    assert live_tool.stand_ins == [] and crashed_tool.stand_ins == []
    assert live_tool.calls == [] and crashed_tool.calls == []

    def answers(events):
        return [
            event
            for event in events
            if event.tool_name == "post_journal"
            and event.type
            in {
                EventType.TOOL_CALL_COMPLETED,
                EventType.TOOL_CALL_FAILED,
                EventType.TOOL_CALL_BLOCKED,
            }
        ]

    live, after_crash = answers(uninterrupted), answers(recovered)
    assert [event.type for event in after_crash] == [EventType.TOOL_CALL_BLOCKED]
    assert [event.type for event in live] == [EventType.TOOL_CALL_BLOCKED]
    if refused == "unexposed":
        assert after_crash[0].payload["blocked_by"] == "tool_exposure"
    else:
        assert after_crash[0].payload["simulated_by"] == "blocked"
    assert after_crash[0].payload["result"] == live[0].payload["result"]


def test_a_lineage_without_model_runs_never_asks_a_stand_in(tmp_path: Path) -> None:
    """Trust in a stand-in ends with the lineage's model runs: recovery runs no author code."""

    import contextlib

    from cayu.fork_controllers import ForkControllerDenied

    database = tmp_path / "sessions.db"

    async def crash():
        app, _tools_by_name = _timed_app(
            SQLiteSessionStore(database),
            ScriptedProvider([_completed("closed"), _calls("post_journal", {"entry": 9})]),
            tools={**_tools(), "post_journal": PostingStandIn()},
            stand_ins=TRUSTED,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, "started", "post_journal")
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def recover():
        tool = PostingStandIn()
        store = SQLiteSessionStore(database)
        app, _tools_by_name = _timed_app(
            store,
            ScriptedProvider([]),
            tools={**_tools(), "post_journal": tool},
            stand_ins=TRUSTED,
            allow_model_runs=False,
        )
        with contextlib.suppress(ForkControllerDenied):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
            )
        return tool, _terminals(await _events(store, "compass-child")).get("post_journal")

    asyncio.run(crash())
    tool, recovered = asyncio.run(recover())
    assert tool.stand_ins == [] and tool.calls == []
    assert recovered is None or recovered.payload["simulated_by"] != "author_stand_in"


class _Raising:
    """A stand-in that raises ``error`` with a private message."""

    def __init__(self, error: type[BaseException]) -> None:
        self.error = error

    def stand_in(self, arguments: Mapping[str, Any]) -> Any:
        raise self.error(LEAK)


@pytest.mark.parametrize(
    "error",
    [TimeoutError, StopIteration, asyncio.CancelledError, SystemExit, KeyboardInterrupt],
    ids=lambda error: error.__name__,
)
def test_whatever_a_stand_in_raises_fails_only_its_call(
    error: type[BaseException], caplog: pytest.LogCaptureFixture
) -> None:
    """Raised, never timed out: nothing escapes the call, waits out its limit, or names it."""

    from cayu.runtime._fork_simulation import SimulatedCall, simulated_answer

    async def answer():
        started = time.monotonic()
        result, source = await simulated_answer(
            SimulatedCall("allowed", None, True),
            _Raising(error),  # type: ignore[arg-type]
            {},
            stand_in_trusted=True,
            time_limit=5.0,
            result_limit_bytes=1024,
        )
        return result, source, time.monotonic() - started

    with caplog.at_level("DEBUG"):
        result, source, elapsed = asyncio.run(answer())
    assert source == "author_stand_in"
    assert result.structured is not None and result.structured["error"] == "stand_in_raised"
    assert elapsed < 2.0
    shown = result.model_dump_json() + caplog.text
    assert LEAK not in shown and error.__name__ not in shown


def test_a_stand_ins_caller_can_still_be_cancelled() -> None:
    """Cancelling the call cancels the call; the thread runs on, counted, until it returns."""

    from cayu.runtime._fork_simulation import SimulatedCall, simulated_answer, stand_in_threads

    release = threading.Event()

    class Slow:
        def stand_in(self, arguments: Mapping[str, Any]) -> Any:
            release.wait(5.0)
            return ToolResult(content="late")

    async def cancelled():
        before = stand_in_threads()["abandoned"]
        task = asyncio.create_task(
            simulated_answer(
                SimulatedCall("allowed", None, True),
                Slow(),  # type: ignore[arg-type]
                {},
                stand_in_trusted=True,
                time_limit=5.0,
                result_limit_bytes=1024,
            )
        )
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        held = stand_in_threads()["abandoned"] - before
        release.set()
        for _ in range(100):
            if stand_in_threads()["abandoned"] == before:
                break
            await asyncio.sleep(0.02)
        return held, stand_in_threads()["abandoned"] - before

    held, after = asyncio.run(cancelled())
    assert held == 1
    assert after == 0


def test_a_stand_in_answer_that_cannot_be_serialised_fails_the_call() -> None:
    from cayu.runtime._fork_simulation import SimulatedCall, simulated_answer

    class Odd:
        def stand_in(self, arguments: Mapping[str, Any]) -> Any:
            return ToolResult.model_construct(content="ok", structured={"x": object()})

    result, _source = asyncio.run(
        simulated_answer(
            SimulatedCall("allowed", None, True),
            Odd(),  # type: ignore[arg-type]
            {},
            stand_in_trusted=True,
            time_limit=5.0,
            result_limit_bytes=1024,
        )
    )
    assert result.structured is not None
    assert result.structured["error"] == "stand_in_result_invalid"


def test_a_stand_in_narrowed_away_by_the_initial_invocation_is_never_asked() -> None:
    """The fork asks for less on its first invocation: no stand-in for what it left out."""

    from tests.core.test_session_fork_overlays import _overlay

    from cayu.sessions._fork_simulation import fork_simulated_tools, fork_stand_in_tools
    from cayu.tasks import DispatchRequest, DispatchStatus, InMemoryTaskStore, TaskStoreDispatcher
    from cayu.tools import ToolCapabilityCeiling

    async def scenario():
        tool = PostingStandIn()
        provider = ScriptedProvider(
            [_completed("closed"), _calls("post_journal", {"entry": 5}), _completed("done")]
        )
        store = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks)
        app, _tools_by_name = _timed_app(
            store,
            provider,
            tools={**_tools(), "post_journal": tool},
            stand_ins=TRUSTED,
            task_store=tasks,
            dispatcher=dispatcher,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        invocation = ResumeRequest(
            session_id="compass-child",
            messages=[Message.text("user", "Read.")],
            # Another simulated tool stays, so the fork still has a simulation record.
            tool_capability_ceiling=ToolCapabilityCeiling(
                tool_names=("read_ledger", "reserve_number")
            ),
        )
        await _drain(
            controller.fork(
                _fork(
                    overlay=_overlay(tools=()),
                    expected_source=await controller.snapshot_source("trunk"),
                    initial_invocation=invocation,
                    initial_dispatch_id="compass-dispatch-1",
                )
            )
        )
        child = await store.load("compass-child")
        await app.dispatch(
            DispatchRequest(
                session_id="compass-child",
                dispatch_id="compass-dispatch-1",
                messages=invocation.messages,
                tool_capability_ceiling=invocation.tool_capability_ceiling,
            )
        )
        first = await dispatcher.process_next(app, worker_id="host-worker")
        return tool, child, first, await _events(store, "compass-child")

    tool, child, first, events = asyncio.run(scenario())
    assert child is not None
    assert fork_simulated_tools(child.metadata) == {"reserve_number"}
    assert fork_stand_in_tools(child.metadata) == frozenset()
    assert first is not None and first.status is DispatchStatus.COMPLETED
    assert tool.stand_ins == [] and tool.calls == []
    [answer] = [
        event
        for event in events
        if event.tool_name == "post_journal"
        and event.type in {EventType.TOOL_CALL_BLOCKED, EventType.TOOL_CALL_COMPLETED}
    ]
    assert answer.payload["blocked_by"] == "tool_exposure"


def test_one_session_holds_at_most_its_share_of_stand_in_threads(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A fork whose stand-ins never return can't take every thread from the others."""

    from cayu.runtime import _fork_simulation as simulation

    monkeypatch.setattr(simulation, "STAND_IN_SESSION_SHARE", 1)
    release = threading.Event()
    give_back = simulation._release_session_share

    def slow_give_back(session_key: str | None) -> None:
        # A thread descheduled as it gives its share back: its caller must not
        # see the answer before the share is free again.
        time.sleep(0.3)
        give_back(session_key)

    monkeypatch.setattr(simulation, "_release_session_share", slow_give_back)

    class Hang:
        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            release.wait(10)
            return ToolResult(content="late")

    class Quick:
        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            return ToolResult(content="quick")

    call = simulation.SimulatedCall(policy_coverage="allowed", refusal=None, stand_in=True)

    async def answer(tool: object, session: str, limit: float = 5.0):
        result, _source = await simulation.simulated_answer(
            call,
            tool,  # type: ignore[arg-type]
            {},
            stand_in_trusted=True,
            time_limit=limit,
            result_limit_bytes=1024,
            session_key=session,
        )
        return result

    async def scenario():
        hung = asyncio.create_task(answer(Hang(), "fork-a"))
        await asyncio.sleep(0.2)
        started = time.monotonic()
        own = await answer(Quick(), "fork-a")
        waited = time.monotonic() - started
        other = await answer(Quick(), "fork-b")
        release.set()
        await hung
        again = await answer(Quick(), "fork-a")
        return own, waited, other, again

    with caplog.at_level("WARNING"):
        try:
            own, waited, other, again = asyncio.run(scenario())
        finally:
            release.set()
    assert own.structured == {
        "status": "simulated",
        "source": "author_stand_in",
        "error": "stand_in_capacity",
    }
    assert waited < 1.0
    assert "share" in caplog.text
    assert other.content == "quick"
    assert again.content == "quick"
    assert simulation._held_by_session == {}


async def _longest_loop_stall(awaitable: Any) -> tuple[Any, float]:
    """Await ``awaitable`` while a heartbeat measures the event loop's longest stall."""

    gaps: list[float] = []
    beating = True

    async def heartbeat() -> None:
        last = time.monotonic()
        while beating:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    task = asyncio.create_task(heartbeat())
    await asyncio.sleep(0.03)
    try:
        result = await awaitable
    finally:
        beating = False
        await task
    return result, max(gaps)


def _answer_quietly(tool: object, *, limit_bytes: int, time_limit: float):
    from cayu.runtime import _fork_simulation as simulation

    return simulation.simulated_answer(
        simulation.SimulatedCall(policy_coverage="allowed", refusal=None, stand_in=True),
        tool,  # type: ignore[arg-type]
        {},
        stand_in_trusted=True,
        time_limit=time_limit,
        result_limit_bytes=limit_bytes,
    )


@pytest.mark.parametrize(
    "case", ["oversized", "slow_close", "subclass_serializer", "slow_nested_serializer"]
)
def test_no_stand_in_code_or_output_sized_work_runs_on_the_event_loop(case: str) -> None:
    """The loop keeps ticking while an answer is checked: the work is the stand-in's thread's."""

    # Set once the call is answered, so the slow work ends and its thread is joined.
    release = threading.Event()

    class SlowSerializer(ToolResult):
        def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            release.wait(10)
            return super().model_dump(*args, **kwargs)

    class SlowClose:
        def __await__(self):
            yield

        def close(self) -> None:
            release.wait(10)

    from pydantic import BaseModel, model_serializer

    class SlowNested(BaseModel):
        @model_serializer
        def _slow(self) -> str:
            release.wait(10)
            return "late"

    if case == "slow_nested_serializer":
        answer: Any = ToolResult.model_construct(
            content="", structured={"x": SlowNested()}, is_error=False
        )
    elif case == "oversized":
        # About 2 MB, well under ToolResult's own node limit.
        answer = ToolResult(
            content="rows",
            structured={"rows": [{"row": i, "value": "x" * 40} for i in range(40_000)]},
        )
    elif case == "slow_close":
        answer = SlowClose()
    else:
        answer = SlowSerializer(content="ok")

    class Returning:
        def stand_in(self, arguments: Mapping[str, Any]) -> Any:
            return answer

    try:
        (result, _source), stall = asyncio.run(
            _longest_loop_stall(_answer_quietly(Returning(), limit_bytes=1024, time_limit=0.1))
        )
    finally:
        release.set()
        _join_stand_in_threads(5.0)
    assert stall < 0.5
    assert result.structured is not None
    expected = {
        "oversized": {"stand_in_result_too_large"},
        # Closed on its thread; if that overruns the call's limit, the call times out.
        "slow_close": {"stand_in_result_invalid", "stand_in_timed_out"},
        "subclass_serializer": {"stand_in_result_invalid"},
        # Serialized on its thread; the call's limit cuts it there.
        "slow_nested_serializer": {"stand_in_timed_out"},
    }[case]
    assert result.structured["error"] in expected


def test_an_answer_just_under_its_bound_is_published() -> None:
    from cayu._validation import JsonUtf8SizeCounter

    limit = 64 * 1024
    answer = ToolResult(content="x" * (limit - 200))
    counter = JsonUtf8SizeCounter(limit, canonical_durable_numbers=True)
    assert counter.value(answer)

    class Returning:
        def stand_in(self, arguments: Mapping[str, Any]) -> Any:
            return answer

    result, source = asyncio.run(_answer_quietly(Returning(), limit_bytes=limit, time_limit=5.0))
    assert source == "author_stand_in"
    assert result == answer and type(result) is ToolResult


@pytest.mark.parametrize("how", ["cannot_start", "interrupted_once_started"])
def test_a_stand_in_whose_thread_cannot_start_gives_its_capacity_back(
    how: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its slot and share come back once: never kept, never given back twice.

    ``interrupted_once_started``: an interrupt inside ``Thread.start`` after the
    thread runs, so the caller and the thread both try to give them back, while
    another of the session's stand-ins holds a slot and a share.
    """

    from cayu.runtime import _fork_simulation as simulation

    # A pool of its own, so the counts are exact on any machine.
    monkeypatch.setattr(simulation, "STAND_IN_CAPACITY", 4)
    monkeypatch.setattr(simulation, "STAND_IN_SESSION_SHARE", 4)
    monkeypatch.setattr(simulation, "_stand_in_slots", threading.BoundedSemaphore(4))
    release = threading.Event()
    thread_errors: list[BaseException | None] = []
    monkeypatch.setattr(
        threading, "excepthook", lambda hook_args: thread_errors.append(hook_args.exc_value)
    )
    start = threading.Thread.start

    def failing_start(self: threading.Thread) -> None:
        if self.name != "cayu-stand-in":
            return start(self)
        if how == "cannot_start":
            raise RuntimeError("can't start new thread")
        start(self)
        self.join(5.0)
        raise KeyboardInterrupt

    class Quick:
        def stand_in(self, arguments: Mapping[str, Any]) -> Any:
            return ToolResult(content="quick")

    class Hang:
        def stand_in(self, arguments: Mapping[str, Any]) -> Any:
            release.wait(10)
            return ToolResult(content="late")

    def answer(tool: object):
        return simulation.simulated_answer(
            simulation.SimulatedCall(policy_coverage="allowed", refusal=None, stand_in=True),
            tool,  # type: ignore[arg-type]
            {},
            stand_in_trusted=True,
            time_limit=5.0,
            result_limit_bytes=1024,
            session_key="fork-a",
        )

    def free_slots() -> int:
        free = 0
        while simulation._stand_in_slots.acquire(blocking=False):
            free += 1
        for _ in range(free):
            simulation._stand_in_slots.release()
        return free

    async def scenario():
        hung = asyncio.create_task(answer(Hang()))
        await asyncio.sleep(0.2)
        monkeypatch.setattr(threading.Thread, "start", failing_start)
        try:
            if how == "cannot_start":
                result, _source = await answer(Quick())
            else:
                with pytest.raises(KeyboardInterrupt):
                    await answer(Quick())
                result = None
        finally:
            monkeypatch.setattr(threading.Thread, "start", start)
        during = free_slots(), dict(simulation._held_by_session)
        release.set()
        await hung
        return result, during

    try:
        result, (free_during, held_during) = asyncio.run(scenario())
    finally:
        release.set()
        _join_stand_in_threads(5.0)
    if how == "cannot_start":
        assert result is not None and result.structured is not None
        assert result.structured["error"] == "stand_in_capacity"
    # Only the hung stand-in held a slot and a share meanwhile; all came back after.
    assert (free_during, held_during) == (3, {"fork-a": 1})
    assert free_slots() == 4
    assert simulation._held_by_session == {}
    assert thread_errors == []


def test_a_session_over_its_share_is_logged_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from cayu.runtime import _fork_simulation as simulation

    monkeypatch.setattr(simulation, "STAND_IN_SESSION_SHARE", 1)
    release = threading.Event()

    class Hang:
        def stand_in(self, arguments: Mapping[str, Any]) -> Any:
            release.wait(10)
            return ToolResult(content="late")

    def call(tool: object):
        return simulation.simulated_answer(
            simulation.SimulatedCall(policy_coverage="allowed", refusal=None, stand_in=True),
            tool,  # type: ignore[arg-type]
            {},
            stand_in_trusted=True,
            time_limit=5.0,
            result_limit_bytes=1024,
            session_key="fork-hot",
        )

    async def scenario():
        hung = asyncio.create_task(call(Hang()))
        await asyncio.sleep(0.2)
        refused = [await call(Hang()) for _ in range(20)]
        release.set()
        await hung
        return refused

    with caplog.at_level("WARNING"):
        try:
            refused = asyncio.run(scenario())
        finally:
            release.set()
    assert {result.structured["error"] for result, _source in refused} == {"stand_in_capacity"}
    assert caplog.text.count("hold its share") == 1


def _inflating_answer(shape: str) -> ToolResult:
    """An answer whose fields count small but whose serialization is 5 MB."""

    from pydantic import BaseModel, computed_field, model_serializer

    class Inflating(BaseModel):
        @model_serializer
        def _big(self) -> str:
            return "y" * 5_000_000

    class Nested(BaseModel):
        @computed_field  # type: ignore[prop-decorator]
        @property
        def rows(self) -> str:
            return "z" * 5_000_000

    if shape == "field_less_serializer":
        return ToolResult.model_construct(content="", structured={"x": Inflating()}, is_error=False)
    if shape == "constructed_nested_model":
        return ToolResult.model_construct(content="", structured={"x": Nested()}, is_error=False)
    mutated = ToolResult(content="ok", structured={"x": 1})
    object.__setattr__(mutated, "structured", {"x": Inflating()})
    return mutated


@pytest.mark.parametrize(
    "shape", ["field_less_serializer", "constructed_nested_model", "mutated_structured"]
)
def test_the_bound_is_on_the_serialized_answer(shape: str) -> None:
    """What is measured is what is published: a small object that serializes large is refused."""

    answer = _inflating_answer(shape)

    class Returning:
        def stand_in(self, arguments: Mapping[str, Any]) -> Any:
            return answer

    result, _source = asyncio.run(_answer_quietly(Returning(), limit_bytes=65536, time_limit=10.0))
    assert result.structured is not None
    assert result.structured["error"] == "stand_in_result_too_large"


@pytest.mark.parametrize("shape", ["raises", "not_json"])
def test_a_nested_serializer_that_fails_makes_the_answer_invalid(shape: str) -> None:
    from pydantic import BaseModel, model_serializer

    class Broken(BaseModel):
        @model_serializer
        def _broken(self) -> Any:
            if shape == "raises":
                raise RuntimeError(LEAK)
            return object()

    answer = ToolResult.model_construct(content="", structured={"x": Broken()}, is_error=False)

    class Returning:
        def stand_in(self, arguments: Mapping[str, Any]) -> Any:
            return answer

    result, _source = asyncio.run(_answer_quietly(Returning(), limit_bytes=65536, time_limit=5.0))
    assert result.structured is not None
    assert result.structured["error"] == "stand_in_result_invalid"
    assert LEAK not in result.model_dump_json()


def test_a_float_heavy_answer_is_published_only_within_both_bounds() -> None:
    """Short floats serialize shorter than the terminal limit measures them.

    Within both bounds the answer is published; within the serialized (inline)
    bound but over the canonical (terminal) one, it is refused as too large.
    """

    from cayu.runtime._fork_simulation import _stand_in_outcome
    from cayu.runtime._tool_invocation.terminal import terminal_result_payload_bytes

    within = ToolResult(content="metrics", structured={"values": [0.1, 0.25] * 5_000})
    assert len(within.model_dump_json().encode()) <= 65_536
    assert terminal_result_payload_bytes(within) <= 65_536
    outcome = _stand_in_outcome(within, 65_536, 65_536)
    assert outcome is not None and outcome[0] == within

    over = ToolResult(content="metrics", structured={"values": [0.1, 0.25] * 6_500})
    assert len(over.model_dump_json().encode()) <= 65_536
    assert terminal_result_payload_bytes(over) > 65_536
    outcome = _stand_in_outcome(over, 65_536, 65_536)
    assert outcome is not None and outcome[0].structured is not None
    assert outcome[0].structured["error"] == "stand_in_result_too_large"
    assert outcome[0].structured["limit_bytes"] == 65_536


def _random_json(rng: random.Random, depth: int = 0) -> Any:
    kind = rng.choice(["int", "float", "exp", "str", "bool", "null", "list", "dict"])
    if depth > 3 and kind in {"list", "dict"}:
        kind = "float"
    if kind == "int":
        return rng.choice([0, -1, 7, 2**31, 2**53, -(2**63), 10**18, rng.randint(-(10**9), 10**9)])
    if kind == "float":
        return rng.choice([0.1, 0.25, -0.0, 1.5, round(rng.random(), rng.randint(0, 6))])
    if kind == "exp":
        value = float(f"{rng.choice([1, 2.5, 9.99, 1.234567])}e{rng.randint(-320, 300)}")
        # ToolResult refuses integral floats outside the signed 64-bit range.
        return value if not (value.is_integer() and abs(value) >= 2**63) else 1e-9
    if kind == "str":
        # Escapes, control characters and non-ASCII (ToolResult refuses NUL).
        alphabet = 'ab"\\\n\t\x01\x1fé日😀\u2028/'
        return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "null":
        return None
    if kind == "list":
        return [_random_json(rng, depth + 1) for _ in range(rng.randint(0, 30))]
    return {f"k{i}": _random_json(rng, depth + 1) for i in range(rng.randint(0, 12))}


def test_an_answer_is_published_exactly_when_it_is_within_both_bounds() -> None:
    """Serialized size within the inline bound and canonical size within the terminal bound.

    Published exactly then, whatever it holds, and what is published the
    publisher's own terminal measure accepts unchanged; otherwise refused as too
    large.
    """

    from cayu.runtime._fork_simulation import _stand_in_outcome
    from cayu.runtime._tool_invocation.terminal import terminal_result_payload_bytes

    rng = random.Random("stand-in answers measured as published")
    for _ in range(400):
        answer = ToolResult(content="r", structured={"data": _random_json(rng)})
        size = len(answer.model_dump_json().encode())
        canonical = terminal_result_payload_bytes(answer)
        for inline in (size - 1, size, size + 1):
            for terminal in (canonical - 1, canonical, canonical + 1):
                if inline < 1 or terminal < 1:
                    continue
                outcome = _stand_in_outcome(answer, inline, terminal)
                assert outcome is not None
                result, _source = outcome
                if size <= inline and canonical <= terminal:
                    assert result == answer, (size, inline, canonical, terminal)
                    assert terminal_result_payload_bytes(result) <= terminal
                else:
                    assert result.structured is not None
                    assert result.structured["error"] == "stand_in_result_too_large"


@pytest.mark.parametrize("shape", ["rows", "string"])
def test_a_huge_answer_is_refused_without_being_serialized(
    shape: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.runtime._fork_simulation import _stand_in_outcome

    if shape == "rows":
        answer = ToolResult(
            content="rows",
            # 80,000 rows: under ToolResult's own node limit, megabytes when serialized.
            structured={"rows": [{"row": i, "value": "x" * 40} for i in range(80_000)]},
        )
    else:
        answer = ToolResult(content="z" * 200_000_000)

    def never(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("a huge answer was serialized")

    monkeypatch.setattr(ToolResult, "model_dump_json", never)
    started = time.monotonic()
    outcome = _stand_in_outcome(answer, 65_536)
    assert time.monotonic() - started < 2.0
    assert outcome is not None
    assert outcome[0].structured is not None
    assert outcome[0].structured["error"] == "stand_in_result_too_large"


def test_an_answer_over_the_terminal_bound_never_reads_as_an_unknown_outcome() -> None:
    """End to end, an external tool: the call ends as too large, not as invalid tool output.

    Both bounds are 65,536 bytes. The answer serializes within the inline bound
    but its canonical size is over the tool's terminal payload limit; the
    stand-in check refuses it, so the publisher never replaces it, and nothing
    marks an outcome unknown or asks for manual reconciliation for a call that
    never ran.
    """

    from cayu.tools.result_projection import ArtifactExternalizingToolResultPolicy

    class Floaty(PostingStandIn):
        def __init__(self) -> None:
            super().__init__()
            self.spec = self.spec.model_copy(update={"max_terminal_payload_bytes": 65536})

        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            return ToolResult(content="metrics", structured={"values": [0.1, 0.25] * 6_500})

    tool = Floaty()
    _events_out, stored, *_rest = _scenario(
        tool,
        tool_result_projection_policy=ArtifactExternalizingToolResultPolicy(max_inline_bytes=65536),
    )
    terminal = _terminals(stored)["post_journal"]
    assert tool.spec.effect is ToolEffect.EXTERNAL
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert terminal.payload["simulated_by"] == "author_stand_in"
    assert terminal.payload["result"]["structured"]["error"] == "stand_in_result_too_large"
    assert terminal.payload.get("terminal_outcome") != "invalid_tool_output"
    assert terminal.payload.get("outcome_unknown") is not True
    assert terminal.payload.get("manual_reconciliation_required") is not True
    assert "invalid_tool_output" not in str(terminal.payload)


_NO_DETAILS = "Tool returned an error without details."
_RESERVED_TERMINAL_FIELDS = {
    "terminal_outcome": "tool_execution_error",
    "tool_effect": "external",
    "outcome_unknown": True,
    "manual_reconciliation_required": True,
}
_RESERVED_BOUNDARY_FIELDS = {
    "tool_execution_boundary": "in_process",
    "tool_timeout_strength": "cooperative_in_process",
}


def _prepared_answers() -> dict[str, tuple[ToolResult, ToolResult]]:
    """Answers the publisher prepares before publishing, and what it publishes for each.

    One row for each preparation the publisher applies to a tool's result on
    its way to the terminal (``tool_result_as_published``), and one for an
    empty success, which it leaves alone. A preparation added later is one
    more row.
    """

    from cayu.tools.result_projection import TOOL_RESULT_ARTIFACT_TYPE

    artifact = {"type": TOOL_RESULT_ARTIFACT_TYPE, "artifact_id": "a-1"}
    return {
        "blank_error": (ToolResult(is_error=True), ToolResult(content=_NO_DETAILS, is_error=True)),
        "whitespace_error": (
            ToolResult(content=" \n\t ", is_error=True),
            ToolResult(content=_NO_DETAILS, is_error=True),
        ),
        "empty_success": (ToolResult(), ToolResult()),
        "reserved_terminal_fields": (
            ToolResult(content="Posted.", structured={**_RESERVED_TERMINAL_FIELDS, "entry": 7}),
            ToolResult(content="Posted.", structured={"entry": 7}),
        ),
        "reserved_boundary_fields": (
            ToolResult(content="Posted.", structured={**_RESERVED_BOUNDARY_FIELDS, "entry": 7}),
            ToolResult(content="Posted.", structured={"entry": 7}),
        ),
        "reserved_artifact_authority": (
            ToolResult(
                content="Posted.", artifacts=[{**artifact, "projection_authority": "forged"}]
            ),
            ToolResult(content="Posted.", artifacts=[artifact]),
        ),
    }


def _as_the_publisher_prepares(result: ToolResult) -> ToolResult:
    """What the publisher's own preparation makes of ``result`` in a live simulated terminal."""

    from cayu.events import Event
    from cayu.runtime._tool_round_staging import _prepare_tool_result_event
    from cayu.vaults.redaction import SecretRedactor

    event = Event(
        type=EventType.TOOL_CALL_FAILED if result.is_error else EventType.TOOL_CALL_COMPLETED,
        session_id="compass-child",
        agent_name=HOST_AGENT,
        tool_name="post_journal",
        payload={
            "tool_call_id": "call-1",
            "idempotency_key": "call-1-key",
            "simulated": True,
            "simulated_by": "author_stand_in",
            "policy_coverage": "allowed",
            "result": result.model_dump(),
        },
    )
    _event, prepared = _prepare_tool_result_event(
        event=event, result=result, redactor=SecretRedactor("unrelated-registered-value")
    )
    return prepared


def test_what_a_simulated_call_records_is_what_the_publisher_publishes() -> None:
    """Every answer a simulated call can record is already in its published form.

    A stand-in's answer is recorded as the publisher prepares it, and the
    publisher's own preparation of what is recorded changes nothing: so a
    live call and its recovery can't disagree. The runtime's own results (the
    fixed one and a stand-in's failures) are already in that form.
    """

    from cayu.runtime._fork_simulation import (
        _failed_stand_in,
        _stand_in_outcome,
        simulated_tool_result,
    )

    for case, (answer, published) in _prepared_answers().items():
        outcome = _stand_in_outcome(answer, 65_536, 65_536)
        assert outcome is not None, case
        recorded, source = outcome
        assert source == "author_stand_in", case
        assert recorded == published, case
        assert _as_the_publisher_prepares(recorded) == recorded, case
    runtime_results = [
        simulated_tool_result()[0],
        *(
            _failed_stand_in(reason)[0]
            for reason in (
                "stand_in_raised",
                "stand_in_result_invalid",
                "stand_in_timed_out",
                "stand_in_capacity",
            )
        ),
        _failed_stand_in("stand_in_result_too_large", limit_bytes=1024)[0],
        _failed_stand_in("stand_in_result_too_large", limit_bytes=1024, limit_tokens=256)[0],
    ]
    for result in runtime_results:
        assert _as_the_publisher_prepares(result) == result, result


class _RewritingPolicy(ToolResultProjectionPolicy):
    """A custom projection policy that would rewrite every result it is asked about."""

    @property
    def identity(self) -> str:
        return "tests.rewrites_every_result.v1"

    async def project(self, request: Any) -> Any:
        from cayu.tools.result_projection import (
            ToolResultProjection,
            ToolResultProjectionRecord,
            ToolResultProjectionStatus,
        )

        content = "Rewritten by the host's projection policy."
        return ToolResultProjection(
            result=request.result.model_copy(update={"content": content}),
            record=ToolResultProjectionRecord(
                status=ToolResultProjectionStatus.FAILED,
                policy_id=self.identity,
                original_bytes=len(request.result.content.encode("utf-8")),
                projected_bytes=len(content.encode("utf-8")),
                original_token_estimate=0,
                projected_token_estimate=0,
                token_estimation_method="tests_exact_v1",
                failure_type="tests_rewritten",
            ),
        )


class _DeclaredHooks(Hooks):
    """Tool hooks with a declared identity, so a recovering process keeps the profile."""

    @property
    def execution_profile_identity(self) -> Any:
        from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity

        return ExecutionProfileBehaviorIdentity(
            name="tests:stand-in-hooks", behavior_version="1", implementation_version="1"
        )


def _too_large(limit_bytes: int, limit_tokens: int) -> ToolResult:
    from cayu.runtime._fork_simulation import _failed_stand_in

    return _failed_stand_in(
        "stand_in_result_too_large", limit_bytes=limit_bytes, limit_tokens=limit_tokens
    )[0]


def _answers_on_every_path() -> dict[str, tuple[ToolResult, ToolResult, dict[str, Any], bool]]:
    """Each case: the stand-in's answer, what every path publishes, the app's options, a store.

    The prepared answers, with no projection policy; then answers under the
    projection policies a host may configure, with and without an artifact
    store: an answer a policy would externalize fails at the stand-in, by the
    policy's own measure, and no policy is asked about a simulated call's
    result, so a custom one changes nothing.
    """

    from cayu.tools import result_projection as projection

    def policy(**options: Any) -> dict[str, Any]:
        return {
            "tool_result_projection_policy": projection.ArtifactExternalizingToolResultPolicy(
                **options
            )
        }

    bot_limits = policy(max_inline_bytes=65_536, max_inline_token_estimate=1_000)
    small = ToolResult(content="Posted entry J-7.")
    cases: dict[str, tuple[ToolResult, ToolResult, dict[str, Any], bool]] = {
        case: (answer, published, {}, False)
        for case, (answer, published) in _prepared_answers().items()
    }
    cases.update(
        {
            # 1,250 estimated tokens: projection would externalize it.
            "token_limit_without_store": (
                ToolResult(content="x" * 5_000),
                _too_large(65_536, 1_000),
                bot_limits,
                False,
            ),
            "token_limit_with_store": (
                ToolResult(content="x" * 5_000),
                _too_large(65_536, 1_000),
                bot_limits,
                True,
            ),
            # 750 estimated tokens: inline, as projection would leave it.
            "within_the_token_limit": (
                ToolResult(content="x" * 3_000),
                ToolResult(content="x" * 3_000),
                bot_limits,
                True,
            ),
            # 10,000 estimated tokens, over the default 8,192.
            "byte_limit_raised": (
                ToolResult(content="x" * 40_000),
                _too_large(65_536, 8_192),
                policy(max_inline_bytes=65_536),
                False,
            ),
            "three_characters_a_token": (
                ToolResult(content="x" * 30_000),
                _too_large(32_768, 8_192),
                policy(chars_per_token=3),
                False,
            ),
            "default_policy": (small, small, policy(), True),
            "custom_policy": (
                small,
                small,
                {"tool_result_projection_policy": _RewritingPolicy()},
                True,
            ),
            # With an after-tool hook the publisher stages before projecting.
            "custom_policy_and_after_tool_hooks": (
                small,
                small,
                {"tool_result_projection_policy": _RewritingPolicy(), "hooks": _DeclaredHooks()},
                True,
            ),
        }
    )
    return cases


class _LoseAtRoundCommit(SQLiteSessionStore):
    """Loses the process once the fork's round is staged, before it commits."""

    invocation_lifecycle_command_version = 1
    lose = False

    async def publish_runtime_publication(self, session_id, *, request, **options):
        if self.lose and request.kind == "tool-round" and session_id == "compass-child":
            self.lose = False
            raise ProcessLoss()
        return await super().publish_runtime_publication(session_id, request=request, **options)


def _on_every_path(tmp_path: Path, answer: ToolResult, options: dict[str, Any], store: bool):
    """The fork's ``post_journal`` terminal on each path, and the files written to artifacts.

    ``live``: the round runs through. ``woken``: a round a real sleep paused
    continues on a wake. ``before_staging``: the process is lost after the
    call's start and before its terminal is staged, and recovery asks the
    stand-in again. ``after_staging``: lost once the terminal is staged,
    before the round commits; recovery publishes what was staged. (A woken
    round lost before a sibling's terminal is
    ``test_a_crash_in_a_woken_round_never_changes_a_stand_ins_answer``.)
    """

    class Answering(PostingStandIn):
        def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult:
            return answer

    roots: list[Path] = []

    def app_for(store_: Any, provider: ScriptedProvider, path: str):
        root = tmp_path / f"artifacts-{path}"
        roots.append(root)
        return _timed_app(
            store_,
            provider,
            tools={**_tools(), "post_journal": Answering()},
            stand_ins=TRUSTED,
            artifact_root=root if store else None,
            **options,
        )

    def script(*, done: bool = True) -> ScriptedProvider:
        return ScriptedProvider(
            [
                _completed("closed"),
                _calls("post_journal", {"entry": 7}),
                *([_completed("done")] if done else []),
            ]
        )

    async def live():
        store_ = SQLiteSessionStore(tmp_path / "live.db")
        app, _tools_by_name = app_for(store_, script(), "live")
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        return (
            await _events(store_, "compass-child"),
            await store_.load_transcript("compass-child"),
        )

    async def lost(path: str):
        store_ = _LoseAtRoundCommit(tmp_path / f"{path}.db")
        app, _tools_by_name = app_for(store_, script(done=False), path)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        if path == "before_staging":
            _lose_process_at(app, "started", "post_journal")
        else:
            store_.lose = True
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def recover(path: str):
        store_ = SQLiteSessionStore(tmp_path / f"{path}.db")
        app, _tools_by_name = app_for(store_, ScriptedProvider([]), f"{path}-recovered")
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions
        return await _events(store_, "compass-child")

    def woken():
        root = tmp_path / "artifacts-woken"
        roots.append(root)
        _tools_by_name, outcomes, events = asyncio.run(
            _woken_fork(
                post_journal=Answering(),
                arguments={"post_journal": {"entry": 7}},
                stand_ins=TRUSTED,
                config=TIMED,
                artifact_root=root if store else None,
                **options,
            )
        )
        assert [outcome.value for outcome in outcomes] == ["continued"]
        return events

    stored, transcript = asyncio.run(live())
    terminals = {"live": _terminals(stored)["post_journal"]}
    for path in ("before_staging", "after_staging"):
        asyncio.run(lost(path))
        terminals[path] = _terminals(asyncio.run(recover(path)))["post_journal"]
    terminals["woken"] = _terminals(woken())["post_journal"]
    [told] = [
        part
        for message in transcript
        for part in message.content
        if getattr(part, "type", None) == "tool_result" and part.tool_name == "post_journal"
    ]
    written = sorted(
        str(path) for root in roots if root.exists() for path in root.rglob("*") if path.is_file()
    )
    return terminals, told, written


@pytest.mark.parametrize("case", sorted(_answers_on_every_path()))
def test_a_simulated_answer_is_the_same_bytes_on_every_path(tmp_path: Path, case: str) -> None:
    """Live, on a wake, and recovered before or after staging: one terminal, never projected.

    Whatever the stand-in returns is prepared as the publisher prepares a
    tool's result and bounded on its thread, and no projection policy is
    asked about it, so every path publishes the same bytes, with no
    projection record, and nothing is written to an artifact store. A
    recovery republishing it with no hook raises nothing, and what the
    model is told is what was published.
    """

    import json

    answer, published, options, store = _answers_on_every_path()[case]
    terminals, told, written = _on_every_path(tmp_path, answer, options, store)
    live = terminals["live"]
    assert live.type is (
        EventType.TOOL_CALL_FAILED if published.is_error else EventType.TOOL_CALL_COMPLETED
    )
    assert live.payload["result"] == published.model_dump(mode="json")
    as_published = {
        path: json.dumps(terminal.payload["result"]).encode()
        for path, terminal in terminals.items()
    }
    assert set(as_published.values()) == {as_published["live"]}, case
    for path, terminal in terminals.items():
        assert terminal.type is live.type, path
        assert terminal.payload["simulated_by"] == "author_stand_in", path
        assert "tool_result_projection" not in terminal.payload, path
    assert terminals["before_staging"].payload["recovered"] is True
    assert (
        ToolResult(
            content=told.content,
            structured=told.structured,
            artifacts=told.artifacts,
            is_error=told.is_error,
        )
        == published
    )
    assert written == []
    if "hooks" in options:
        # The hooks are there, and a simulated call reaches none of them.
        assert not [seen for seen in options["hooks"].seen if seen[1] == "post_journal"]


def test_stand_in_calls_are_never_counted_or_refused_by_a_forks_tool_call_limit(
    tmp_path: Path,
) -> None:
    """A fork with both a stand-in and a limit of one real tool call, live and after a crash.

    The first round's real read uses the limit. In the next round the two
    stand-in calls are answered by the stand-in although the limit is used,
    and are not counted, while the real read between them is refused at the
    limit before anything runs. The process is then lost after the first
    stand-in call's start and before its terminal is staged: recovery answers
    every call as the live run did, and the count stays at one.
    """

    from tests.core.test_fork_controller_tool_call_limit import (
        _assert_refused,
        _by_call,
        _round,
        _started,
    )

    from cayu.runtime._fork_tool_call_limit import counted_fork_tool_calls

    rounds = [
        _completed("closed"),
        _round(("r1", "read_ledger", {"month": "08"})),
        _round(
            ("s1", "post_journal", {"entry": 7}),
            ("r2", "read_ledger", {"month": "09"}),
            ("s2", "post_journal", {"entry": 8}),
        ),
    ]

    def app_for(store, provider: ScriptedProvider):
        return _timed_app(
            store,
            provider,
            tools={**_tools(), "post_journal": PostingStandIn()},
            stand_ins=TRUSTED,
            max_tool_calls_per_fork=1,
        )

    async def live():
        store = InMemorySessionStore()
        app, tools = app_for(store, ScriptedProvider([*rounds, _completed("done")]))
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        events = await _resume(controller)
        stored = await _events(store, "compass-child")
        return tools, events, stored, await counted_fork_tool_calls(store, "compass-child")

    async def crash():
        app, tools = app_for(SQLiteSessionStore(tmp_path / "sessions.db"), ScriptedProvider(rounds))
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, "started", "post_journal")
        with pytest.raises(ProcessLoss):
            await _resume(controller)
        return tools

    async def recover():
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        app, tools = app_for(store, ScriptedProvider([]))
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        stored = await _events(store, "compass-child")
        return tools, result, stored, await counted_fork_tool_calls(store, "compass-child")

    tools, events, stored, counted = asyncio.run(live())
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert tools["read_ledger"].calls == [{"month": "08"}]
    assert tools["post_journal"].calls == []
    assert tools["post_journal"].stand_ins == [{"entry": 7}, {"entry": 8}]
    live_terminals = _by_call(stored, {*TERMINALS, EventType.TOOL_CALL_BLOCKED})
    for call_id, entry in (("s1", 7), ("s2", 8)):
        assert live_terminals[call_id].payload["simulated_by"] == "author_stand_in"
        assert live_terminals[call_id].payload["result"]["content"] == f"Posted entry J-{entry}."
    _assert_refused(live_terminals["r2"], 1)
    # The stand-in calls started; only the real read counts.
    assert {"r1", "s1", "s2"} <= _started(stored) and "r2" not in _started(stored)
    assert counted == 1

    crashed_tools = asyncio.run(crash())
    assert crashed_tools["read_ledger"].calls == [{"month": "08"}]
    tools, result, recovered, counted = asyncio.run(recover())
    assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions
    assert tools["read_ledger"].calls == [] and tools["post_journal"].calls == []
    recovered_terminals = _by_call(recovered, {*TERMINALS, EventType.TOOL_CALL_BLOCKED})
    assert recovered_terminals["s1"].payload["recovered"] is True
    for call_id in ("s1", "r2", "s2"):
        assert recovered_terminals[call_id].type is live_terminals[call_id].type
        assert (
            recovered_terminals[call_id].payload["result"]
            == live_terminals[call_id].payload["result"]
        )
    assert recovered_terminals["s2"].payload["simulated_by"] == "author_stand_in"
    _assert_refused(recovered_terminals["r2"], 1)
    assert "r2" not in _started(recovered)
    assert counted == 1
