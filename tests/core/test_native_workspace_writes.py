"""``NativeBinding(exclusive_writes=True)``: one writer for a folder, across processes."""

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.cli.test_session_close_cli import _DATABASE_ENV, _seed
from tests.core.late_copy_back_support import open_store
from tests.core.test_supervised_command import ESCAPES, _runs, _until
from tests.runtime.runtime_environment_support import RecordingEnvironmentFactory

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    RunRequest,
    SessionStatus,
)
from cayu.approvals.proposals import ToolCallProposalStatus
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.cli import main
from cayu.environments import Environment, EnvironmentSpec, NativeBinding, WorkspaceInUse
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runners import LocalRunner
from cayu.runtime import _native_workspace_writes as native
from cayu.runtime import _workspace_claims as workspace_claims
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.local_execution_attempts import _UNAVAILABLE_LOCAL_EXECUTION_HOST_IDENTITY
from cayu.runtime.session_closure import SessionClosureChildPolicy
from cayu.sessions import (
    ForkSessionRequest,
    InMemorySessionStore,
    PendingActionQuery,
    SessionIdentity,
)
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest, SessionStatusConflict
from cayu.sessions.requests import ResumeRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import ExecCommandTool, WriteFileTool
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.workspaces import LocalWorkspace

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Needs a child subreaper.")

# Another process may go on with a session.
SAME_EVERYWHERE = ExecutionProfileBehaviorIdentity(
    name="tests:one-writer", behavior_version="1", implementation_version="1"
)
IN_USE = "is already bound by an active session"


def _write(name):
    return "write_file", {"path": name, "content": "mine", "mode": "create"}


def _python(code, *argv):
    return "exec_command", {"kind": "process", "argv": [sys.executable, "-c", code, *argv]}


class CommandsNeedApproval(ToolPolicy):
    async def authorize(self, request):
        if request.tool_name != "exec_command":
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL, reason="Ask first.")


class Worker:
    """One application with a store connection of its own."""

    def __init__(self, root, *, store=None, exclusive=True, runner=None, approval=False):
        self.folder = Path(root) / "work"
        self.folder.mkdir(exist_ok=True)
        self.store = store or SQLiteSessionStore(Path(root) / "sessions.sqlite")
        self.app = CayuApp(session_store=self.store, enable_logging=False)
        self.turns = []
        self.app.register_provider(
            ScriptedModelProvider(
                response_factory=lambda _request: self.turns.pop(0),
                execution_profile_identity=SAME_EVERYWHERE,
            ),
            default=True,
        )
        self.app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[WriteFileTool(), ExecCommandTool()],
            tool_policy=CommandsNeedApproval() if approval else None,
        )
        self.environment = Environment(
            EnvironmentSpec(name="native", execution_profile_identity=SAME_EVERYWHERE),
            workspace=LocalWorkspace(self.folder),
            runner=runner or LocalRunner(self.folder),
            binding=NativeBinding(exclusive_writes=exclusive),
        )
        self.app.register_environment(self.environment, default=True)

    @property
    def claims(self):
        return self.app._environment_lifecycle.workspace_claims

    async def run(self, session_id, *calls, parent=None):
        """Run a turn with these calls, one after the other, and return how each ended."""

        for number, (name, arguments) in enumerate(calls):
            self.turns.append(
                [
                    ModelStreamEvent.tool_call(id=f"call-{number}", name=name, arguments=arguments),
                    ModelStreamEvent.completed({"finish_reason": "tool_use"}),
                ]
            )
        self.turns.append([ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()])
        messages = [Message.text("user", "go")]
        if await self.store.load(session_id) is None:
            stream = self.app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    parent_session_id=parent,
                    messages=messages,
                )
            )
        else:
            stream = self.app.resume(ResumeRequest(session_id=session_id, messages=messages))
        ends = (
            EventType.TOOL_CALL_COMPLETED,
            EventType.TOOL_CALL_FAILED,
            EventType.TOOL_CALL_BLOCKED,
        )
        async with contextlib.aclosing(stream) as events:
            return [event async for event in events if event.type in ends]

    async def writes(self, session_id):
        """Whether a turn may write to the folder. A refused call writes nothing."""

        (event,) = await self.run(session_id, _write(f"{session_id}.txt"))
        written = self.folder / f"{session_id}.txt"
        if event.type is EventType.TOOL_CALL_COMPLETED:
            assert written.exists()
            return True
        assert event.type is EventType.TOOL_CALL_BLOCKED
        assert event.payload.get("blocked_by") == "workspace_in_use", event.payload
        assert IN_USE in event.payload["reason"] and "Nothing was run." in event.payload["reason"]
        assert not written.exists()
        return False

    async def close(self):
        await self.app.drain_environment_cleanups(timeout_s=30)
        await self.store.close()


async def _other(root, code, location, session_id):
    """The other process: its session runs one command and ends."""

    worker = Worker(root, store=open_store(location))
    await worker.run(session_id, _python(code))
    await worker.close()


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return tmp_path / "state" / "cayu" / "workspace-writes"


@pytest.fixture
def start(tmp_path):
    """Start the other process with a command that it runs."""

    started = []

    def begin(code, location=str(tmp_path / "sessions.sqlite"), session_id="other"):
        argv = [sys.executable, "-m", "tests.core.test_native_workspace_writes"]
        started.append(subprocess.Popen([*argv, str(tmp_path), code, location, session_id]))
        return started[-1]

    yield begin
    for process in started:
        process.kill()
        process.wait()
    if (tmp_path / "work").exists():
        # A command whose supervisor was killed goes on until this.
        (tmp_path / "work" / "end").touch()
    if _runs(tmp_path / "work"):
        os.kill(int((tmp_path / "work" / "grandchild").read_text()), signal.SIGKILL)


@pytest.fixture(params=["sqlite", "postgres"])
def location(request, tmp_path):
    if request.param == "sqlite":
        return str(tmp_path / "sessions.sqlite")
    return request.getfixturevalue("postgres_dsn")


# Its command leaves a process behind and goes on until it is told to end.
WAITS = (
    ESCAPES
    + """
while not os.path.exists("end"):
    time.sleep(0.01)
"""
)


def _supervisor(worker_pid):
    children = Path(f"/proc/{worker_pid}/task/{worker_pid}/children").read_text().split()
    for thread in Path(f"/proc/{worker_pid}/task").iterdir():
        children += (thread / "children").read_text().split()
    (found,) = {
        int(pid)
        for pid in children
        if b"_command_supervisor.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
    }
    return found


def _wait_until_it_writes(process, folder):
    # How long a process takes to start is the machine's.
    while not _runs(folder):
        assert process.poll() is None, "the other process died"
        time.sleep(0.02)


def test_another_process_is_refused_until_the_turn_ends(tmp_path, start, state, location):
    early, late, elsewhere, held = (uuid.uuid4().hex for _ in range(4))
    other = start(WAITS, location, held)
    folder = tmp_path / "work"
    _wait_until_it_writes(other, folder)

    async def scenario():
        worker = Worker(tmp_path, store=open_store(location))
        assert not await worker.writes(early)
        (tmp_path / "beside").mkdir()
        assert await Worker(tmp_path / "beside", store=worker.store).writes(elsewhere)
        with pytest.raises(SessionStatusConflict, match="live process"):
            await worker.app.free_session_workspace(held, reason="It seems stuck.")
        (folder / "end").touch()
        assert await asyncio.to_thread(other.wait) == 0
        # Nothing that the command left behind writes there any more.
        assert not _runs(folder)
        assert await worker.writes(late)
        for session_id in (held, early, late, elsewhere):
            assert await worker.store._load_workspace_claims(session_id) == ()
        assert list(state.iterdir()) == []
        await worker.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("wants", ["another", "itself"])
def test_the_workspace_of_a_killed_worker_is_free_once_its_commands_have_ended(
    tmp_path, start, location, wants
):
    held = uuid.uuid4().hex
    other = start(WAITS, location, held)
    folder = tmp_path / "work"
    _wait_until_it_writes(other, folder)
    other.kill()
    other.wait()

    async def scenario():
        worker = Worker(tmp_path, store=open_store(location))
        if wants == "itself":
            recovery = IncompleteSessionRecoveryRequest(session_id=held, inactive_for_seconds=0)
            while (session := await worker.store.load(held)).status is SessionStatus.RUNNING:
                await worker.app.recover_incomplete_session(recovery)
                await asyncio.sleep(0.1)
            environment = worker.app._environment_registry._environments["native"]
            while True:
                with contextlib.suppress(WorkspaceInUse):
                    await worker.claims.claim_writes(_next_turn(session), environment)
                    break
            await worker.claims.let_go(held)
        else:
            while not await worker.writes(uuid.uuid4().hex):
                pass
        assert not _runs(folder)
        assert await worker.store._load_workspace_claims(held) == ()
        await worker.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("lost", ["supervisor", "file"])
def test_what_cannot_be_proven_waits_for_a_person(tmp_path, start, state, lost, monkeypatch):
    other = start(WAITS)
    folder = tmp_path / "work"
    _wait_until_it_writes(other, folder)
    if lost == "supervisor":
        # First, so that it can't end what the command started.
        os.kill(supervisor := _supervisor(other.pid), signal.SIGSTOP)
        other.kill()
        os.kill(supervisor, signal.SIGKILL)
    else:
        (notes,) = state.iterdir()
        notes.unlink()
        other.kill()
    other.wait()

    async def scenario():
        worker = Worker(tmp_path)
        assert not await worker.writes("early")
        if lost == "file":
            _until(lambda: not _runs(folder))
            assert not await worker.writes("again")
        # The claim would go with the session.
        await worker.store.update_status("other", SessionStatus.FAILED)
        with pytest.raises(ValueError, match="free the workspace first"):
            await worker.store._run_read(
                lambda _connection: worker.store._require_no_native_claim_unlocked("other")
            )
        assert await worker.app.free_session_workspace("other", reason="Checked by hand.") == 1
        assert await worker.writes("late")
        with pytest.raises(SessionStatusConflict, match="no native workspace"):
            await worker.app.free_session_workspace("other", reason="Again.")
        await worker.close()

    asyncio.run(scenario())


def test_sessions_of_one_task_share_it_and_a_fork_does_not(tmp_path):
    async def scenario():
        worker = Worker(tmp_path)
        identity = SessionIdentity(provider_name="fake", model="fake")
        sessions = {}
        for name, parent in (("top", None), ("child", "top"), ("grandchild", "child")):
            request = RunRequest(
                agent_name="assistant", session_id=name, parent_session_id=parent, messages=[]
            )
            sessions[name] = await worker.store.create(request, identity=identity)
        environment = worker.app._environment_registry._environments["native"]
        for session in sessions.values():
            await worker.claims.claim_writes(session, environment)
        for name in sessions:
            (claim,) = await worker.store._load_workspace_claims(name)
            assert claim.group == "top"
        assert not await worker.writes("stranger")
        # The others keep it when one of them is done.
        await worker.claims.let_go("top")
        assert not await worker.writes("another")
        await worker.claims.let_go("child")
        await worker.claims.let_go("grandchild")
        assert await worker.writes("later")

        request = ForkSessionRequest(source_session_id="later")
        (forked,) = [event async for event in worker.app.fork_session(request)]
        fork = await worker.store.load(forked.session_id)
        assert await native.sharing_group(worker.store, fork) == fork.id
        await worker.close()

    asyncio.run(scenario())


def test_a_turn_that_waits_for_a_person_or_fails_has_no_workspace(tmp_path):
    async def scenario():
        worker = Worker(tmp_path, approval=True)
        touch = _python("open('approved', 'w')")
        assert len(await worker.run("waits", _write("before.txt"), touch)) == 1
        assert (await worker.store.load("waits")).status is SessionStatus.INTERRUPTED
        assert await worker.store._load_workspace_claims("waits") == ()
        other = Worker(tmp_path)
        assert await other.writes("meanwhile")
        await other.close()

        query = PendingActionQuery(session_id="waits")
        (waiting,) = (await worker.store.query_pending_actions(query)).actions
        request = ToolApprovalRequest(
            session_id="waits",
            approval_id=waiting.approval_id,
            tool_round_id=waiting.round_id,
            tool_call_id=waiting.tool_call_id,
            decision=ToolApprovalDecision.APPROVE,
        )
        async for _event in worker.app.resolve_tool_approval(request):
            pass
        assert (worker.folder / "approved").exists()
        assert await worker.store._load_workspace_claims("waits") == ()

        worker.turns = [[ModelStreamEvent.error("The model failed.")]]
        name, arguments = _write("failed.txt")
        call = ModelStreamEvent.tool_call(id="call", name=name, arguments=arguments)
        worker.turns.insert(0, [call, ModelStreamEvent.completed({"finish_reason": "tool_use"})])
        request = RunRequest(
            agent_name="assistant", session_id="fails", messages=[Message.text("user", "go")]
        )
        async for _event in worker.app.run(request):
            pass
        assert (worker.folder / "failed.txt").exists()
        assert (await worker.store.load("fails")).status is SessionStatus.FAILED
        assert await worker.store._load_workspace_claims("fails") == ()
        await worker.close()

    asyncio.run(scenario())


def test_a_call_without_a_model_turn_claims_the_workspace_too(tmp_path):
    waits = """
import pathlib, time
pathlib.Path("started").touch()
while not pathlib.Path("go").exists():
    time.sleep(0.02)
"""

    async def scenario():
        worker = Worker(tmp_path, store=InMemorySessionStore())

        async def once(session_id, call):
            outcome = await worker.app.run_tool_call_once("assistant", *call, session_id=session_id)
            return outcome.status

        async with asyncio.TaskGroup() as group:
            command = group.create_task(once("command", _python(waits)))
            while not (worker.folder / "started").exists():
                assert not command.done(), command.result()
                await asyncio.sleep(0.02)
            assert await once("write", _write("write.txt")) is ToolCallProposalStatus.BLOCKED
            (worker.folder / "go").touch()
        assert command.result() is ToolCallProposalStatus.COMPLETED

        # What became of a call is read back, so it needs another session to be made again.
        assert await once("write", _write("write.txt")) is ToolCallProposalStatus.BLOCKED
        assert not (worker.folder / "write.txt").exists()
        assert await once("again", _write("write.txt")) is ToolCallProposalStatus.COMPLETED
        assert (worker.folder / "write.txt").exists()
        await worker.app.drain_environment_cleanups(timeout_s=30)

    asyncio.run(scenario())


def test_a_call_that_cannot_have_it_is_refused_with_the_reason(tmp_path, monkeypatch):
    async def blocked(worker, session_id, reason):
        (event,) = await worker.run(session_id, _write(f"{session_id}.txt"))
        assert event.type is EventType.TOOL_CALL_BLOCKED
        assert reason in event.payload["reason"]
        assert not (worker.folder / f"{session_id}.txt").exists()

    async def scenario():
        root = tmp_path
        with monkeypatch.context() as patch:
            patch.setattr(native, "_complete_process_tree_supervision_available", lambda: False)
            await blocked(Worker(root, store=InMemorySessionStore()), "macos", "needs Linux")
        with monkeypatch.context() as patch:
            unknown = _UNAVAILABLE_LOCAL_EXECUTION_HOST_IDENTITY
            patch.setattr(workspace_claims, "local_execution_host_identity", lambda: unknown)
            await blocked(
                Worker(root, store=InMemorySessionStore()), "host", "CAYU_LOCAL_EXECUTION_NODE_ID"
            )
        with monkeypatch.context() as patch:
            patch.setattr(InMemorySessionStore, "supports_workspace_claims", False)
            await blocked(
                Worker(root, store=InMemorySessionStore()), "store", "a session store that keeps"
            )

    (tmp_path / "work").mkdir()
    asyncio.run(scenario())


@pytest.mark.parametrize("lacks", ["workspace", "runner"])
def test_what_cannot_be_protected_is_refused_before_anything_runs(tmp_path, lacks):
    """When it is registered, by the bind if a factory made it, and else by the call."""

    class Elsewhere(LocalRunner):
        """It may run its commands anywhere."""

    class BindsItself(NativeBinding):
        async def bind(self, workspace, runner, **options):
            return await NativeBinding().bind(workspace, runner, **options)

    reason = "needs a LocalWorkspace, and a LocalRunner"
    touch = _python("open('written', 'w')")

    def environment(name, binding):
        folder = tmp_path / "work"
        return Environment(
            EnvironmentSpec(name=name),
            workspace=None if lacks == "workspace" else LocalWorkspace(folder),
            runner=LocalRunner(folder) if lacks == "workspace" else Elsewhere(folder),
            binding=binding(exclusive_writes=True),
        )

    async def scenario():
        for binding in (NativeBinding, BindsItself):
            worker = Worker(tmp_path, store=InMemorySessionStore())
            with pytest.raises(ValueError, match=reason):
                worker.app.register_environment(environment("fixed", binding))
            made = environment("made", binding)
            worker.app.register_environment_factory(
                EnvironmentSpec(name="made"), RecordingEnvironmentFactory(made), default=True
            )
            events = await worker.run("made", touch)
            if binding is NativeBinding:
                assert events == []
                assert (await worker.store.load("made")).status is SessionStatus.FAILED
                stored = await worker.store.load_events("made")
                assert any(reason in str(event.payload) for event in stored)
            else:
                assert events[0].type is EventType.TOOL_CALL_BLOCKED
                assert reason in events[0].payload["reason"]
            assert not (worker.folder / "written").exists()

    asyncio.run(scenario())


async def _session(worker, name="session", parent=None):
    request = RunRequest(
        agent_name="assistant", session_id=name, parent_session_id=parent, messages=[]
    )
    identity = SessionIdentity(provider_name="fake", model="fake")
    return await worker.store.create(request, identity=identity)


def _next_turn(session):
    return session.model_copy(update={"run_epoch": session.run_epoch + 1})


def test_a_turn_does_not_write_beside_what_an_earlier_one_left_running(tmp_path):
    async def scenario():
        worker = Worker(tmp_path)
        environment = worker.app._environment_registry._environments["native"]
        parent = await _session(worker)
        child = await _session(worker, "child", parent.id)
        await worker.claims.claim_writes(parent, environment)
        (hold,) = native.holds_of(worker.claims._store, parent.id)
        end = hold.note_start()
        await worker.claims.let_go(parent.id)

        for _ in range(2):
            with pytest.raises(WorkspaceInUse, match="It is this session itself") as refused:
                await worker.claims.claim_writes(_next_turn(parent), environment)
            assert refused.value.holder_session_id == parent.id
        # Another session of the task writes beside it, as it did while that turn went on.
        await worker.claims.claim_writes(child, environment)
        os.write(hold.descriptor, f"{end}\n".encode())
        await worker.claims.claim_writes(_next_turn(parent), environment)
        (claim,) = await worker.store._load_workspace_claims(parent.id)
        assert claim.run_epoch == parent.run_epoch + 1

        # And the parent goes on beside what a turn of its subagent left.
        (hold,) = native.holds_of(worker.claims._store, child.id)
        end = hold.note_start()
        await worker.claims.let_go(child.id)
        await worker.claims.let_go(parent.id)
        later = _next_turn(_next_turn(parent))
        await worker.claims.claim_writes(later, environment)
        with pytest.raises(WorkspaceInUse, match="It is this session itself"):
            await worker.claims.claim_writes(_next_turn(child), environment)
        os.write(hold.descriptor, f"{end}\n".encode())
        await worker.claims.let_go(child.id)
        await worker.claims.let_go(parent.id)
        assert await worker.store._load_workspace_claims(child.id) == ()
        await worker.close()

    asyncio.run(scenario())


def test_freeing_by_hand_leaves_a_turn_that_begins_meanwhile_alone(tmp_path, monkeypatch):
    async def scenario():
        worker = Worker(tmp_path)
        environment = worker.app._environment_registry._environments["native"]
        session = await _session(worker)
        await worker.claims.claim_writes(session, environment)
        (hold,) = native.holds_of(worker.claims._store, session.id)
        hold.note_start()
        await worker.claims.let_go(session.id)
        (left,) = await worker.store._load_workspace_claims(session.id)
        await worker.store.update_status(session.id, SessionStatus.COMPLETED)
        elsewhere = left.model_copy(
            update={"claim_id": "new", "places": (("source", "elsewhere"),), "inside": ()}
        )
        load = worker.store.load

        async def a_turn_begins(session_id):
            found = await load(session_id)
            assert await worker.store._take_workspace_claim(elsewhere) == ()
            return found

        with monkeypatch.context() as patch:
            patch.setattr(worker.store, "load", a_turn_begins)
            assert await worker.app.free_session_workspace(session.id, reason="Checked.") == 1
        assert await worker.store._load_workspace_claims(session.id) == (elsewhere,)
        await worker.close()

    asyncio.run(scenario())


def test_a_refused_call_leaves_no_file_open(tmp_path, monkeypatch, state):
    async def scenario():
        worker = Worker(tmp_path)
        environment = worker.app._environment_registry._environments["native"]
        session = await _session(worker)
        unknown = _UNAVAILABLE_LOCAL_EXECUTION_HOST_IDENTITY
        monkeypatch.setattr(workspace_claims, "local_execution_host_identity", lambda: unknown)
        opened = []
        for _ in range(3):
            with pytest.raises(native.WorkspaceWritesRefused):
                await worker.claims.claim_writes(session, environment)
            opened.append(
                sum(
                    os.path.realpath(entry).startswith(str(state))
                    for entry in Path("/proc/self/fd").iterdir()
                )
            )
        assert opened == [0, 0, 0]
        assert list(state.iterdir()) == []
        await worker.close()

    asyncio.run(scenario())


def test_a_tree_is_deleted_once_the_commands_of_each_session_have_ended(tmp_path):
    async def scenario():
        worker = Worker(tmp_path)
        environment = worker.app._environment_registry._environments["native"]
        await worker.run("session")
        await worker.run("child", parent="session")
        parent, child = [await worker.store.load(name) for name in ("session", "child")]
        await worker.claims.claim_writes(child, environment)
        (hold,) = native.holds_of(worker.claims._store, child.id)
        end = hold.note_start()
        await worker.claims.let_go(child.id)
        policy = SessionClosureChildPolicy.RECURSIVE
        with pytest.raises(ValueError, match="free the workspace first"):
            await worker.app.delete_session(parent.id, child_policy=policy)
        os.write(hold.descriptor, f"{end}\n".encode())
        await worker.app.delete_session(parent.id, child_policy=policy)
        assert await worker.store.load(child.id) is None
        await worker.close()

    asyncio.run(scenario())


def test_without_the_option_nothing_is_claimed(tmp_path, state):
    async def scenario():
        class Own(NativeBinding):
            def __init__(self):
                pass

        first, second = (Worker(tmp_path, exclusive=False) for _ in range(2))
        assert not native.wants_exclusive_writes(
            SimpleNamespace(environment=SimpleNamespace(binding=Own()))
        )
        parent = "import os; print(open(f'/proc/{os.getppid()}/cmdline').read())"
        (event,) = await first.run("one", _python(parent))
        assert "_command_supervisor" not in json.dumps(event.payload)
        assert await second.writes("two")
        assert not state.exists()
        await first.close()
        await second.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("noted", "stopped"),
    [
        (b"", True),
        (b"+1\n-1\n+2\n-2\n", True),
        (b"+1\n+2\n-1\n", False),
        (b"+1\n-1", False),
        (b"+1\n-1\n+", False),
        (b"+1\n-1\nnoise\n", False),
    ],
)
def test_a_line_that_was_cut_off_proves_nothing(tmp_path, noted, stopped):
    (tmp_path / "notes").write_bytes(noted)
    with open(tmp_path / "notes", "rb") as notes:
        assert native._all_stopped(notes.fileno()) is stopped


def test_the_notes_are_only_for_their_owner(state):
    folder = native._folder()
    descriptor, notes = native._new_notes("claim")
    os.close(descriptor)
    assert folder == state and folder.stat().st_mode & 0o777 == 0o700
    assert Path(notes.path).stat().st_mode & 0o777 == 0o600
    folder.chmod(0o755)
    with pytest.raises(native.WorkspaceWritesRefused, match="nobody else may open it"):
        native._folder()


def test_the_command_frees_a_workspace(tmp_path, monkeypatch, capsys):
    database = tmp_path / "local.db"
    _seed(database, "waiting", "approver")
    monkeypatch.setenv(_DATABASE_ENV, str(database))
    freed = []

    async def free(self, session_id, *, reason):
        freed.append((session_id, reason))
        return 1

    def run(session_id, reason, *options):
        target = "tests.cli.test_session_close_cli:build_app"
        argv = ["session", "free-workspace", session_id, "--reason", reason, "--target", target]
        return main([*argv, *options])

    for session_id, reason, refusal in (
        ("waiting", "gone", "has no native workspace"),
        ("missing", "gone", "not found"),
        ("waiting", " ", "blank"),
    ):
        assert run(session_id, reason, "--json") == 1
        assert refusal in json.loads(capsys.readouterr().out)["error"]["message"]
    monkeypatch.setattr(CayuApp, "free_session_workspace", free)
    assert run("waiting", "The container restarted.", "--json") == 0
    assert json.loads(capsys.readouterr().out)["freed"] is True
    assert run("waiting", "The container restarted.", "--table") == 0
    assert "Freed the workspace of session waiting." in capsys.readouterr().out
    assert freed == [("waiting", "The container restarted.")] * 2


if __name__ == "__main__":
    asyncio.run(_other(*sys.argv[1:]))
