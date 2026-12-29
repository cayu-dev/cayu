"""Brokered sandboxes kept between sessions with ``BrokeredSandboxReuse``, against a fake broker."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr
from tests.core.test_human_review import identity
from tests.core.test_workspace_mutation_receipts import _SingleToolProvider
from tests.sandbox_broker.test_brokered_sandbox import _project

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.environments import (
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    EnvironmentSpec,
)
from cayu.environments.admission import ExecutionRequirements
from cayu.runners import ExecCommand
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.sandbox_broker import (
    BrokeredCodingBackendOptions,
    BrokeredSandboxCodingEnvironmentFactory,
    BrokeredSandboxPool,
    BrokeredSandboxReuse,
    BrokeredSandboxRunner,
    SandboxBrokerClient,
    SandboxBrokerSettings,
)
from cayu.storage import SQLiteSessionStore
from cayu.testing.sandbox_broker import API_URL, APPLICATION, FakeSandbox
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.workspaces import LocalWorkspace


def _request(
    session_id: str = "coding", environment_name: str = "sandbox", **options
) -> EnvironmentFactoryRequest:
    options.setdefault("agent_name", "coder")
    return EnvironmentFactoryRequest(
        session_id=session_id, environment_name=environment_name, **options
    )


def _factory(
    broker: FakeBroker, source: Path, **overrides
) -> BrokeredSandboxCodingEnvironmentFactory:
    options = {
        "broker": broker.client(),
        "source_workspace": LocalWorkspace(source, workspace_id="project"),
        "egress": "none",
        "sandbox_excluded_directory_names": ("node_modules",),
        "reuse": BrokeredSandboxReuse(),
    }
    options.update(overrides)
    return BrokeredSandboxCodingEnvironmentFactory(**options)


async def _bind(result, session_id: str = "coding", environment_name: str = "sandbox"):
    return await result.environment.binding.bind(
        result.environment.workspace,
        result.environment.runner,
        session_id=session_id,
        agent_name="coder",
        environment_name=environment_name,
    )


async def _session(
    factory,
    session_id: str,
    outcome: str = "completed",
    work=None,
    environment_name: str = "sandbox",
    **request_options,
):
    """Create, bind, run ``work`` on the bound workspace, and finalize one session."""

    result = await factory.create(_request(session_id, environment_name, **request_options))
    bound = await _bind(result, session_id, environment_name)
    if work is not None:
        try:
            await work(bound)
        except BaseException:
            # Free the sandbox's workspace for the tests that follow.
            result.environment.binding.abandon(bound)
            await result.release(EnvironmentFactoryReleaseAction.DISCARD)
            raise
    await result.environment.binding.finalize(bound, outcome=outcome)
    return result, bound


async def _shell(runner: BrokeredSandboxRunner, script: str) -> str:
    executed = await runner.exec(ExecCommand.bash(script), cwd="/workspace")
    assert executed.exit_code == 0, executed.stderr
    return executed.stdout


def test_the_next_session_reuses_the_sandbox_with_nothing_of_the_last_one(
    tmp_path: Path,
) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def leave_traces(bound) -> None:
        await bound.workspace.write_bytes("calc.py", b"changed\n")
        await bound.workspace.write_bytes("added.py", b"added\n")
        await bound.workspace.delete("run.sh")
        await _shell(
            bound.runner,
            "mkdir -p node_modules/pkg .cayu empty/dir locked/sub && echo x > node_modules/pkg/i.js"
            " && echo x > .cayu/note && echo x > locked/sub/f && chmod 0555 empty"
            " && chmod 000 locked",
        )

    async def scenario():
        factory = _factory(broker, source)
        first, _ = await _session(factory, "one", outcome="failed", work=leave_traces)
        second = await factory.create(_request("two"))
        bound = await _bind(second, "two")
        listing = await _shell(
            bound.runner,
            "find . \\( -path ./.git -o -path ./.cayu-bind-seal \\) -prune -o -print | sort",
        )
        calc = (await bound.workspace.read_bytes("calc.py")).content
        await second.environment.binding.finalize(bound, outcome="completed")
        await factory.close_idle_resources()
        return first, second, listing, calc

    first, second, listing, calc = asyncio.run(scenario())
    # One sandbox served both sessions; the second holds exactly the source.
    assert len(broker.sandboxes) == 1 and broker.live() == []
    assert first.metadata["sandbox_id"] == second.metadata["sandbox_id"]
    assert (first.metadata["sandbox_reused"], second.metadata["sandbox_reused"]) == (False, True)
    assert listing.split() == [".", "./calc.py", "./run.sh"]
    assert calc == b"def add(a, b):\n    return a - b\n"
    (sandbox,) = broker.sandboxes.values()
    assert os.access(sandbox.root / "run.sh", os.X_OK)


def test_a_reused_sandbox_skips_allocation_and_setup_commands(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source, setup_commands=("echo setup >> /tmp/setup-runs",))
        await _session(factory, "one")
        creates = broker.calls.count(("POST", "/"))
        await _session(factory, "two")
        await factory.close_idle_resources()
        return creates, broker.calls.count(("POST", "/"))

    first_creates, creates = asyncio.run(scenario())
    assert first_creates == creates == 1
    setups = [argv for argv in broker.started if "setup-runs" in " ".join(argv)]
    assert len(setups) == 1


def test_concurrent_sessions_never_share_a_sandbox(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source)
        one = await factory.create(_request("one"))
        two = await factory.create(_request("two"))
        assert one.metadata["sandbox_id"] != two.metadata["sandbox_id"]
        bound = await _bind(one, "one")
        await one.environment.binding.finalize(bound, outcome="completed")
        bound = await _bind(two, "two")
        # max_idle=1: the first sandbox already waits, so this one is destroyed.
        await two.environment.binding.finalize(bound, outcome="completed")
        assert [sandbox.id for sandbox in broker.live()] == [one.metadata["sandbox_id"]]
        three = await factory.create(_request("three"))
        four = await factory.create(_request("four"))
        await factory.close_idle_resources()
        return one, three, four

    one, three, four = asyncio.run(scenario())
    assert three.metadata["sandbox_id"] == one.metadata["sandbox_id"]
    assert four.metadata["sandbox_reused"] is False
    assert len(broker.sandboxes) == 3
    # Sessions three and four still hold theirs; closing the factory leaves them be.
    assert len(broker.live()) == 2


def test_an_idle_sandbox_keeps_its_lease_until_it_expires(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(
            broker, source, reuse=BrokeredSandboxReuse(idle_seconds=1), renew_every_s=0.05
        )
        await _session(factory, "one")
        renewals = broker.renewals
        await asyncio.sleep(0.3)
        assert len(broker.live()) == 1 and broker.renewals > renewals
        await asyncio.sleep(1.0)
        assert broker.live() == []
        renewals = broker.renewals
        await asyncio.sleep(0.15)
        assert broker.renewals == renewals
        result = await factory.create(_request("two"))
        assert result.metadata["sandbox_reused"] is False
        await result.release(EnvironmentFactoryReleaseAction.DISCARD)

    asyncio.run(scenario())
    assert len(broker.sandboxes) == 2 and broker.live() == []


def test_a_sandbox_gone_while_idle_is_replaced(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source)
        first, _ = await _session(factory, "one")
        broker.expire(first.metadata["sandbox_id"])
        second, _ = await _session(factory, "two")
        await factory.close_idle_resources()
        return first, second

    first, second = asyncio.run(scenario())
    assert second.metadata["sandbox_reused"] is False
    assert first.metadata["sandbox_id"] != second.metadata["sandbox_id"]
    assert broker.live() == []


def test_a_sandbox_near_its_maximum_lifetime_is_not_kept(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        # The fake broker's sandboxes live eight hours.
        factory = _factory(
            broker, source, reuse=BrokeredSandboxReuse(min_lifetime_seconds=9 * 3600)
        )
        await _session(factory, "one")
        assert broker.live() == []

    asyncio.run(scenario())


def test_a_failed_setup_destroys_a_reused_sandbox(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source)
        await _session(factory, "one")
        result = await factory.create(_request("two"))
        assert result.metadata["sandbox_reused"] is True
        await result.release(EnvironmentFactoryReleaseAction.PRESERVE)
        assert broker.live() == []
        third = await factory.create(_request("three"))
        assert third.metadata["sandbox_reused"] is False
        await third.release(EnvironmentFactoryReleaseAction.DISCARD)

    asyncio.run(scenario())
    assert broker.live() == []


def test_a_closed_factory_keeps_no_sandbox(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source)
        result = await factory.create(_request("one"))
        bound = await _bind(result, "one")
        await factory.close_idle_resources()
        await result.environment.binding.finalize(bound, outcome="completed")

    asyncio.run(scenario())
    assert len(broker.sandboxes) == 1 and broker.live() == []


def test_an_old_sessions_runner_cant_reach_the_reused_sandbox(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source)
        first, _ = await _session(factory, "one")
        old = first.environment.runner
        assert isinstance(old, BrokeredSandboxRunner) and old.is_closed
        with pytest.raises(RuntimeError, match="closed"):
            await old.exec(ExecCommand.process("true"))
        second = await factory.create(_request("two"))
        # Closing the old runner, as a late release would, destroys nothing.
        await old.close()
        await first.release(EnvironmentFactoryReleaseAction.DISCARD)
        assert len(broker.live()) == 1
        bound = await _bind(second, "two")
        await second.environment.binding.finalize(bound, outcome="completed")
        await factory.close_idle_resources()

    asyncio.run(scenario())
    assert broker.live() == []


def test_unreachable_discard_spares_a_sandbox_a_session_holds(tmp_path: Path, caplog) -> None:
    caplog.set_level("INFO", logger="cayu.sandbox_broker.coding")
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source)
        first, _ = await _session(factory, "one")
        second = await factory.create(_request("two"))
        assert not await factory.discard_unreachable_allocation(_request("one"), first.metadata)
        assert len(broker.live()) == 1
        bound = await _bind(second, "two")
        await second.environment.binding.finalize(bound, outcome="completed")
        # Now it only waits for reuse, so it goes.
        assert await factory.discard_unreachable_allocation(_request("one"), first.metadata)
        assert broker.live() == []
        third = await factory.create(_request("three"))
        assert third.metadata["sandbox_reused"] is False
        await third.release(EnvironmentFactoryReleaseAction.DISCARD)

    asyncio.run(scenario())
    events = [r.sandbox_pool for r in caplog.records if hasattr(r, "sandbox_pool")]
    assert [e["kind"] for e in events[-3:]] == ["pool_returned", "pool_left", "pool_disposal"]
    assert len({e["stay"] for e in events[-3:]}) == 1


def test_detach_refuses_a_runner_whose_lease_was_lost(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source, renew_every_s=0.05)
        result = await factory.create(_request("one"))
        runner = result.environment.runner
        broker.expire(result.metadata["sandbox_id"])
        await asyncio.sleep(0.2)
        assert runner.lease_keeper.lost is not None
        with pytest.raises(RuntimeError, match="lease"):
            runner.detach()
        assert not runner.is_closed
        await result.release(EnvironmentFactoryReleaseAction.DISCARD)

    asyncio.run(scenario())


def test_reuse_is_part_of_the_configuration_and_the_backend_options() -> None:
    with pytest.raises(ValueError, match="max_idle"):
        BrokeredSandboxReuse(max_idle=0)
    # Shorter than the workspace reset may take.
    with pytest.raises(ValueError, match="min_lifetime_seconds"):
        BrokeredSandboxReuse(min_lifetime_seconds=60)
    with pytest.raises(ValueError, match="idle_seconds"):
        BrokeredSandboxReuse(idle_seconds=0.5)
    with pytest.raises(TypeError, match="reuse"):
        BrokeredCodingBackendOptions(reuse=True)


def test_reuse_changes_the_factory_fingerprint(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    plain = _factory(broker, source, reuse=None)
    reused = _factory(broker, source)
    assert plain.execution_profile_identity != reused.execution_profile_identity
    assert (
        reused.with_source_workspace(LocalWorkspace(source, workspace_id="other")).reuse
        == reused.reuse
    )
    with pytest.raises(TypeError, match="reuse"):
        _factory(broker, source, reuse=True)


def test_a_resumed_session_reuses_its_sandbox_through_the_app(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    class Noop(Tool):
        spec = ToolSpec(name="noop")

        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            return ToolResult(content="ok")

    async def scenario():
        keyring = PublicAuthorityAliasKeyring(
            active_key_id="test",
            keys={"test": SecretStr(base64.urlsafe_b64encode(b"k" * 32).decode().rstrip("="))},
        )
        store = SQLiteSessionStore(
            tmp_path / "sessions.sqlite",
            public_authority_alias_codec=PublicAuthorityAliasCodec(keyring),
        )
        app = CayuApp(
            session_store=store, enable_logging=False, public_authority_alias_keyring=keyring
        )
        app.register_provider(_SingleToolProvider(tool_name="noop", arguments={}), default=True)
        app.register_environment_factory(
            EnvironmentSpec(name="sandbox", execution_profile_identity=identity("brokered")),
            _factory(broker, source),
            default=True,
        )
        app.register_agent(AgentSpec(name="coder", model="scripted-model"), tools=[Noop()])
        try:
            first = [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="coding",
                        agent_name="coder",
                        messages=[Message.text("user", "one")],
                    )
                )
            ]
            live_between = len(broker.live())
            second = [
                event
                async for event in app.resume(
                    ResumeRequest(session_id="coding", messages=[Message.text("user", "two")])
                )
            ]
            assert await app.close_idle_environment_resources()
            return first, live_between, second
        finally:
            await store.close()

    first, live_between, second = asyncio.run(scenario())
    assert first[-1].type == EventType.SESSION_COMPLETED, first[-1].payload
    assert second[-1].type == EventType.SESSION_COMPLETED, second[-1].payload
    assert live_between == 1
    assert len(broker.sandboxes) == 1 and broker.live() == []
    (factory_completed,) = [
        event for event in second if event.type == EventType.ENVIRONMENT_FACTORY_COMPLETED
    ]
    phases = [step["phase"] for step in factory_completed.payload["phase_timings"]]
    assert phases == ["sandbox_reuse"]


def test_sandboxes_are_kept_per_agent_and_never_for_untrusted_work(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source, reuse=BrokeredSandboxReuse(max_idle=2))
        first, _ = await _session(factory, "one")
        other, _ = await _session(factory, "two", agent_name="reviewer")
        mine, _ = await _session(factory, "three")
        untrusted = ExecutionRequirements.untrusted(network_access="unrestricted")
        strict = await factory.create(_request("four", execution_requirements=untrusted))
        await strict.release(EnvironmentFactoryReleaseAction.DISCARD)
        await factory.close_idle_resources()
        return first, other, mine, strict

    first, other, mine, strict = asyncio.run(scenario())
    assert other.metadata["sandbox_reused"] is False
    assert other.metadata["sandbox_id"] != first.metadata["sandbox_id"]
    assert mine.metadata["sandbox_id"] == first.metadata["sandbox_id"]
    assert strict.metadata["sandbox_reused"] is False
    assert broker.live() == []


def test_a_sandbox_being_taken_is_spared_by_unreachable_discard(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source)
        first, _ = await _session(factory, "one")
        key = factory._reuse_key(_request("two"))
        assert key is not None
        taken = await factory._take_idle(key)
        assert taken is not None
        assert not await factory.discard_unreachable_allocation(_request("one"), first.metadata)
        assert len(broker.live()) == 1
        sandbox, keeper = taken
        factory._pool._checking_out.discard(sandbox.id)
        await keeper.stop()
        await factory.broker.destroy(sandbox.id)

    asyncio.run(scenario())
    assert broker.live() == []


def test_releasing_idle_sandboxes_skips_one_taken_meanwhile(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source, reuse=BrokeredSandboxReuse(max_idle=2))
        one = await factory.create(_request("one"))
        two = await factory.create(_request("two"))
        for result, session_id in ((one, "one"), (two, "two")):
            bound = await _bind(result, session_id)
            await result.environment.binding.finalize(bound, outcome="completed")
        destroy = factory._destroy_idle

        async def slow_destroy(entry):
            # While the first goes, a session takes the second.
            if entry.sandbox.id == one.metadata["sandbox_id"]:
                taken.append(await factory.create(_request("three")))
            await destroy(entry)

        taken = []
        factory._destroy_idle = slow_destroy
        await factory.release_idle_resources()
        factory._destroy_idle = destroy
        assert taken[0].metadata["sandbox_reused"] is True
        await taken[0].release(EnvironmentFactoryReleaseAction.DISCARD)

    asyncio.run(scenario())
    assert broker.live() == []


def test_detach_refuses_while_a_cancelled_command_is_settling(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        result = await _factory(broker, source).create(_request("one"))
        runner = result.environment.runner
        runner._cancellations_settling = 1
        with pytest.raises(RuntimeError, match="unknown state"):
            runner.detach()
        runner._cancellations_settling = 0
        await result.release(EnvironmentFactoryReleaseAction.DISCARD)

    asyncio.run(scenario())
    assert broker.live() == []


# Delta copy-in ----------------------------------------------------------------


def _uploads(broker: FakeBroker) -> int:
    return len([request for request in broker.storage_requests if request.method == "PUT"])


def test_a_reused_sandbox_receives_only_the_files_that_changed(tmp_path: Path) -> None:
    source = _project(tmp_path)
    (source / "pkg").mkdir()
    for index in range(20):
        (source / "pkg" / f"m{index}.py").write_text(f"VALUE = {index}\n")
    broker = FakeBroker(tmp_path / "cloud")

    async def edit(bound) -> None:
        await bound.workspace.write_bytes("pkg/m1.py", b"VALUE = 'session'\n")

    async def scenario():
        factory = _factory(broker, source)
        _, first = await _session(factory, "one", work=edit)
        uploads = _uploads(broker)
        # Copy-back published m1.py, so the sandbox holds it as the source now does.
        (source / "pkg" / "m2.py").write_text("VALUE = 'outside'\n")
        second = await factory.create(_request("two"))
        bound = await _bind(second, "two")
        content = (await bound.workspace.read_bytes("pkg/m2.py")).content
        await second.environment.binding.finalize(bound, outcome="completed")
        await factory.close_idle_resources()
        return first, bound, uploads, content

    first, bound, uploads, content = asyncio.run(scenario())
    assert "copy_in_scope" not in first.metadata["sync_binding"]
    sync = bound.metadata["sync_binding"]
    assert (sync["copy_in_scope"], sync["transferred_files"]) == ("changed", 1)
    assert sync["unchanged_files"] == 21
    assert sync["copied_files"] == 22
    assert content == b"VALUE = 'outside'\n"
    assert _uploads(broker) == uploads + 1
    assert broker.live() == []


def test_a_reset_recopies_kept_files_a_session_tampered_with(tmp_path: Path) -> None:
    source = _project(tmp_path)
    (source / "pkg").mkdir()
    (source / "pkg" / "a.py").write_text("A = 1\n")
    (source / "pkg" / "b.py").write_text("B = 1\n")
    broker = FakeBroker(tmp_path / "cloud")

    async def tamper(bound) -> None:
        await _shell(
            bound.runner,
            # A read-only file, a second link to another, and a directory swapped for a
            # symlink to an identical copy outside the workspace.
            "chmod 0444 calc.py && ln run.sh ../run-link-$$ && cp -r pkg ../pkg-copy-$$"
            " && rm -rf pkg && ln -s ../pkg-copy-$$ pkg"
            # A module that would shadow the reset's own imports.
            " && : > json.py",
        )

    async def scenario():
        factory = _factory(broker, source)
        await _session(factory, "one", outcome="failed", work=tamper)
        second = await factory.create(_request("two"))
        bound = await _bind(second, "two")
        await _shell(bound.runner, "test ! -e json.py")
        listing = await _shell(
            bound.runner,
            "python3 -c 'import os, stat, sys\n"
            "for p in sys.argv[1:]:\n"
            "    i = os.lstat(p)\n"
            "    d = stat.S_ISDIR(i.st_mode)\n"
            "    print(p, oct(i.st_mode & 0o777)[2:], 0 if d else i.st_nlink)'"
            " calc.py run.sh pkg pkg/a.py pkg/b.py",
        )
        await bound.workspace.write_bytes("calc.py", b"writable\n")
        await second.environment.binding.finalize(bound, outcome="failed")
        await factory.close_idle_resources()
        return bound, listing

    bound, listing = asyncio.run(scenario())
    assert listing.splitlines() == [
        "calc.py 644 1",
        "run.sh 755 1",
        "pkg 755 0",
        "pkg/a.py 644 1",
        "pkg/b.py 644 1",
    ]
    # Whatever the target could still vouch for was kept, and everything else crossed.
    sync = bound.metadata["sync_binding"]
    assert sync["unchanged_files"] + sync["transferred_files"] == 4
    assert sync["transferred_files"] >= 3


def test_a_kept_file_gets_back_the_permissions_copy_in_gives_it(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        factory = _factory(broker, source)
        await _session(
            factory,
            "one",
            outcome="failed",
            work=lambda bound: _shell(bound.runner, "chmod 0444 calc.py && chmod 0700 run.sh"),
        )
        _, bound = await _session(
            factory,
            "two",
            work=lambda bound: bound.workspace.write_bytes("calc.py", b"writable\n"),
        )
        await factory.close_idle_resources()
        return bound

    sync = asyncio.run(scenario()).metadata["sync_binding"]
    assert (sync["unchanged_files"], sync["transferred_files"]) == (2, 0)
    assert (source / "calc.py").read_bytes() == b"writable\n"
    assert broker.live() == []


def test_kept_paths_too_many_for_one_command_are_all_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.sandbox_broker import coding

    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    monkeypatch.setattr(
        coding, "MAX_COMMAND_STDIN_BYTES", coding._WORKSPACE_RESET_STDIN_MARGIN_BYTES
    )

    async def scenario():
        factory = _factory(broker, source)
        await _session(factory, "one")
        _, bound = await _session(factory, "two")
        await factory.close_idle_resources()
        return bound

    sync = asyncio.run(scenario()).metadata["sync_binding"]
    assert (sync["transferred_files"], sync["unchanged_files"]) == (2, 0)
    assert broker.live() == []


def test_factories_sharing_a_pool_reuse_a_sandbox_across_environments_and_sources(
    tmp_path: Path,
) -> None:
    source = _project(tmp_path)
    moved = shutil.copytree(source, tmp_path / "slot-1-2")
    (moved / "calc.py").write_bytes(b"def add(a, b):\n    return a + b\n")
    broker = FakeBroker(tmp_path / "cloud")
    pool = BrokeredSandboxPool()
    read = {}

    async def read_calc(bound) -> None:
        read["calc"] = (await bound.workspace.read_bytes("calc.py")).content

    async def scenario():
        first_factory = _factory(broker, source, reuse_pool=pool)
        next_factory = _factory(broker, moved, reuse_pool=pool)
        first, _ = await _session(first_factory, "one", environment_name="slot-1-1")
        second, bound = await _session(
            next_factory, "two", environment_name="slot-1-2", work=read_calc
        )
        await next_factory.close_idle_resources()
        return first, second, bound, read["calc"]

    first, second, bound, calc = asyncio.run(scenario())
    assert second.metadata["sandbox_reused"] is True
    assert second.metadata["sandbox_id"] == first.metadata["sandbox_id"]
    # The reset made /workspace the second factory's source, and sent only what differs.
    assert calc == b"def add(a, b):\n    return a + b\n"
    sync = bound.metadata["sync_binding"]
    assert (sync["copy_in_scope"], sync["transferred_files"]) == ("changed", 1)
    assert len(broker.sandboxes) == 1 and broker.live() == []


def test_without_a_shared_pool_each_factory_keeps_sandboxes_for_its_own_environment(
    tmp_path: Path,
) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        first_factory = _factory(broker, source)
        next_factory = _factory(broker, source)
        first, _ = await _session(first_factory, "one", environment_name="slot-1-1")
        other, _ = await _session(next_factory, "two", environment_name="slot-1-2")
        elsewhere, _ = await _session(first_factory, "three", environment_name="slot-1-2")
        again, _ = await _session(first_factory, "four", environment_name="slot-1-1")
        for factory in (first_factory, next_factory):
            await factory.close_idle_resources()
        return first, other, elsewhere, again

    first, other, elsewhere, again = asyncio.run(scenario())
    assert other.metadata["sandbox_reused"] is False
    assert elsewhere.metadata["sandbox_reused"] is False
    assert again.metadata["sandbox_id"] == first.metadata["sandbox_id"]
    assert broker.live() == []


def test_a_shared_pool_never_hands_a_sandbox_to_a_factory_built_differently(
    tmp_path: Path,
) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    pool = BrokeredSandboxPool()

    async def scenario():
        plain = _factory(broker, source, reuse_pool=pool)
        installing = _factory(
            broker, source, reuse_pool=pool, setup_commands=("echo setup >> /tmp/setup-runs",)
        )
        first, _ = await _session(plain, "one", environment_name="slot-1-1")
        other, _ = await _session(installing, "two", environment_name="slot-1-2")
        await plain.close_idle_resources()
        return first, other

    first, other = asyncio.run(scenario())
    assert other.metadata["sandbox_reused"] is False
    assert other.metadata["sandbox_id"] != first.metadata["sandbox_id"]
    assert broker.live() == []


def test_a_sandbox_another_factory_of_the_pool_holds_is_spared_by_unreachable_discard(
    tmp_path: Path,
) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    pool = BrokeredSandboxPool()

    async def scenario():
        first_factory = _factory(broker, source, reuse_pool=pool)
        next_factory = _factory(broker, source, reuse_pool=pool)
        first, _ = await _session(first_factory, "one", environment_name="slot-1-1")
        held = await next_factory.create(_request("two"))
        assert held.metadata["sandbox_id"] == first.metadata["sandbox_id"]
        spared = await first_factory.discard_unreachable_allocation(_request("one"), first.metadata)
        await held.release(EnvironmentFactoryReleaseAction.DISCARD)
        return spared

    assert asyncio.run(scenario()) is False
    assert broker.live() == []


def test_a_shared_pool_needs_reuse_and_is_kept_by_a_rebuilt_factory(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    pool = BrokeredSandboxPool()
    with pytest.raises(ValueError, match="reuse_pool needs reuse"):
        _factory(broker, source, reuse=None, reuse_pool=pool)
    with pytest.raises(TypeError, match="reuse_pool"):
        _factory(broker, source, reuse_pool=object())
    shared = _factory(broker, source, reuse_pool=pool)
    rebuilt = shared.with_source_workspace(LocalWorkspace(source, workspace_id="project"))
    assert rebuilt is not None and rebuilt.reuse_pool is pool
    own = _factory(broker, source)
    assert own.reuse_pool is None
    # A kept lease renews with the credential it was allocated with.
    rotated = BrokeredSandboxCodingEnvironmentFactory(
        broker=SandboxBrokerClient(
            SandboxBrokerSettings(api_url=API_URL, application_id=APPLICATION, token="rotated")
        ),
        source_workspace=LocalWorkspace(source, workspace_id="project"),
        egress="none",
        sandbox_excluded_directory_names=("node_modules",),
        reuse=BrokeredSandboxReuse(),
        reuse_pool=pool,
    )
    assert rotated._sandbox_fingerprint != shared._sandbox_fingerprint
    assert (
        shared.execution_profile_identity.implementation_version
        != own.execution_profile_identity.implementation_version
    )


def test_a_pool_shared_across_agents_hands_a_sandbox_to_another_agent(tmp_path: Path) -> None:
    source = _project(tmp_path)
    moved = shutil.copytree(source, tmp_path / "slot-1-verify")
    (moved / "calc.py").write_bytes(b"def add(a, b):\n    return a + b\n")
    broker = FakeBroker(tmp_path / "cloud")
    pool = BrokeredSandboxPool(share_across_agents=True)
    read = {}

    async def leave_traces(bound) -> None:
        await bound.workspace.write_bytes("found.txt", b"hunter's note\n")

    async def read_calc(bound) -> None:
        read["calc"] = (await bound.workspace.read_bytes("calc.py")).content
        read["found"] = await _shell(bound.runner, "test -e found.txt && echo yes || echo no")

    async def scenario():
        hunt = _factory(broker, source, reuse_pool=pool, sync_back="never")
        verify = _factory(broker, moved, reuse_pool=pool)
        first, _ = await _session(
            hunt, "one", environment_name="slot-1-hunt", agent_name="hunter", work=leave_traces
        )
        second, bound = await _session(
            verify, "two", environment_name="slot-1-verify", agent_name="verifier", work=read_calc
        )
        await verify.close_idle_resources()
        return first, second, bound

    first, second, bound = asyncio.run(scenario())
    assert second.metadata["sandbox_reused"] is True
    assert second.metadata["sandbox_id"] == first.metadata["sandbox_id"]
    # The verifier saw its own source in /workspace, nothing the hunter wrote there.
    assert read == {"calc": b"def add(a, b):\n    return a + b\n", "found": "no\n"}
    assert bound.metadata["sync_binding"]["copy_in_scope"] == "changed"
    assert len(broker.sandboxes) == 1 and broker.live() == []


def test_a_shared_pool_keeps_each_agents_sandboxes_for_that_agent_by_default(
    tmp_path: Path,
) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    pool = BrokeredSandboxPool()
    assert pool.share_across_agents is False

    async def scenario():
        hunt = _factory(broker, source, reuse=BrokeredSandboxReuse(max_idle=2), reuse_pool=pool)
        verify = _factory(broker, source, reuse=BrokeredSandboxReuse(max_idle=2), reuse_pool=pool)
        first, _ = await _session(hunt, "one", environment_name="hunt", agent_name="hunter")
        other, _ = await _session(verify, "two", environment_name="verify", agent_name="verifier")
        again, _ = await _session(hunt, "three", environment_name="hunt", agent_name="hunter")
        await hunt.close_idle_resources()
        return first, other, again

    first, other, again = asyncio.run(scenario())
    assert other.metadata["sandbox_reused"] is False
    assert other.metadata["sandbox_id"] != first.metadata["sandbox_id"]
    assert again.metadata["sandbox_id"] == first.metadata["sandbox_id"]
    assert broker.live() == []


def test_a_pool_shared_across_agents_matches_execution_requirements(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    pool = BrokeredSandboxPool(share_across_agents=True)

    async def scenario():
        factory = _factory(broker, source, reuse_pool=pool)
        first, _ = await _session(factory, "one", agent_name="hunter")
        stricter = ExecutionRequirements.trusted(network_access="deny_by_default")
        other, _ = await _session(
            factory, "two", agent_name="verifier", execution_requirements=stricter
        )
        untrusted = ExecutionRequirements.untrusted(network_access="unrestricted")
        strict = await factory.create(
            _request("three", agent_name="fixer", execution_requirements=untrusted)
        )
        await strict.release(EnvironmentFactoryReleaseAction.DISCARD)
        same, _ = await _session(factory, "four", agent_name="fixer")
        await factory.close_idle_resources()
        return first, other, strict, same

    first, other, strict, same = asyncio.run(scenario())
    assert other.metadata["sandbox_reused"] is False
    assert other.metadata["sandbox_id"] != first.metadata["sandbox_id"]
    assert strict.metadata["sandbox_reused"] is False
    # The hunter's sandbox waited on, and a fixer with its requirements took it.
    assert same.metadata["sandbox_id"] == first.metadata["sandbox_id"]
    assert broker.live() == []


def test_a_pool_shared_across_agents_never_crosses_applications(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    broker.applications.add("other-app")
    pool = BrokeredSandboxPool(share_across_agents=True)

    async def scenario():
        mine = _factory(broker, source, reuse_pool=pool)
        theirs = BrokeredSandboxCodingEnvironmentFactory(
            broker=broker.client(application_id="other-app"),
            source_workspace=LocalWorkspace(source, workspace_id="project"),
            egress="none",
            sandbox_excluded_directory_names=("node_modules",),
            reuse=BrokeredSandboxReuse(),
            reuse_pool=pool,
        )
        first, _ = await _session(mine, "one", agent_name="hunter")
        other, _ = await _session(theirs, "two", agent_name="verifier")
        again, _ = await _session(mine, "three", agent_name="verifier")
        await mine.close_idle_resources()
        return first, other, again

    first, other, again = asyncio.run(scenario())
    assert other.metadata["sandbox_reused"] is False
    assert other.metadata["sandbox_id"] != first.metadata["sandbox_id"]
    assert broker.sandboxes[other.metadata["sandbox_id"]].application == "other-app"
    assert again.metadata["sandbox_id"] == first.metadata["sandbox_id"]
    assert broker.live() == []


def test_sharing_across_agents_is_a_bool_and_part_of_the_configuration(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    with pytest.raises(TypeError, match="share_across_agents"):
        BrokeredSandboxPool(share_across_agents="yes")
    across = _factory(broker, source, reuse_pool=BrokeredSandboxPool(share_across_agents=True))
    per_agent = _factory(broker, source, reuse_pool=BrokeredSandboxPool())
    assert across._sandbox_fingerprint == per_agent._sandbox_fingerprint
    assert (
        across.execution_profile_identity.implementation_version
        != per_agent.execution_profile_identity.implementation_version
    )
    rebuilt = across.with_source_workspace(LocalWorkspace(source, workspace_id="project"))
    assert rebuilt is not None and rebuilt.reuse_pool is across.reuse_pool


def test_pool_history_survives_cancelled_checkout(tmp_path, caplog, monkeypatch):
    caplog.set_level("INFO", logger="cayu.sandbox_broker.coding")
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        pool = BrokeredSandboxPool()
        a, b = (_factory(broker, source, reuse_pool=pool) for _ in range(2))
        await _session(a, "one")

        async def cancel(*args):
            raise asyncio.CancelledError

        with monkeypatch.context() as m:
            m.setattr(b.broker, "get", cancel)
            with pytest.raises(asyncio.CancelledError):
                await b.create(_request("two"))
        await _session(b, "three")
        await a.close_idle_resources()

    asyncio.run(scenario())
    events = [r.sandbox_pool for r in caplog.records if hasattr(r, "sandbox_pool")]
    assert [e["kind"] for e in events] == [
        "pool_returned",
        "pool_reparked",
        "pool_taken",
        "pool_returned",
        "pool_left",
        "pool_disposal",
    ]
    assert events[0]["stay"] == events[2]["stay"] != events[3]["stay"] == events[4]["stay"]
    assert events[4]["reason"] == "closed"
    assert len(set(e["event_id"] for e in events)) == len(events)
    assert str(tmp_path) not in str(events)
    assert not broker.live()


def test_observer_failure_does_not_prevent_disposal(tmp_path, monkeypatch):
    from cayu.sandbox_broker import coding

    broker = FakeBroker(tmp_path / "cloud")

    def fail(*args, **kwargs):
        raise RuntimeError

    monkeypatch.setattr(coding._LOGGER, "info", fail)

    async def scenario():
        factory = _factory(broker, _project(tmp_path))
        await _session(factory, "one")
        await _session(factory, "two")
        await factory.release_idle_resources()

    asyncio.run(scenario())
    assert not broker.live()
    assert broker.calls.count(("POST", "/")) == 1


@pytest.mark.parametrize(
    "answer", [200, 404, 405, 409, "timeout", "cancel", "transient", "slow", None]
)
def test_pool_delivery_is_optional_and_precedes_delete(tmp_path, monkeypatch, answer):
    broker = FakeBroker(tmp_path / "cloud")
    record = FakeSandbox.record
    if answer is not None:
        monkeypatch.setattr(
            FakeSandbox, "record", lambda self: {**record(self), "pool_events": True}
        )
    seen = []
    handle = broker.handle

    async def intercept(request):
        if request.url.path.endswith("/events"):
            seen.append(json.loads(request.content))
            if answer == "transient":
                if len(seen) == 1:
                    return httpx.Response(503)
                return httpx.Response(200, json={})
            if answer == "slow":
                if len(seen) == 1:
                    await asyncio.sleep(0.25)
                return httpx.Response(200, json={})
            if answer == "timeout":
                await asyncio.sleep(5)
            if answer == "cancel":
                raise asyncio.CancelledError
            return httpx.Response(answer, json={})
        if request.method == "DELETE":
            seen.append(dict(kind="DELETE"))
        return await handle(request)

    monkeypatch.setattr(broker, "handle", intercept)

    async def scenario():
        factory = _factory(broker, _project(tmp_path))
        await _session(factory, "one")
        await _session(factory, "two")
        await factory.close_idle_resources()

    asyncio.run(scenario())
    assert not broker.live()
    assert broker.calls.count(("POST", "/")) == 1
    if answer is None:
        assert seen == [dict(kind="DELETE")]
    elif answer == "timeout":
        # Some stays may be missing once the delivery deadline is exhausted.
        assert seen[0]["kind"] == "pool_returned"
        assert seen[-1] == dict(kind="DELETE")
        assert len(seen) <= 2 * 4 + 1
    else:
        if answer == "transient":
            assert seen[0] == seen[1]
            seen.pop(0)
        assert [m["kind"] for m in seen] == [
            "pool_returned",
            "pool_taken",
            "pool_returned",
            "pool_left",
            "DELETE",
        ]
        assert seen[3]["detail"]["reason"] == "closed"
        assert seen[0]["detail"]["stay"] == seen[1]["detail"]["stay"] != seen[2]["detail"]["stay"]


@pytest.mark.parametrize("offer", [None, 1, "yes", {}, False, True])
def test_unknown_pool_capability_does_not_invalidate_record(offer):
    from cayu.sandbox_broker.client import SandboxRecord

    record = SandboxRecord.model_validate(
        dict(
            id="one",
            application_id="app",
            image="test",
            egress={"mode": "none"},
            status="ready",
            pool_events=offer,
        )
    )
    assert record.pool_events is (offer is True)


def test_failed_pool_report_scheduling_still_deletes(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO", logger="cayu.sandbox_broker.coding")
    broker = FakeBroker(tmp_path / "cloud")
    record = FakeSandbox.record
    monkeypatch.setattr(FakeSandbox, "record", lambda self: {**record(self), "pool_events": True})
    rejected = []

    async def scenario():
        factory = _factory(broker, _project(tmp_path))
        await _session(factory, "one")
        loop = asyncio.get_running_loop()
        schedule = loop.create_task

        def reject_report(coro, **kwargs):
            if coro.__name__ == "send":
                rejected.append(coro)
                raise RuntimeError("report scheduling failed")
            return schedule(coro, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(loop, "create_task", reject_report)
            await factory.close_idle_resources()

    asyncio.run(scenario())
    assert not broker.live()
    assert len(rejected) == 1 and rejected[0].cr_frame is None
    assert any(getattr(r, "sandbox_pool", {}).get("kind") == "pool_left" for r in caplog.records)


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_setup_drains_checkout_before_delete(tmp_path, monkeypatch, cancel):
    broker = FakeBroker(tmp_path / "cloud")
    record = FakeSandbox.record
    monkeypatch.setattr(FakeSandbox, "record", lambda self: {**record(self), "pool_events": True})
    seen = []
    handle = broker.handle
    release_return = asyncio.Event()

    async def intercept(request):
        if request.url.path.endswith("/events"):
            kind = json.loads(request.content)["kind"]
            if kind == "pool_returned":
                await release_return.wait()
            seen.append(kind)
            return httpx.Response(200, json={})
        if request.method == "DELETE":
            seen.append("DELETE")
        return await handle(request)

    monkeypatch.setattr(broker, "handle", intercept)

    async def scenario():
        factory = _factory(broker, _project(tmp_path))
        await _session(factory, "one")
        result = await factory.create(_request("two"))
        assert result.metadata["sandbox_reused"] is True
        release = asyncio.create_task(result.release(EnvironmentFactoryReleaseAction.PRESERVE))
        if cancel:
            asyncio.get_running_loop().call_later(0.03, release.cancel)
            with pytest.raises(asyncio.CancelledError):
                await release
            release_return.set()
            await asyncio.sleep(0)
            assert seen == ["DELETE"]
        else:
            asyncio.get_running_loop().call_later(0.03, release_return.set)
            await release
            assert seen == ["pool_returned", "pool_taken", "DELETE"]

    asyncio.run(scenario())
    assert not broker.live()


def test_unanswered_pool_reports_delay_disposal_only_to_their_deadline(tmp_path, monkeypatch):
    broker = FakeBroker(tmp_path / "cloud")
    record = FakeSandbox.record
    monkeypatch.setattr(FakeSandbox, "record", lambda self: {**record(self), "pool_events": True})
    handle = broker.handle
    hanging = []

    async def intercept(request):
        if request.url.path.endswith("/events"):
            hanging.append(request)
            await asyncio.sleep(30)
        return await handle(request)

    monkeypatch.setattr(broker, "handle", intercept)
    elapsed = []

    async def scenario():
        factory = _factory(broker, _project(tmp_path))
        await _session(factory, "one")
        loop = asyncio.get_running_loop()
        # The return's report is past its deadline, so only the departure's can delay.
        await asyncio.sleep(1.1)
        started = loop.time()
        await factory.close_idle_resources()
        elapsed.append(loop.time() - started)
        assert not [task for task in asyncio.all_tasks() if "send" in repr(task.get_coro())]

    asyncio.run(scenario())
    assert hanging and not broker.live()
    assert elapsed[0] < 1.3


def test_cancelled_pool_shutdown_stays_cancelled_when_delete_fails(tmp_path, monkeypatch):
    from cayu.sandbox_broker.client import SandboxBrokerUnavailableError

    broker = FakeBroker(tmp_path / "cloud")
    record = FakeSandbox.record
    monkeypatch.setattr(FakeSandbox, "record", lambda self: {**record(self), "pool_events": True})
    handle = broker.handle
    waiting = asyncio.Event()
    deletes = []

    async def intercept(request):
        if request.url.path.endswith("/events"):
            if json.loads(request.content)["kind"] == "pool_left":
                waiting.set()
                await asyncio.sleep(30)
            return httpx.Response(200, json={})
        return await handle(request)

    monkeypatch.setattr(broker, "handle", intercept)

    async def scenario():
        factory = _factory(broker, _project(tmp_path))
        await _session(factory, "one")

        async def unavailable(sandbox_id):
            deletes.append(sandbox_id)
            raise SandboxBrokerUnavailableError("broker is down")

        monkeypatch.setattr(factory.broker, "destroy", unavailable)
        closing = asyncio.create_task(factory.close_idle_resources())
        await asyncio.wait_for(waiting.wait(), 5)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing

    asyncio.run(scenario())
    assert len(deletes) == 1


@pytest.mark.parametrize("delete_fails", [False, True])
def test_cancelled_checked_out_release_stays_cancelled(tmp_path, monkeypatch, delete_fails):
    from cayu.sandbox_broker.client import SandboxBrokerClient, SandboxBrokerUnavailableError
    from cayu.sandbox_broker.runner import BrokeredSandboxRunner

    broker = FakeBroker(tmp_path / "cloud")
    record = FakeSandbox.record
    monkeypatch.setattr(FakeSandbox, "record", lambda self: {**record(self), "pool_events": True})
    handle = broker.handle
    release_return = asyncio.Event()
    closed = []

    async def intercept(request):
        if request.url.path.endswith("/events"):
            if json.loads(request.content)["kind"] == "pool_returned":
                await release_return.wait()
            return httpx.Response(200, json={})
        return await handle(request)

    monkeypatch.setattr(broker, "handle", intercept)
    close = BrokeredSandboxRunner.close

    async def watched(self):
        try:
            await close(self)
        finally:
            closed.append(self.is_closed)

    monkeypatch.setattr(BrokeredSandboxRunner, "close", watched)

    async def scenario():
        factory = _factory(broker, _project(tmp_path))
        await _session(factory, "one")
        result = await factory.create(_request("two"))
        if delete_fails:

            async def offline(self, sandbox_id):
                raise SandboxBrokerUnavailableError("offline")

            monkeypatch.setattr(SandboxBrokerClient, "destroy", offline)
        release = asyncio.create_task(result.release(EnvironmentFactoryReleaseAction.PRESERVE))
        asyncio.get_running_loop().call_later(0.03, release.cancel)
        with pytest.raises(asyncio.CancelledError):
            await release
        release_return.set()

    asyncio.run(scenario())
    # Closed once the sandbox is gone; left open for another try when deletion failed.
    assert closed and closed[-1] is (not delete_fails)


@pytest.mark.parametrize("gap", [40, 90])
@pytest.mark.parametrize("policy", ["off", "default", "short", "final"])
def test_matched_session_trace(tmp_path, caplog, monkeypatch, gap, policy):
    """Replay waits on a logical clock. Exercise real checkout and retirement with a fake broker."""
    caplog.set_level("INFO", logger="cayu.sandbox_broker.coding")
    broker = FakeBroker(tmp_path / "cloud")
    retention = 60 if policy == "short" else 600

    async def scenario():
        factory = _factory(
            broker,
            _project(tmp_path),
            setup_commands=("echo setup",),
            reuse=None if policy == "off" else BrokeredSandboxReuse(idle_seconds=retention),
        )
        await _session(factory, "one")
        loop = asyncio.get_running_loop()
        original_time = loop.time
        offset = 0
        monkeypatch.setattr(loop, "time", lambda: original_time() + offset)

        async def advance(seconds):
            nonlocal offset
            # Arm the factory's actual expiry timer before advancing the loop.
            await asyncio.sleep(0)
            offset += seconds
            await asyncio.sleep(0.01)
            if seconds >= retention and policy != "off":
                assert not factory._pool._idle

        await advance(gap)
        await _session(factory, "two")
        if policy == "final":
            # No background process, pending review or further consumer here.
            await factory.release_idle_resources()
        elif policy != "off":
            await advance(retention)
        await factory.close_idle_resources()

    asyncio.run(scenario())
    starts = broker.calls.count(("POST", "/"))
    events = [r.sandbox_pool for r in caplog.records if hasattr(r, "sandbox_pool")]
    hits = sum(e["kind"] == "pool_taken" for e in events)
    expired = sum(e["kind"] == "pool_left" and e["reason"] == "idle_expired" for e in events)
    assert starts == 1 + (policy == "off" or (policy == "short" and gap >= retention))
    assert hits == 2 - starts
    assert expired == (starts if policy in ("short", "default") else 0)
    assert not broker.live()
    assert sum("echo setup" in " ".join(argv) for argv in broker.started) == starts
