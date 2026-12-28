"""A brokered coding binding proves a coding-product run the way Docker's does.

With the product's source-copy authority in a session's request, the binding
checks the copied tree against the admitted revision, and at finalization takes
the final Git status, summary and diff that the runtime seals into the
finalization receipt. Without that authority it does none of it.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from tests.sandbox_broker.test_brokered_sandbox import _bind, _factory, _project, _request

from cayu._coding_product_authority import (
    CODING_PRODUCT_SOURCE_AUTHORITY_METADATA_KEY,
    CodingProductSourceCopyAuthority,
)
from cayu.environments._copy_back_guard import CopyBackGuard, CopyBackSettled, copy_back_guard
from cayu.environments.bindings import WorkspaceSnapshot
from cayu.runners import ExecCommand
from cayu.runtime._final_workspace_payloads import _final_git_receipt_payload
from cayu.sandbox_broker import BrokeredSandboxCodingEnvironmentFactory
from cayu.sandbox_broker.client import MAX_COMMAND_OUTPUT_BYTES
from cayu.sandbox_broker.coding import BrokeredSandboxCodingBinding
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.workspaces import LocalWorkspace
from cayu.workspaces.revisions import (
    WorkspaceRevisionObservationLimits,
    observe_deterministic_workspace,
)

_FINGERPRINT = "sha256:" + "f" * 64
_EXCLUDED = (".cayu", ".git", ".runtime")


async def _authority(source: Path) -> CodingProductSourceCopyAuthority:
    """What the product admits: the source's revision as its own observer sees it."""

    limits = WorkspaceRevisionObservationLimits()
    observed = await observe_deterministic_workspace(
        LocalWorkspace(source, workspace_id="project", excluded_directory_names=_EXCLUDED),
        observer="cayu-coding-product-source",
        limits=limits,
    )
    assert observed.revision is not None
    return CodingProductSourceCopyAuthority(
        request_fingerprint=_FINGERPRINT,
        source_workspace_id="project",
        baseline_revision=observed.revision,
        observation_limits=limits,
    )


def _product_factory(
    broker: FakeBroker, source: Path, **overrides: Any
) -> BrokeredSandboxCodingEnvironmentFactory:
    return _factory(
        broker,
        source,
        source_workspace=LocalWorkspace(
            source, workspace_id="project", excluded_directory_names=_EXCLUDED
        ),
        egress="none",
        **overrides,
    )


def _product_request(authority: CodingProductSourceCopyAuthority):
    return _request(
        metadata={CODING_PRODUCT_SOURCE_AUTHORITY_METADATA_KEY: authority.model_dump(mode="json")}
    )


def _receipt(result, bound, snapshot: WorkspaceSnapshot | None, binding=None):
    return _final_git_receipt_payload(
        snapshot,
        binding=result.environment.binding if binding is None else binding,
        destination_workspace_id="project",
        workload_workspace_id=bound.workspace.id,
        expected_destination_workspace_id="project",
        expected_workload_workspace_id=bound.workspace.id,
    )


def test_the_binding_seals_final_git_evidence_for_a_product_run(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        authority = await _authority(source)
        result = await _product_factory(broker, source).create(_product_request(authority))
        bound = await _bind(result)
        await bound.workspace.write_bytes("calc.py", b"def add(a, b):\n    return a + b\n")
        await bound.workspace.create_bytes("notes.txt", b"fixed\n")
        snapshot = await result.environment.binding.finalize(bound, outcome="completed")
        return authority, result, bound, snapshot

    authority, result, bound, snapshot = asyncio.run(scenario())

    assert type(result.environment.binding) is BrokeredSandboxCodingBinding
    assert snapshot is not None
    evidence = snapshot.metadata["final_git_evidence"]
    assert evidence["request_fingerprint"] == _FINGERPRINT
    assert evidence["source_workspace_id"] == "project"
    assert evidence["baseline_revision"] == authority.baseline_revision
    assert evidence["workspace_revision"] != authority.baseline_revision
    assert [
        (change["path"], change["index"], change["worktree"])
        for change in evidence["status"]["structured"]["changes"]
    ] == [("calc.py", " ", "M"), ("notes.txt", "?", "?")]
    assert evidence["diff"]["structured"]["truncated"] is False
    assert "+    return a + b" in evidence["diff"]["content"]
    assert "+fixed" in evidence["diff"]["content"]
    # The runtime seals it for exactly this binding type, as for Docker's.
    receipt = _receipt(result, bound, snapshot)
    assert receipt is not None
    assert receipt["schema"] == "cayu.final_git_receipt.v1"
    assert receipt["workspace_revision"] == evidence["workspace_revision"]
    assert receipt["workload_workspace_id"] == "brokered-sandbox:coding"

    class Subclass(BrokeredSandboxCodingBinding):
        pass

    assert _receipt(result, bound, snapshot, binding=Subclass()) is None
    # The published source is what the receipt's revision names.
    assert (source / "calc.py").read_bytes() == b"def add(a, b):\n    return a + b\n"
    assert (source / "notes.txt").read_bytes() == b"fixed\n"
    assert broker.live() == []


def test_a_file_larger_than_one_command_output_is_still_proved(tmp_path: Path) -> None:
    source = _project(tmp_path)
    # More than a broker returns from one command, so it can't be read back whole.
    fixture = bytes(range(256)) * (2 * MAX_COMMAND_OUTPUT_BYTES // 256)
    (source / "fixture.bin").write_bytes(fixture)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        authority = await _authority(source)
        result = await _product_factory(broker, source).create(_product_request(authority))
        bound = await _bind(result)
        observed = await observe_deterministic_workspace(
            bound.workspace,
            observer="cayu-coding-product-source",
            limits=authority.observation_limits,
        )
        await bound.workspace.create_bytes("notes.txt", b"fixed\n")
        snapshot = await result.environment.binding.finalize(bound, outcome="completed")
        return authority, observed, snapshot

    authority, observed, snapshot = asyncio.run(scenario())

    # The sandbox hashes its files itself: the same revision the host observed.
    assert observed.revision == authority.baseline_revision
    assert snapshot is not None
    evidence = snapshot.metadata["final_git_evidence"]
    assert [change["path"] for change in evidence["status"]["structured"]["changes"]] == [
        "notes.txt"
    ]
    assert evidence["diff"]["structured"]["truncated"] is False
    assert (source / "fixture.bin").read_bytes() == fixture


def test_a_session_without_product_authority_captures_nothing(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        result = await _product_factory(broker, source).create(_request())
        bound = await _bind(result)
        await bound.workspace.create_bytes("notes.txt", b"fixed\n")
        snapshot = await result.environment.binding.finalize(bound, outcome="completed")
        return result, bound, snapshot

    result, bound, snapshot = asyncio.run(scenario())

    assert snapshot is not None and "final_git_evidence" not in snapshot.metadata
    assert _receipt(result, bound, snapshot) is None


def test_a_source_changed_after_admission_fails_the_bind(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        authority = await _authority(source)
        (source / "calc.py").write_bytes(b"def add(a, b):\n    return 0\n")
        result = await _product_factory(broker, source).create(_product_request(authority))
        try:
            with pytest.raises(RuntimeError, match="conflicts with the admitted source revision"):
                await _bind(result)
        finally:
            await result.release(None)

    asyncio.run(scenario())
    assert broker.live() == []


def test_git_state_changed_behind_the_tools_fails_finalization(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        result = await _product_factory(broker, source).create(
            _product_request(await _authority(source))
        )
        bound = await _bind(result)
        await bound.workspace.create_bytes("notes.txt", b"fixed\n")
        # A workload that commits its change would leave an empty final diff.
        committed = await bound.runner.exec(
            ExecCommand.bash(
                "git add --all && git -c user.name=x -c user.email=x@example.test "
                "commit --quiet --message hidden"
            )
        )
        assert committed.exit_code == 0, committed.stderr
        try:
            with pytest.raises(RuntimeError, match="ephemeral Git authority changed"):
                await result.environment.binding.finalize(bound, outcome="completed")
        finally:
            # A failed finalize keeps the bind for a retry; this test has none.
            result.environment.binding.abandon(bound)
            await result.release(None)

    asyncio.run(scenario())
    assert not (source / "notes.txt").exists()
    assert broker.live() == []


def test_a_new_git_ignored_path_blocks_publication(tmp_path: Path) -> None:
    source = _project(tmp_path)
    (source / ".gitignore").write_bytes(b"*.log\n")
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        result = await _product_factory(broker, source).create(
            _product_request(await _authority(source))
        )
        bound = await _bind(result)
        await bound.workspace.create_bytes("debug.log", b"hidden from git\n")
        try:
            with pytest.raises(RuntimeError, match="Git would omit a source path"):
                await result.environment.binding._copy_back_while_bound(bound)
            with pytest.raises(RuntimeError, match="Git would omit a source path"):
                await result.environment.binding.finalize(bound, outcome="completed")
        finally:
            # A failed finalize keeps the bind for a retry; this test has none.
            result.environment.binding.abandon(bound)
            await result.release(None)

    asyncio.run(scenario())
    assert not (source / "debug.log").exists()


def test_product_authority_needs_the_baseline_and_this_factorys_source(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        authority = await _authority(source)
        with pytest.raises(RuntimeError, match="needs the sandbox Git baseline"):
            await _product_factory(broker, source, git_baseline=False).create(
                _product_request(authority)
            )
        with pytest.raises(RuntimeError, match="can't be combined with workspace_setup_commands"):
            await _product_factory(broker, source, workspace_setup_commands=("true",)).create(
                _product_request(authority)
            )
        other = authority.model_copy(update={"source_workspace_id": "another"})
        with pytest.raises(RuntimeError, match="names another source workspace"):
            await _product_factory(broker, source).create(_product_request(other))

    asyncio.run(scenario())
    # Each is refused before a sandbox is asked for.
    assert broker.sandboxes == {}
    with pytest.raises(ValueError, match="requires the sandbox Git baseline"):
        BrokeredSandboxCodingBinding(
            git_baseline=False, source_copy_authority=asyncio.run(_authority(source))
        )
    with pytest.raises(ValueError, match="can't be combined with workspace_setup_commands"):
        BrokeredSandboxCodingBinding(
            workspace_setup_commands=("true",),
            source_copy_authority=asyncio.run(_authority(source)),
        )


def test_a_settled_copy_back_asks_nothing_of_a_sandbox_that_is_gone(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def settled() -> None:
        raise CopyBackSettled("settled")

    async def scenario():
        authority = await _authority(source)
        result = await _product_factory(broker, source).create(_product_request(authority))
        bound = await _bind(result)
        binding, runner = result.environment.binding, result.environment.runner
        await bound.workspace.write_bytes("calc.py", b"older\n")
        (source / "calc.py").write_bytes(b"newer\n")
        await runner._client.destroy(runner.sandbox_id)
        with pytest.raises(RuntimeError, match="no longer ready"):
            await binding.finalize(bound, outcome="completed")
        token = copy_back_guard.set(CopyBackGuard(settled))
        try:
            assert await binding.finalize(bound, outcome="completed") is None
        finally:
            copy_back_guard.reset(token)
        assert runner.is_closed
        assert binding.abandon(bound) is True
        assert not binding._states and not binding._product_authorities

    asyncio.run(scenario())
    assert (source / "calc.py").read_bytes() == b"newer\n"
    assert broker.live() == []
