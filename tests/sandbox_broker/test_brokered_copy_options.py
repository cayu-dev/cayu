"""The workspace binding's copy options, as the brokered coding factory takes them."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
from tests.environments.test_coding_backend_conformance import _git
from tests.sandbox_broker.test_brokered_coding_product_evidence import (
    _authority,
    _product_factory,
    _product_request,
)
from tests.sandbox_broker.test_brokered_sandbox import _bind, _factory, _request
from tests.sandbox_broker.test_brokered_toolchain import _profile

from cayu.environments import EnvironmentFactoryReleaseAction, inspect_coding_repository
from cayu.environments._dependency_install import admitted_dependency_paths
from cayu.environments.bindings import SyncBindingSourceConflictError
from cayu.sandbox_broker import BrokeredSandboxReuse
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker

_OPTIONS: list[dict[str, Any]] = [
    {"pattern": "docs/**"},
    {"copy_back_pattern": "docs/**"},
    {"delete_missing": False},
    {"source_conflict_policy": "overwrite"},
    {"source_conflict_policy": "writes_win"},
    {"copy_back_scope": "all"},
]


def _project(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "docs").mkdir(parents=True)
    for name in ("edited", "removed", "untouched"):
        (source / f"{name}.txt").write_text("given\n")
    (source / "docs" / "guide.md").write_text("given\n")
    return source


def _session(broker: FakeBroker, source: Path, work, meanwhile=None, **options):
    """One session on the factory: ``work`` in its sandbox, ``meanwhile`` on the source."""

    async def scenario():
        result = await _factory(broker, source, egress="none", **options).create(_request())
        bound = await _bind(result)
        try:
            await work(bound.workspace)
            if meanwhile is not None:
                meanwhile()
            return await result.environment.binding.finalize(bound, outcome="completed")
        except BaseException:
            result.environment.binding.abandon(bound)
            await result.release(EnvironmentFactoryReleaseAction.DISCARD)
            raise

    return asyncio.run(scenario())


async def _edit_and_remove(workspace) -> None:
    await workspace.write_bytes("edited.txt", b"session\n")
    await workspace.delete("removed.txt")


@pytest.mark.parametrize("changed", ["edited", "removed", "untouched"])
def test_by_default_any_source_change_fails_the_copy_back(tmp_path: Path, changed: str) -> None:
    source = _project(tmp_path)

    with pytest.raises(SyncBindingSourceConflictError, match=changed):
        _session(
            FakeBroker(tmp_path / "cloud"),
            source,
            _edit_and_remove,
            lambda: (source / f"{changed}.txt").write_text("elsewhere\n"),
        )

    assert (source / "removed.txt").exists()
    assert (source / "edited.txt").read_text() != "session\n"


def test_overwrite_publishes_the_sessions_changes_over_the_sources(tmp_path: Path) -> None:
    source = _project(tmp_path)

    def meanwhile() -> None:
        for name in ("edited", "removed", "untouched"):
            (source / f"{name}.txt").write_text("elsewhere\n")

    snapshot = _session(
        FakeBroker(tmp_path / "cloud"),
        source,
        _edit_and_remove,
        meanwhile,
        source_conflict_policy="overwrite",
    )

    assert snapshot.metadata["source_conflict_policy"] == "overwrite"
    assert (source / "edited.txt").read_text() == "session\n"
    # Deleted although the source's copy is no longer the one the session was given.
    assert not (source / "removed.txt").exists()
    assert (source / "untouched.txt").read_text() == "elsewhere\n"


def test_scope_all_publishes_every_file(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    snapshot = _session(
        broker,
        source,
        _edit_and_remove,
        lambda: (source / "untouched.txt").write_text("elsewhere\n"),
        source_conflict_policy="overwrite",
        copy_back_scope="all",
    )

    assert snapshot.metadata["copy_back_scope"] == "all"
    assert snapshot.metadata["copied_files"] == 3
    assert (source / "untouched.txt").read_text() == "given\n"


def test_a_sandbox_that_cant_be_measured_copies_everything_back(tmp_path: Path) -> None:
    source = _project(tmp_path)

    async def work(workspace) -> None:
        async def failing(**limits):
            raise RuntimeError("injected measurement failure")

        workspace.capture_content_manifest = failing

    snapshot = _session(
        FakeBroker(tmp_path / "cloud"),
        source,
        work,
        lambda: (source / "untouched.txt").write_text("elsewhere\n"),
        source_conflict_policy="overwrite",
    )

    assert snapshot.metadata["copy_back_scope"] == "all"
    assert (source / "untouched.txt").read_text() == "given\n"


def test_without_delete_missing_the_source_keeps_a_removed_file(tmp_path: Path) -> None:
    source = _project(tmp_path)

    snapshot = _session(
        FakeBroker(tmp_path / "cloud"), source, _edit_and_remove, delete_missing=False
    )

    assert snapshot.metadata["deleted_files"] == 0
    assert (source / "edited.txt").read_text() == "session\n"
    assert (source / "removed.txt").read_text() == "given\n"


def test_a_pattern_limits_what_goes_in_and_what_comes_back(tmp_path: Path) -> None:
    source = _project(tmp_path)
    given: list[str] = []

    async def work(workspace) -> None:
        given.extend((await workspace.list()).paths)
        await workspace.write_bytes("docs/guide.md", b"session\n")
        await workspace.create_bytes("docs/new.md", b"session\n")
        await workspace.create_bytes("outside.txt", b"session\n")

    # A change outside the pattern is no conflict either.
    _session(
        FakeBroker(tmp_path / "cloud"),
        source,
        work,
        lambda: (source / "edited.txt").write_text("elsewhere\n"),
        pattern="docs/**",
    )

    assert given == ["docs/guide.md"]
    assert (source / "docs" / "guide.md").read_text() == "session\n"
    assert (source / "docs" / "new.md").read_text() == "session\n"
    assert not (source / "outside.txt").exists()
    assert (source / "edited.txt").read_text() == "elsewhere\n"
    assert (source / "removed.txt").read_text() == "given\n"


def test_writes_win_publishes_writes_and_keeps_someone_elses(tmp_path: Path) -> None:
    source = _project(tmp_path)

    def meanwhile() -> None:
        for name in ("edited", "removed", "untouched"):
            (source / f"{name}.txt").write_text("elsewhere\n")

    snapshot = _session(
        FakeBroker(tmp_path / "cloud"),
        source,
        _edit_and_remove,
        meanwhile,
        source_conflict_policy="writes_win",
    )

    assert snapshot.metadata["kept_files"] == 1
    assert snapshot.metadata["kept_paths"] == ["removed.txt"]
    assert (source / "edited.txt").read_text() == "session\n"
    assert (source / "removed.txt").read_text() == "elsewhere\n"
    assert (source / "untouched.txt").read_text() == "elsewhere\n"


def test_a_copy_back_pattern_limits_only_what_comes_back(tmp_path: Path) -> None:
    source = _project(tmp_path)

    async def work(workspace) -> None:
        await _edit_and_remove(workspace)
        await workspace.write_bytes("docs/guide.md", b"session\n")

    _session(FakeBroker(tmp_path / "cloud"), source, work, copy_back_pattern="docs/**")

    assert (source / "docs" / "guide.md").read_text() == "session\n"
    assert (source / "edited.txt").read_text() == "given\n"
    assert (source / "removed.txt").read_text() == "given\n"


@pytest.mark.parametrize("policy", ["overwrite", "writes_win"])
def test_a_reused_sandbox_starts_from_the_source(tmp_path: Path, policy: str) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario() -> list[str]:
        factory = _factory(
            broker,
            source,
            egress="none",
            reuse=BrokeredSandboxReuse(),
            source_conflict_policy=policy,
        )
        first = await factory.create(_request("first"))
        bound = await _bind(first)
        await _edit_and_remove(bound.workspace)
        await first.environment.binding.finalize(bound, outcome="completed")
        (source / "edited.txt").write_text("elsewhere\n")
        second = await factory.create(_request("second"))
        bound = await _bind(second)
        content = (await bound.workspace.read_bytes("edited.txt")).content
        paths = (await bound.workspace.list()).paths
        await second.environment.binding.finalize(bound, outcome="completed")
        await factory.close_idle_resources()
        assert content == b"elsewhere\n"
        return list(paths)

    assert asyncio.run(scenario()) == ["docs/guide.md", "edited.txt", "untouched.txt"]
    assert len(broker.sandboxes) == 1


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"sync_back": "sometimes"}, ValueError, "sync_back"),
        ({"source_conflict_policy": "newest"}, ValueError, "source_conflict_policy"),
        ({"copy_back_scope": "some"}, ValueError, "copy_back_scope"),
        ({"delete_missing": 1}, TypeError, "delete_missing"),
        ({"pattern": " "}, ValueError, "pattern"),
        ({"pattern": "../other/**"}, ValueError, "inside the workspace"),
        ({"pattern": "[z-a]*"}, re.error, "bad character range"),
        ({"copy_back_pattern": "[z-a]*"}, re.error, "bad character range"),
        (
            {"source_conflict_policy": "writes_win", "copy_back_scope": "all"},
            ValueError,
            "copy_back_scope='changed'",
        ),
    ],
)
def test_an_invalid_option_is_refused_when_the_factory_is_built(
    tmp_path: Path, options: dict[str, Any], error: type[Exception], message: str
) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    with pytest.raises(error, match=message):
        _factory(broker, _project(tmp_path), **options)


def test_a_pattern_must_match_the_toolchains_dependency_inputs(tmp_path: Path) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    profile = _profile()
    assert [item.path for item in profile.dependency_inputs] == ["uv.lock"]

    with pytest.raises(ValueError, match="dependency input"):
        _factory(broker, source, egress="none", toolchain_profile=profile, pattern="docs/**")
    _factory(broker, source, egress="none", toolchain_profile=profile, pattern="*.lock")


def _npm(clone: Path) -> tuple[str, ...]:
    for name, content in {
        "package.json": {"scripts": {"lint": "x"}, "dependencies": {"react": "19"}},
        "package-lock.json": {"dependencies": {"react": "19"}},
        "packages/a/package.json": {"scripts": {"test": "x"}},
    }.items():
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        (clone / name).write_text(json.dumps(content))
    (clone / ".npmrc").write_text("fund=false\n")
    return (".npmrc", "package-lock.json", "package.json", "packages/a/package.json")


def _uv(clone: Path) -> tuple[str, ...]:
    (clone / "pyproject.toml").write_text('[project]\nname = "demo"\ndependencies = []\n')
    (clone / "uv.lock").write_text('[[package]]\nname = "demo"\n')
    return ("pyproject.toml", "uv.lock")


@pytest.mark.parametrize(
    ("write", "too_narrow"),
    [
        # Without the workspace member, without .npmrc, and without the locks.
        (_npm, ("*", "**/*.json", "**/[!p]*")),
        (_uv, ("*.lock", "*.toml")),
    ],
)
def test_a_pattern_must_match_every_file_an_install_is_checked_against(
    tmp_path: Path, write, too_narrow: tuple[str, ...]
) -> None:
    clone = _project(tmp_path)
    needed = write(clone)
    _git(clone, "init", "--quiet", "--initial-branch=main")
    _git(clone, "add", "--all")
    _git(clone, "commit", "--quiet", "--message", "baseline")
    profile = inspect_coding_repository(clone).toolchain_profile
    broker = FakeBroker(tmp_path / "cloud")
    options = {
        "egress": "allowlist",
        "egress_hosts": profile.registry_hosts,
        "toolchain_profile": profile,
    }

    assert admitted_dependency_paths(profile) == set(needed)
    _factory(broker, clone, pattern="**/*", **options)
    for pattern in too_narrow:
        with pytest.raises(ValueError, match="dependency input"):
            _factory(broker, clone, pattern=pattern, **options)


@pytest.mark.parametrize("options", _OPTIONS, ids=lambda options: next(iter(options)))
def test_only_another_value_than_the_default_changes_the_identity(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")
    plain = _factory(broker, source)
    spelled_out = _factory(
        broker,
        source,
        pattern="**/*",
        copy_back_pattern=None,
        delete_missing=True,
        source_conflict_policy="require_revision",
        copy_back_scope="changed",
    )
    asked = _factory(broker, source, **options)

    assert spelled_out.execution_profile_identity == plain.execution_profile_identity
    assert asked.execution_profile_identity != plain.execution_profile_identity
    # What a session copies doesn't change which kept sandbox fits it.
    assert asked._sandbox_fingerprint == plain._sandbox_fingerprint
    copy = asked.with_source_workspace(asked.source_workspace)
    assert copy is not None
    assert copy.execution_profile_identity == asked.execution_profile_identity


@pytest.mark.parametrize(
    "options", [*_OPTIONS, {"sync_back": "never"}], ids=lambda options: next(iter(options))
)
def test_a_product_run_needs_a_checked_copy_of_the_whole_source(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    source = _project(tmp_path)
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario() -> None:
        request = _product_request(await _authority(source))
        factory = _product_factory(broker, source, **options)
        if "copy_back_scope" in options:
            result = await factory.create(request)
            await result.release(EnvironmentFactoryReleaseAction.DISCARD)
            return
        with pytest.raises(RuntimeError, match=f"this factory sets {next(iter(options))}"):
            await factory.create(request)

    asyncio.run(scenario())
    # Refused before a sandbox is asked for.
    assert len(broker.sandboxes) == ("copy_back_scope" in options)
