"""One coding scenario gives the same tool results on Docker and on a Cloud-brokered sandbox.

The brokered run uses the fake broker and always runs. The Docker run builds a
small image and runs only with ``CAYU_RUN_DOCKER_TOOLCHAIN_LIVE=1``. Both must
produce ``_EXPECTED``; backend evidence (fingerprints, image identity, timing)
is left out of the comparison and stays backend-specific.

The coding product runs on both the same way: one scripted change reaches
``patch_ready_for_delivery`` with the same checks, Git evidence and published
source, under each backend's own execution kind and warning.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import pytest

import cayu.coding_products as coding_products
from cayu import AgentSpec, CayuApp, Message, RunRequest, ToolContext
from cayu.artifacts import LocalArtifactStore
from cayu.coding_products import (
    CodingGitBaselineAuthority,
    CodingProductArtifactRepository,
    CodingProductCandidate,
    CodingProductPublication,
    CodingProductRequest,
    CodingProductRunner,
    CodingProductState,
    CodingRuntimeAuthority,
    CodingSettlementPolicy,
    admit_or_recover_coding_product_request,
    register_coding_product_contract,
)
from cayu.environments import (
    DOCKER_CODING_BACKEND,
    CodingAdmissionProbe,
    CodingBackend,
    CodingCommandAuthority,
    CodingDependencyInput,
    CodingToolchainProfile,
    DockerCodingBackendOptions,
    DockerCodingEnvironmentFactory,
    EnvironmentFactory,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    register_coding_environment,
    select_coding_backend,
)
from cayu.messages import ToolResultPart
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runners import DockerImageIdentity
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sandbox_broker import (
    BrokeredCodingBackendOptions,
    BrokeredSandboxCodingEnvironmentFactory,
)
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore
from cayu.testing.sandbox_broker import API_URL, APPLICATION, TOKEN
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.tools import (
    DeleteFileTool,
    EditFileTool,
    ExactNamedCheckCommandPolicy,
    GitChangesTool,
    ReadFileTool,
    RunCheckTool,
    RunCommandTool,
    Tool,
    ToolResult,
    UserInputTool,
    WriteFileTool,
    named_checks_from_toolchain,
)
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor
from cayu.workspaces import LocalWorkspace

_LIVE_ENVIRONMENT = "CAYU_RUN_DOCKER_TOOLCHAIN_LIVE"
_PYTHON_BASE = (
    "python:3.12-slim@sha256:7a8b475003c4fe15a2cd4e55e5cfc2f3560bdc9333d624f24cdd6d4340fd7a17"
)
_LOCK = b"locked\n"
_CONTEXT = "sha256:" + "c" * 64
_TOOLS = {
    "check": "#!/bin/sh\nif grep -q 'VALUE = 2' calc.py; then echo pass; else echo fail; exit 1; fi\n",
    "show": "#!/bin/sh\ncat calc.py\n",
    "version": "#!/bin/sh\necho 'conformance 1'\n",
}


def _profile(check_output_bytes: int = 4096) -> CodingToolchainProfile:
    return CodingToolchainProfile(
        profile_id="conformance",
        revision="1",
        read_only_support_paths=("/opt/tools",),
        command_authorities=(
            CodingCommandAuthority(
                selector="check",
                revision="1",
                description="Check that calc.py holds the fixed value.",
                exposure="named_check",
                executable="/opt/tools/bin/check",
                max_arguments=0,
                timeout_seconds=20,
                max_output_bytes=check_output_bytes,
            ),
            CodingCommandAuthority(
                selector="show",
                revision="1",
                description="Print calc.py.",
                exposure="structured_command",
                executable="/opt/tools/bin/show",
                max_arguments=0,
                timeout_seconds=20,
                max_output_bytes=4096,
            ),
            CodingCommandAuthority(
                selector="version",
                revision="1",
                description="Print the toolchain version.",
                exposure="structured_command",
                executable="/opt/tools/bin/version",
                max_arguments=0,
                timeout_seconds=20,
                max_output_bytes=4096,
            ),
        ),
        dependency_inputs=(
            CodingDependencyInput(
                path="uv.lock", content_sha256="sha256:" + hashlib.sha256(_LOCK).hexdigest()
            ),
        ),
        trusted_build_context_sha256=_CONTEXT,
        admission_probes=(
            CodingAdmissionProbe(
                probe_id="version",
                argv=("/opt/tools/bin/version",),
                stdout_sha256="sha256:" + hashlib.sha256(b"conformance 1\n").hexdigest(),
                timeout_seconds=20,
                max_output_bytes=4096,
            ),
        ),
    )


def _tools(root: Path) -> Path:
    """The toolchain as a directory: the brokered guest's /opt/tools, or the image's."""

    tools = root / "opt-tools"
    (tools / "bin").mkdir(parents=True)
    for name, script in _TOOLS.items():
        (tools / "bin" / name).write_text(script, encoding="utf-8")
        (tools / "bin" / name).chmod(0o755)
    return tools


def _source(tmp_path: Path) -> LocalWorkspace:
    source = tmp_path / "source"
    source.mkdir()
    (source / "uv.lock").write_bytes(_LOCK)
    (source / "calc.py").write_text("VALUE = 1\n", encoding="utf-8")
    return LocalWorkspace(source, workspace_id="project", excluded_directory_names=(".git",))


_EXPECTED = [
    {
        "is_error": False,
        "content": "Wrote 7 bytes to notes.txt.",
        "path": "notes.txt",
        "bytes": 7,
        "mode": "create",
    },
    {
        "is_error": False,
        "content": "Check 'check' failed with exit code 1.\n\nstdout:\nfail",
        "status": "failed",
        "exit_code": 1,
        "stdout": "fail\n",
        "stderr": "",
    },
    {
        "is_error": False,
        "content": (
            "[edit_file metadata]\n"
            '{"after_revision":"sha256:'
            '3da6c4b355804b265ecef19dfe5945fe2790a8cc38dc9d0547fb1634c94cbbe7"}\n'
            "[/edit_file metadata]\n"
            "Edited calc.py: 1 edit(s), 1 replacement(s), 10 -> 10 bytes.\n\n"
            "--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"
        ),
        "path": "calc.py",
    },
    {
        "is_error": False,
        "content": "Check 'check' passed.\n\nstdout:\npass",
        "status": "passed",
        "exit_code": 0,
        "stdout": "pass\n",
        "stderr": "",
    },
    {
        "is_error": False,
        "content": "Command selector 'show' succeeded.\n\nstdout:\nVALUE = 2",
        "status": "succeeded",
        "exit_code": 0,
        "stdout": "VALUE = 2\n",
        "stderr": "",
    },
]

# Structured fields that describe what happened rather than where it ran.
_COMPARED_FIELDS = ("status", "exit_code", "stdout", "stderr", "path", "bytes", "mode", "error")


def _comparable(result: ToolResult) -> dict[str, Any]:
    structured = result.structured or {}
    return {
        "is_error": result.is_error,
        "content": result.content.split("\nRevision: ")[0],
        **{name: structured[name] for name in _COMPARED_FIELDS if name in structured},
    }


async def _scenario(
    factory: EnvironmentFactory, profile: CodingToolchainProfile
) -> list[dict[str, Any]]:
    created = await factory.create(
        EnvironmentFactoryRequest(
            session_id="conformance", agent_name="coder", environment_name="coding"
        )
    )
    runner = created.environment.runner
    binding = created.environment.binding
    assert runner is not None and binding is not None
    try:
        bound = await binding.bind(
            created.environment.workspace,
            runner,
            session_id="conformance",
            agent_name="coder",
            environment_name="coding",
        )
        assert bound.workspace is not None
        ctx = ToolContext(
            session_id="conformance",
            agent_name="coder",
            environment_name="coding",
            workspace_id=bound.workspace.id,
            workspace=bound.workspace,
            runner=runner,
        )
        checks = named_checks_from_toolchain(profile)
        run_check = RunCheckTool(
            checks=checks,
            command_policy=ExactNamedCheckCommandPolicy(checks),
            toolchain_profile=profile,
        )
        run_command = RunCommandTool(toolchain_profile=profile)
        results = [
            await WriteFileTool().run(
                ctx, {"path": "notes.txt", "content": "edited\n", "mode": "create"}
            ),
            await run_check.run(ctx, {"check": "check"}),
        ]
        read = await ReadFileTool().run(ctx, {"path": "calc.py"})
        assert read.structured is not None
        results.append(
            await EditFileTool().run(
                ctx,
                {
                    "path": "calc.py",
                    "expected_revision": read.structured["revision"],
                    "edits": [{"old_text": "VALUE = 1", "new_text": "VALUE = 2"}],
                },
            )
        )
        results.append(await run_check.run(ctx, {"check": "check"}))
        results.append(await run_command.run(ctx, {"selector": "show"}))
        await binding.finalize(bound, outcome="completed")
        return [_comparable(result) for result in results]
    finally:
        if created.release is not None:
            await created.release(EnvironmentFactoryReleaseAction.DISCARD)


def test_brokered_sandbox_runs_the_conformance_scenario(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker.catalog.add("release")
    broker.guest_paths["/opt/tools"] = _tools(tmp_path)
    broker.image_identities["release"] = {
        "name": "release",
        "content_digest": "sha256:" + "d" * 64,
        "trusted_build_context_sha256": _CONTEXT,
        "platform_architecture": "arm64",
    }
    profile = _profile()
    factory = BrokeredSandboxCodingEnvironmentFactory(
        broker=broker.client(),
        source_workspace=_source(tmp_path),
        egress="none",
        image="release",
        toolchain_profile=profile,
    )

    assert asyncio.run(_scenario(factory, profile)) == _EXPECTED
    assert broker.live() == []


def _require_live_docker() -> str:
    if os.environ.get(_LIVE_ENVIRONMENT) != "1":
        pytest.skip(f"set {_LIVE_ENVIRONMENT}=1 to run the Docker half of the conformance scenario")
    docker = shutil.which("docker")
    if docker is None:
        pytest.fail("Docker CLI is required by the opted-in conformance scenario")
    return docker


@contextmanager
def _live_docker_image(tmp_path: Path) -> Iterator[tuple[str, DockerImageIdentity, str]]:
    """Build the conformance image; yields the Docker CLI, the image and its architecture."""

    docker = _require_live_docker()
    context = tmp_path / "image"
    context.mkdir()
    shutil.copytree(_tools(tmp_path), context / "opt-tools")
    (context / "Dockerfile").write_text(
        f"FROM {_PYTHON_BASE}\n"
        # Docker coding records its baseline with git inside the container.
        "RUN apt-get update && apt-get install -y --no-install-recommends git"
        " && rm -rf /var/lib/apt/lists/*\n"
        "COPY opt-tools /opt/tools\n",
        encoding="utf-8",
    )
    tag = f"cayu-conformance:{uuid4().hex}"
    try:
        built = subprocess.run(
            [docker, "build", "--tag", tag, str(context)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=300,
            check=False,
        )
        assert built.returncode == 0, built.stderr.decode(errors="replace")[-2000:]
        inspected = subprocess.run(
            [docker, "image", "inspect", "--format", "{{.Id}} {{.Architecture}}", tag],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=20,
            check=True,
        )
        digest, architecture = inspected.stdout.decode().split()
        yield docker, DockerImageIdentity(reference=tag, content_digest=digest), architecture
    finally:
        subprocess.run(
            [docker, "image", "rm", "--force", tag],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            check=False,
        )


def test_docker_runs_the_conformance_scenario(tmp_path: Path) -> None:
    with _live_docker_image(tmp_path) as (docker, image, architecture):
        profile = _profile()
        factory = DockerCodingEnvironmentFactory(
            source_workspace=_source(tmp_path),
            toolchain_profile=profile,
            image_identity=image,
            platform_architecture=cast("Literal['amd64', 'arm64']", architecture),
            docker_path=docker,
        )

        assert asyncio.run(_scenario(factory, profile)) == _EXPECTED


_PRODUCT_IDENTITY = ExecutionProfileBehaviorIdentity(
    name="conformance.coding_product", behavior_version="1", implementation_version="1"
)
_PRODUCT_DIFF = "--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"


class _ProductProvider(ModelProvider):
    """Reads calc.py, fixes it, and runs the required check."""

    name = "conformance-product"
    execution_profile_identity = _PRODUCT_IDENTITY

    def __init__(self, first: tuple[tuple[str, dict[str, Any]], ...] = ()) -> None:
        self.requests = 0
        calls: tuple[tuple[str, dict[str, Any]], ...] = (
            ("read_file", {"path": "calc.py"}),
            *first,
            (
                "edit_file",
                {
                    "path": "calc.py",
                    "expected_revision": "sha256:" + hashlib.sha256(b"VALUE = 1\n").hexdigest(),
                    "edits": [{"old_text": "VALUE = 1", "new_text": "VALUE = 2"}],
                },
            ),
            ("run_command", {"selector": "show"}),
            ("run_check", {"check": "check"}),
        )

        self._rounds = [[call] for call in calls]
        if first and first[-1][0] == "edit_file":
            # The last wrong edit and the edit that corrects it, sent together.
            self._rounds[len(first)] += self._rounds.pop(len(first) + 1)

    async def stream(self, request: ModelRequest):
        del request
        step = self.requests
        self.requests += 1
        if step < len(self._rounds):
            for index, (name, arguments) in enumerate(self._rounds[step]):
                yield ModelStreamEvent.tool_call(
                    id=f"call_{step}_{index}", name=name, arguments=arguments
                )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("calc.py holds the fixed value and the check passes.")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


_CALC_REVISION = "sha256:" + hashlib.sha256(b"VALUE = 1\n").hexdigest()
_FIX = [{"old_text": "VALUE = 1", "new_text": "VALUE = 2"}]
#: Calls a model gets wrong, each with the evidence a corrected run keeps of it.
_REFUSED_CALLS: tuple[tuple[str, dict[str, Any], str, str | None], ...] = (
    (
        "edit_file",
        {
            "path": "calc.py",
            "expected_revision": _CALC_REVISION,
            "edits": [{"old_text": "VALUE = 9", "new_text": "VALUE = 2"}],
        },
        "refused_by_tool",
        "replacement_count_mismatch",
    ),
    (
        "edit_file",
        {"path": "gone.py", "expected_revision": _CALC_REVISION, "edits": _FIX},
        "refused_by_tool",
        "not_found",
    ),
    (
        "write_file",
        {"path": "calc.py", "content": "VALUE = 2\n"},
        "refused_before_run",
        "invalid_arguments",
    ),
    (
        "write_file",
        {"path": "calc.py", "content": "VALUE = 2\n", "mode": "create"},
        "refused_by_tool",
        "already_exists",
    ),
    (
        "write_file",
        {
            "path": "calc.py",
            "content": "VALUE = 2\n",
            "mode": "overwrite",
            "expected_revision": "sha256:" + "0" * 64,
        },
        "refused_by_tool",
        "stale_content",
    ),
    (
        "write_file",
        {"path": ".npmrc", "content": "fund=false\n", "mode": "create"},
        "refused_by_tool",
        "path_excluded",
    ),
    ("run_command", {"selector": "unknown"}, "refused_by_tool", "invalid_arguments"),
    ("run_check", {"check": "unknown"}, "refused_before_run", "invalid_arguments"),
    (
        "edit_file",
        {"path": "calc.py", "expected_revision": "sha256:" + "0" * 64, "edits": _FIX},
        "refused_by_tool",
        "stale_content",
    ),
)


def _refused_then_fixed() -> _ProductProvider:
    return _ProductProvider(tuple((name, arguments) for name, arguments, _, _ in _REFUSED_CALLS))


def _assert_refusals_kept(publication: CodingProductPublication) -> None:
    assert [
        (call.tool_name, call.basis, call.reason) for call in publication.candidate.no_effect_calls
    ] == [(name, basis, reason) for name, _, basis, reason in _REFUSED_CALLS]


def _git(root: Path, *arguments: str) -> bytes:
    completed = subprocess.run(
        [
            "git",
            "-c",
            "user.name=conformance",
            "-c",
            "user.email=conformance@example.test",
            *arguments,
        ],
        cwd=root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
    )
    return completed.stdout


def _product_source(tmp_path: Path) -> LocalWorkspace:
    """A clean committed Git checkout, as product admission requires on every backend."""

    workspace = _source(tmp_path)
    root = Path(workspace.root)
    _git(root, "init", "--quiet", "--initial-branch=main")
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "--message", "baseline")
    return LocalWorkspace(
        root,
        workspace_id="project",
        excluded_directory_names=(".cayu", ".git", ".runtime"),
        excluded_path_patterns=(".npmrc",),
    )


def _git_control(root: Path) -> tuple[str, str, str]:
    return (
        _git(root, "rev-parse", "--verify", "HEAD").decode().strip(),
        "sha256:" + hashlib.sha256(_git(root, "ls-files", "--stage", "-z", "--")).hexdigest(),
        "sha256:" + hashlib.sha256(_git(root, "ls-files", "-v", "-z", "--")).hexdigest(),
    )


async def _run_product(
    backend: CodingBackend,
    source: LocalWorkspace,
    artifacts: Path,
    *,
    image_authority: dict[str, Any],
    provider: Any = None,
    required_checks: tuple[str, ...] = ("check",),
    extra_tools: tuple[Tool, ...] = (),
    secret_redactor: SecretRedactor | None = None,
) -> tuple[CodingProductPublication, CodingProductPublication, bytes]:
    """Run one product task on ``backend``, then ask for it again: the second is a recovery."""

    profile = backend.toolchain_profile
    root = Path(source.root)
    artifact_store = LocalArtifactStore(artifacts, store_id="conformance-artifacts")
    provider = _ProductProvider() if provider is None else provider
    app = CayuApp(
        enable_logging=False,
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        secret_redactor=secret_redactor,
    )
    app.register_provider(provider, default=True)
    register_coding_environment(
        app,
        name="coding",
        backend=backend,
        source_workspace=source,
        artifact_store=artifact_store,
        default=True,
        execution_profile_identity=_PRODUCT_IDENTITY,
    )
    checks = named_checks_from_toolchain(profile)
    app.register_agent(
        AgentSpec(name="coder", model="scripted-model"),
        tools=[
            ReadFileTool(),
            EditFileTool(),
            WriteFileTool(),
            DeleteFileTool(),
            GitChangesTool(),
            RunCheckTool(
                checks=checks,
                command_policy=ExactNamedCheckCommandPolicy(checks),
                toolchain_profile=profile,
            ),
            RunCommandTool(toolchain_profile=profile),
            *extra_tools,
        ],
        execution_requirements=backend.execution_requirements(),
    )
    run_request = RunRequest(
        agent_name="coder",
        messages=[Message.text("user", "Make calc.py hold the fixed value.")],
        session_id="conformance-product-session",
        environment_name="coding",
    )
    head, staged, flags = _git_control(root)
    baseline = CodingGitBaselineAuthority(
        head_revision=head,
        staged_entries_sha256=staged,
        tracked_flags_sha256=flags,
        status_sha256="sha256:" + hashlib.sha256(b"").hexdigest(),
        diff_sha256="sha256:" + hashlib.sha256(b"\0").hexdigest(),
    )
    execution_profile = await app.inspect_run_execution_profile(run_request)
    repository = CodingProductArtifactRepository(artifact_store)
    request = await admit_or_recover_coding_product_request(
        repository=repository,
        product_run_id="conformance-product",
        session_id=run_request.session_id or "",
        agent_name="coder",
        task_id="conformance-product-task",
        messages=run_request.messages,
        source_workspace=source,
        source_origin_id="conformance-origin",
        source_destination_id="conformance-destination",
        source_git_baseline=baseline,
        runtime=CodingRuntimeAuthority(
            toolchain_profile_id=profile.profile_id,
            toolchain_profile_revision=profile.revision,
            toolchain_profile_fingerprint=profile.fingerprint,
            dependency_identity=profile.dependency_identity,
            execution_profile_fingerprint=execution_profile,
            tool_manifest_fingerprint=execution_profile,
            tool_policy_fingerprint=execution_profile,
            approval_policy_fingerprint=execution_profile,
            redaction_profile_fingerprint=execution_profile,
            **cast("dict[str, Any]", image_authority),
        ),
        settlement=CodingSettlementPolicy(required_checks=required_checks, reviewer_required=False),
    )
    await register_coding_product_contract(app, request, repository)

    async def git_control_unchanged(expected: CodingGitBaselineAuthority) -> None:
        assert _git_control(root) == (
            expected.head_revision,
            expected.staged_entries_sha256,
            expected.tracked_flags_sha256,
        )

    runner = CodingProductRunner(
        app,
        source_workspace=source,
        repository=repository,
        source_git_authority_validator=git_control_unchanged,
    )
    try:
        publication = await runner.run(request, run_request)
        dispatched = provider.requests
        recovered = await runner.run(request, run_request)
        assert provider.requests == dispatched
        assert await app.drain_environment_cleanups() is True
        git = publication.candidate.git
        # Empty when the run retained no diff; the state assertion then says why.
        diff = b"" if git is None else (await artifact_store.read_bytes(git.artifact.artifact_id))
        return publication, recovered, diff if isinstance(diff, bytes) else diff.content
    finally:
        await app.aclose()


def _assert_patch_ready(
    published: tuple[CodingProductPublication, CodingProductPublication, bytes], source: Path
) -> CodingProductPublication:
    publication, recovered, diff = published
    candidate = publication.candidate
    assert candidate.state is CodingProductState.PATCH_READY_FOR_DELIVERY, (
        candidate.model_dump_json(indent=2)
    )
    assert recovered == publication
    assert [(check.check, check.settled_pass) for check in candidate.checks] == [("check", True)]
    assert [command.settled for command in candidate.commands] == [True]
    assert [(mutation.tool_name, mutation.settled) for mutation in candidate.mutations] == [
        ("edit_file", True)
    ]
    assert candidate.git_status is not None and candidate.git_summary is not None
    assert [
        (entry.path, entry.index, entry.worktree) for entry in candidate.git_status.entries
    ] == [("calc.py", " ", "M")]
    assert _PRODUCT_DIFF.encode() in diff
    assert candidate.publication.outcome == "copied"
    assert candidate.publication.settled
    assert candidate.external_delivery_performed is False
    assert (source / "calc.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    return publication


def _run_brokered_product(
    tmp_path: Path, *, check: str | None = None, check_output_bytes: int = 4096, **options: Any
) -> tuple[tuple[CodingProductPublication, CodingProductPublication, bytes], Path]:
    broker = FakeBroker(tmp_path / "cloud")
    broker.catalog.add("release")
    tools = _tools(tmp_path)
    if check is not None:
        (tools / "bin" / "check").write_text(check, encoding="utf-8")
    broker.guest_paths["/opt/tools"] = tools
    broker.image_identities["release"] = {
        "name": "release",
        "content_digest": "sha256:" + "d" * 64,
        "trusted_build_context_sha256": _CONTEXT,
        "platform_architecture": "arm64",
    }
    source = _product_source(tmp_path)
    backend = select_coding_backend(
        toolchain_profile=_profile(check_output_bytes),
        options={
            "cayu-cloud": BrokeredCodingBackendOptions(broker=broker.client(), image="release")
        },
        environ={
            "CAYU_CLOUD_API_URL": API_URL,
            "CAYU_CLOUD_APPLICATION_ID": APPLICATION,
            "CAYU_CLOUD_SANDBOX_TOKEN": TOKEN,
        },
    )
    published = asyncio.run(
        _run_product(
            backend,
            source,
            tmp_path / "artifacts",
            image_authority={
                "execution_kind": "trusted_repository_brokered_sandbox",
                "sandbox_trusted_build_context_sha256": _CONTEXT,
            },
            **options,
        )
    )
    assert broker.live() == []
    return published, Path(source.root)


def test_brokered_sandbox_runs_the_product_to_patch_ready(tmp_path: Path) -> None:
    published, root = _run_brokered_product(tmp_path)

    candidate = _assert_patch_ready(published, root).candidate
    assert candidate.runtime.execution_kind == "trusted_repository_brokered_sandbox"
    assert candidate.runtime.image_fingerprint is None
    assert candidate.publication.sync_back == "on_success"
    assert "reported by the sandbox broker" in candidate.warnings[0]
    assert "no_effect_calls" not in candidate.model_dump()


def test_brokered_sandbox_delivers_after_corrected_refused_calls(tmp_path: Path) -> None:
    published, root = _run_brokered_product(tmp_path, provider=_refused_then_fixed())

    _assert_refusals_kept(_assert_patch_ready(published, root))


#: More than a model preview keeps (16,000 bytes), with what matters printed last.
_LONG_CHECK = """#!/bin/sh
echo 'collected 3000 items with secret-token-value'
i=0
while [ $i -lt 1500 ]; do echo "tests/test_$i.py ........ é"; i=$((i + 1)); done
echo '{last}'
exit {code}
"""


class _RecordingProvider(_ProductProvider):
    """Keeps the result of each check as the model reads it."""

    def __init__(self) -> None:
        super().__init__()
        self.check_results: list[str] = []

    async def stream(self, request: ModelRequest):
        self.check_results = [
            part.content
            for message in request.messages
            for part in message.content
            if isinstance(part, ToolResultPart) and part.tool_name == "run_check"
        ]
        async for event in super().stream(request):
            yield event


@pytest.mark.parametrize(
    ("last", "code", "state"),
    [
        ("3000 passed in 9.99s", 0, CodingProductState.PATCH_READY_FOR_DELIVERY),
        ("FAILED tests/test_7.py::test_it", 1, CodingProductState.CHECKS_FAILED),
    ],
    ids=["passing", "failing"],
)
def test_brokered_sandbox_keeps_a_long_check_output_whole(
    tmp_path: Path, last: str, code: int, state: CodingProductState
) -> None:
    provider = _RecordingProvider()
    published, root = _run_brokered_product(
        tmp_path,
        check=_LONG_CHECK.format(last=last, code=code),
        check_output_bytes=200_000,
        provider=provider,
        secret_redactor=SecretRedactor(["secret-token-value"]),
    )

    publication, recovered, _ = published
    candidate = publication.candidate
    assert candidate.state is state, candidate.model_dump_json(indent=2)
    assert recovered == publication
    if code == 0:
        _assert_patch_ready(published, root)
    (check,) = candidate.checks
    assert (check.exit_code, check.settled_pass) == (code, code == 0)
    assert check.stdout_projection_truncated and not check.stdout_runner_truncated
    assert check.output_artifact_status == "stored" and check.output_artifact is not None
    stored = asyncio.run(
        LocalArtifactStore(tmp_path / "artifacts", store_id="conformance-artifacts").read_bytes(
            check.output_artifact.artifact_id
        )
    )
    # As on every backend, a registered secret never reaches the store.
    first = f"collected 3000 items with {REDACTED_SECRET}"
    lines = [f"tests/test_{i}.py ........ é" for i in range(1500)]
    assert json.loads(stored.content)["stdout"] == "\n".join([first, *lines, last, ""])
    # The model reads both ends of it, within the limit.
    (seen,) = provider.check_results
    assert first in seen and last in seen
    assert len(seen.encode()) < 17_000


def test_a_question_to_the_user_ends_as_human_input_required(tmp_path: Path) -> None:
    published, _ = _run_brokered_product(
        tmp_path,
        provider=_ProductProvider((("ask_user", {"question": "Which value?"}),)),
        extra_tools=(UserInputTool(),),
    )

    publication, recovered, _ = published
    assert publication.candidate.state is CodingProductState.HUMAN_INPUT_REQUIRED
    assert recovered == publication


def test_a_result_selected_under_the_original_call_rule_is_recovered_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker of an earlier release stopped between selecting its result and publishing it."""

    run = CodingProductRunner.run
    compile_candidate = coding_products._compile_candidate
    selected: list[CodingProductCandidate] = []

    async def compile_as_before(*args: Any, **kwargs: Any) -> CodingProductCandidate:
        return await compile_candidate(*args, **{**kwargs, "original_call_rule": True})

    async def lose_publication(self: Any, candidate: CodingProductCandidate) -> None:
        selected.append(candidate)
        raise RuntimeError("publication process lost")

    async def run_and_recover(
        self: CodingProductRunner, request: CodingProductRequest, run_request: RunRequest
    ) -> CodingProductPublication:
        if selected:
            return await run(self, request, run_request)
        with monkeypatch.context() as earlier_release:
            earlier_release.setattr(coding_products, "_compile_candidate", compile_as_before)
            earlier_release.setattr(
                CodingProductArtifactRepository, "publish_candidate", lose_publication
            )
            with pytest.raises(RuntimeError, match="publication process lost"):
                await run(self, request, run_request)
        return await self.recover_settled_execution(request)

    monkeypatch.setattr(CodingProductRunner, "run", run_and_recover)
    published, _ = _run_brokered_product(tmp_path, provider=_refused_then_fixed())

    publication, recovered, _ = published
    assert publication.candidate == selected[0]
    assert publication.candidate.state is CodingProductState.BLOCKED
    assert publication.candidate.no_effect_calls == ()
    assert recovered == publication


@pytest.mark.parametrize("refused", [False, True])
def test_docker_runs_the_product_to_patch_ready(tmp_path: Path, refused: bool) -> None:
    provider = _refused_then_fixed() if refused else _ProductProvider()
    with _live_docker_image(tmp_path) as (docker, image, architecture):
        source = _product_source(tmp_path)
        backend = select_coding_backend(
            toolchain_profile=_profile(),
            options={
                DOCKER_CODING_BACKEND: DockerCodingBackendOptions(
                    image_identity=image,
                    platform_architecture=cast("Literal['amd64', 'arm64']", architecture),
                    docker_path=docker,
                )
            },
            environ={},
        )

        published = asyncio.run(
            _run_product(
                backend,
                source,
                tmp_path / "artifacts",
                image_authority={"image_fingerprint": image.fingerprint},
                provider=provider,
            )
        )

        publication = _assert_patch_ready(published, Path(source.root))
        candidate = publication.candidate
        if refused:
            _assert_refusals_kept(publication)
        else:
            assert candidate.no_effect_calls == ()
        assert candidate.runtime.execution_kind == "trusted_repository_docker"
        assert candidate.runtime.sandbox_trusted_build_context_sha256 is None
        assert candidate.publication.sync_back == "always"
        assert candidate.warnings == (
            "Docker execution is for application-classified trusted repositories; it is not "
            "hostile-code isolation.",
        )
