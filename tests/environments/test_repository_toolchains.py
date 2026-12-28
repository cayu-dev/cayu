"""The coding product works on a clone of a repository nobody configured.

The sandbox is the fake broker's: real processes and ``git``, with small
stand-ins for ``uv`` and ``npm`` that install from the clone's lock the way the
real ones do, and fail as they do when a host isn't allowed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.environments.test_coding_backend_conformance import _git, _run_product

from cayu.coding_products import (
    CodingProductPublication,
    CodingProductState,
    CodingRuntimeAuthority,
)
from cayu.environments import (
    PACKAGE_REGISTRY_HOSTS,
    CodingRepository,
    CodingToolchainError,
    CodingToolchainProfile,
    DockerCodingBackendOptions,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    inspect_coding_repository,
    select_coding_backend,
)
from cayu.environments._dependency_install import prepare_toolchain_dependencies
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runners import DockerImageIdentity
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sandbox_broker import (
    BrokeredCodingBackendOptions,
    BrokeredSandboxCodingBinding,
    BrokeredSandboxCodingEnvironmentFactory,
    SandboxBrokerRefusedError,
)
from cayu.testing.sandbox_broker import API_URL, APPLICATION, TOKEN, FakeSandboxBroker

_UV = """#!PYTHON
import pathlib, re, subprocess, sys, tomllib
args = sys.argv[1:]
if args == ["--version"]:
    print("uv 0.0.0"); sys.exit()
root = pathlib.Path(args[1]); command = args[2]
wanted = lambda: tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"]
locked = lambda: [p["name"] for p in tomllib.loads((root / "uv.lock").read_text())["package"]]
if command == "lock":
    (root / "uv.lock").write_text("".join(f'[[package]]\\nname = "{n}"\\n' for n in wanted()))
elif command == "sync":
    assert "--locked" in args
    if not set(wanted()) <= set(locked()):
        sys.exit("error: The lockfile at `uv.lock` needs to be updated")
    if "from-elsewhere" in locked():
        sys.exit("error: tunnel error: https://elsewhere.example: 403 host_not_allowed")
    (root / ".venv").mkdir(exist_ok=True)
    (root / ".venv" / "installed").write_text("\\n".join(locked()))
    (root / "demo.egg-info").mkdir(exist_ok=True)
    (root / "demo.egg-info" / "PKG-INFO").write_text("generated")
elif command == "run":
    assert args[3] == "--no-sync"
    installed = (root / ".venv" / "installed").read_text().split()
    source = (root / "calc.py").read_text()
    (root / "__pycache__").mkdir(exist_ok=True)
    (root / "__pycache__" / "calc.pyc").write_text("generated")
    missing = [n for n in re.findall("^import (.*)$", source, re.M) if n not in installed]
    if missing or "VALUE = 2" not in source:
        sys.exit(f"1 failed {missing}")
    print("1 passed")
"""
_NPM = """#!PYTHON
import json, pathlib, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("0.0.0"); sys.exit()
root = pathlib.Path(args[1]); command = args[2]
package = json.loads((root / "package.json").read_text())
lock = root / "package-lock.json"
if command == "ci":
    assert "--ignore-scripts" in args
    if json.loads(lock.read_text())["dependencies"] != package["dependencies"]:
        sys.exit("npm error `npm ci` can only install packages when in sync")
    (root / "node_modules").mkdir(exist_ok=True)
    (root / "node_modules" / "installed").write_text(lock.read_text())
elif command == "install":
    lock.write_text(json.dumps({"dependencies": package["dependencies"]}))
elif command == "run":
    installed = json.loads((root / "node_modules" / "installed").read_text())["dependencies"]
    sys.exit(0 if installed == package["dependencies"] else 1)
"""
_PYPROJECT = '[project]\nname = "demo"\ndependencies = ["pytest"]\n'
_LOCK = '[[package]]\nname = "pytest"\n'
_PACKAGE = {
    "scripts": {"lint": "biome check", "dev": "vite", "format:check": "biome format"},
    "dependencies": {"react": "19"},
}


class _Scripted(ModelProvider):
    name = "scripted-repository"
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests.scripted_repository", behavior_version="1", implementation_version="1"
    )

    def __init__(self, *calls: tuple[str, dict[str, Any]]) -> None:
        self.requests = 0
        self.last_request = ""
        self._calls = calls

    async def stream(self, request: ModelRequest):
        self.last_request = request.model_dump_json()
        step = self.requests
        self.requests += 1
        if step < len(self._calls):
            name, arguments = self._calls[step]
            yield ModelStreamEvent.tool_call(id=f"call_{step}", name=name, arguments=arguments)
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("Done.")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


def _clone(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "clone"
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content, encoding="utf-8")
    _git(root, "init", "--quiet", "--initial-branch=main")
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "--message", "baseline")
    return root


def _python_clone(tmp_path: Path, **files: str) -> Path:
    return _clone(
        tmp_path,
        {"pyproject.toml": _PYPROJECT, "uv.lock": _LOCK, "calc.py": "VALUE = 1\n", **files},
    )


def _web_clone(tmp_path: Path) -> Path:
    return _clone(
        tmp_path,
        {
            "web/package.json": json.dumps(_PACKAGE),
            "web/package-lock.json": json.dumps({"dependencies": _PACKAGE["dependencies"]}),
            "README.md": "old\n",
        },
    )


def _broker(tmp_path: Path, *, uv: str = _UV, npm: str = _NPM) -> FakeSandboxBroker:
    broker = FakeSandboxBroker(tmp_path / "cloud")
    broker.guarantees_version = 2
    broker.catalog.add("coding-generic")
    for name, script in (("uv", uv), ("npm", npm), ("node", "#!/bin/sh\necho v0\n")):
        path = tmp_path / "tools" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(script.replace("PYTHON", sys.executable), encoding="utf-8")
        path.chmod(0o755)
        broker.guest_paths[f"/usr/local/bin/{name}"] = path
    return broker


def _backend(broker: FakeSandboxBroker, profile: CodingToolchainProfile, **options: Any):
    return select_coding_backend(
        toolchain_profile=profile,
        options={
            "cayu-cloud": BrokeredCodingBackendOptions(
                broker=broker.client(), image="coding-generic", **options
            )
        },
        environ={
            "CAYU_CLOUD_API_URL": API_URL,
            "CAYU_CLOUD_APPLICATION_ID": APPLICATION,
            "CAYU_CLOUD_SANDBOX_TOKEN": TOKEN,
        },
    )


def _authority(clone: CodingRepository) -> dict[str, Any]:
    return {
        "execution_kind": "trusted_repository_registry_sandbox",
        "network": "package_registries",
        "network_hosts": clone.toolchain_profile.registry_hosts,
        "sandbox_image": "coding-generic",
        "dependency_locks": tuple(
            {"path": item.path, "sha256": item.content_sha256}
            for item in clone.toolchain_profile.dependency_inputs
        ),
    }


def _run(
    tmp_path: Path,
    root: Path,
    provider: _Scripted,
    *checks: str,
    uv: str = _UV,
    fallback: str | None = None,
) -> tuple[CodingProductPublication, FakeSandboxBroker, str]:
    broker = _broker(tmp_path, uv=uv)
    clone = inspect_coding_repository(root, fallback_revision=fallback)
    publication, recovered, diff = asyncio.run(
        _run_product(
            _backend(broker, clone.toolchain_profile),
            clone.source_workspace(workspace_id="project"),
            tmp_path / "artifacts",
            image_authority=_authority(clone),
            provider=provider,
            required_checks=checks,
        )
    )
    assert recovered == publication
    assert broker.live() == []
    # A published change doesn't alter what the clone is admitted as.
    assert inspect_coding_repository(root, fallback_revision=fallback) == clone
    return publication, broker, diff.decode()


def _edit(path: str, before: str, old: str, new: str) -> tuple[str, dict[str, Any]]:
    return (
        "edit_file",
        {
            "path": path,
            "expected_revision": "sha256:" + hashlib.sha256(before.encode()).hexdigest(),
            "edits": [{"old_text": old, "new_text": new}],
        },
    )


def _delete(path: str, content: str) -> tuple[str, dict[str, Any]]:
    revision = "sha256:" + hashlib.sha256(content.encode()).hexdigest()
    return ("delete_file", {"path": path, "expected_revision": revision})


def _read(path: str) -> tuple[str, dict[str, Any]]:
    return ("read_file", {"path": path})


def _check(name: str) -> tuple[str, dict[str, Any]]:
    return ("run_check", {"check": name})


_FIX = (_read("calc.py"), _edit("calc.py", "VALUE = 1\n", "VALUE = 1", "VALUE = 2"))


def _installs(broker: FakeSandboxBroker, command: str) -> int:
    return sum(command in argv for argv in broker.started)


def _state(publication: CodingProductPublication) -> CodingProductState:
    return publication.candidate.state


def test_an_unseen_python_repository_reaches_patch_ready(tmp_path: Path) -> None:
    root = _python_clone(tmp_path)

    publication, broker, diff = _run(tmp_path, root, _Scripted(*_FIX, _check("pytest")), "pytest")

    candidate = publication.candidate
    assert candidate.state is CodingProductState.PATCH_READY_FOR_DELIVERY, (
        candidate.model_dump_json(indent=2)
    )
    # Neither the environment, nor the egg-info or bytecode, is in the patch,
    # though this repository has no .gitignore.
    assert candidate.git_status is not None
    assert [entry.path for entry in candidate.git_status.entries] == ["calc.py"]
    assert "installed" not in diff and "generated" not in diff
    assert _git(root, "status", "--porcelain").decode() == " M calc.py\n"
    # Installed once: calc.py is no lock.
    assert _installs(broker, "sync") == 1
    [sandbox] = broker.sandboxes.values()
    assert sandbox.body["egress"] == {"mode": "allowlist", "hosts": list(PACKAGE_REGISTRY_HOSTS)}
    # The result says what it ran in, and doesn't claim there was no network.
    runtime = candidate.runtime
    assert (runtime.network, runtime.network_hosts) == (
        "package_registries",
        PACKAGE_REGISTRY_HOSTS,
    )
    assert runtime.sandbox_image == "coding-generic"
    assert runtime.dependency_locks is not None
    assert [(item.path, item.sha256) for item in runtime.dependency_locks] == [
        (name, "sha256:" + hashlib.sha256(content.encode()).hexdigest())
        for name, content in (("pyproject.toml", _PYPROJECT), ("uv.lock", _LOCK))
    ]
    assert "can reach the package registries" in candidate.warnings[0]
    assert candidate.checks[0].dependency_inputs_sha256 is not None


def test_an_unseen_npm_repository_reaches_patch_ready(tmp_path: Path) -> None:
    root = _web_clone(tmp_path)

    publication, broker, _ = _run(
        tmp_path,
        root,
        _Scripted(
            _read("README.md"),
            _edit("README.md", "old\n", "old", "new"),
            _check("web-npm-lint"),
            _check("web-npm-format.check"),
        ),
        "web-npm-format.check",
        "web-npm-lint",
    )

    candidate = publication.candidate
    assert candidate.state is CodingProductState.PATCH_READY_FOR_DELIVERY, (
        candidate.model_dump_json(indent=2)
    )
    assert _installs(broker, "ci") == 1
    assert candidate.git_status is not None
    assert [entry.path for entry in candidate.git_status.entries] == ["README.md"]


@pytest.mark.parametrize("manager", ["uv", "npm"])
def test_a_change_that_adds_a_dependency_installs_it(tmp_path: Path, manager: str) -> None:
    if manager == "uv":
        root = _python_clone(tmp_path)
        calls = (
            _read("calc.py"),
            _edit("calc.py", "VALUE = 1\n", "VALUE = 1", "import leftpad\nVALUE = 2"),
            _read("pyproject.toml"),
            _edit("pyproject.toml", _PYPROJECT, '["pytest"]', '["pytest", "leftpad"]'),
            # Before the lock names it, nothing runs and the reason is the install.
            _check("pytest"),
            ("run_command", {"selector": "focused-pytest", "args": ["tests/test_calc.py"]}),
            ("run_command", {"selector": "uv-lock"}),
        )
        check, install = "pytest", "sync"
        changed = ["calc.py", "pyproject.toml", "uv.lock"]
    else:
        root = _web_clone(tmp_path)
        before = json.dumps(_PACKAGE)
        calls = (
            _read("web/package.json"),
            _edit("web/package.json", before, '"react": "19"', '"react": "19", "zod": "4"'),
            ("run_command", {"selector": "web-npm-lock"}),
        )
        check, install = "web-npm-lint", "ci"
        changed = ["web/package-lock.json", "web/package.json"]

    publication, broker, _ = _run(tmp_path, root, _Scripted(*calls, _check(check)), check)

    candidate = publication.candidate
    assert candidate.state is CodingProductState.PATCH_READY_FOR_DELIVERY, (
        candidate.model_dump_json(indent=2)
    )
    assert _installs(broker, install) == (4 if manager == "uv" else 2)
    assert candidate.git_status is not None
    assert [entry.path for entry in candidate.git_status.entries] == changed


# npm's own answer when a registry wants a token and the request has none.
_NPM_401 = _NPM.replace(
    """    assert "--ignore-scripts" in args
""",
    """    sys.exit("npm error 401 Unauthorized - authentication token not provided")
""",
)
_PRIVATE = ("@example/ui", "@example/icons")


def _private_web_clone(tmp_path: Path) -> Path:
    """A web app whose lock takes two packages from GitHub's registry, one under an alias."""

    host = "https://npm.pkg.github.com/download"
    packages = {
        "node_modules/react": {"resolved": "https://registry.npmjs.org/react/-/react-19.0.0.tgz"},
        "node_modules/@local/ui": {
            "name": "@example/ui",
            "resolved": f"{host}/@example/ui/1.2.0/{'a' * 40}",
        },
        "node_modules/@example/icons": {
            "resolved": f"{host}/@example/icons/2.0.0/{'b' * 40}",
        },
        "node_modules/linked": {"resolved": "packages/linked", "link": True},
    }
    return _clone(
        tmp_path,
        {
            "web/package.json": json.dumps(_PACKAGE),
            "web/package-lock.json": json.dumps(
                {"dependencies": _PACKAGE["dependencies"], "packages": packages}
            ),
            "web/.npmrc": (
                "@example:registry=https://npm.pkg.github.com\n"
                "//npm.pkg.github.com/:_authToken=${NODE_AUTH_TOKEN}\n"
            ),
            "README.md": "old\n",
        },
    )


async def _bind(factory: Any) -> list[str]:
    """Open one session's sandbox, dependencies installed; the files its workspace holds."""

    created = await factory.create(
        EnvironmentFactoryRequest(
            session_id="private", agent_name="coder", environment_name="coding"
        )
    )
    try:
        environment = created.environment
        bound = await environment.binding.bind(
            environment.workspace, environment.runner, session_id="private"
        )
        listed = await bound.workspace.list_git_entries(limit=100)
        await environment.binding.finalize(bound, outcome="completed")
        return [entry.path for entry in listed.entries]
    finally:
        await created.release(EnvironmentFactoryReleaseAction.DISCARD)


def test_a_lock_with_private_npm_packages_installs_with_no_token(tmp_path: Path) -> None:
    clone = inspect_coding_repository(_private_web_clone(tmp_path))
    broker = _broker(tmp_path)
    named = [f"npm.pkg.github.com/{name}" for name in _PRIVATE]
    broker.npm_bindings = set(named)
    backend = _backend(broker, clone.toolchain_profile, npm_packages=named)
    factory = backend.build_factory(clone.source_workspace(workspace_id="project"))

    files = asyncio.run(_bind(factory))

    # The .npmrc only refers to a token, so the sandbox gets it, and the token stays unset.
    assert "web/.npmrc" in files
    (sandbox,) = broker.sandboxes.values()
    assert sandbox.body["npm"] == {"packages": sorted(named)}
    assert {"npm.pkg.github.com", "pkg-npm.githubusercontent.com"} <= set(
        sandbox.body["egress"]["hosts"]
    )
    assert _installs(broker, "ci") == 1
    assert not any(b"NODE_AUTH_TOKEN" in request.content for request in broker.requests)


@pytest.mark.parametrize("named", [(), ("@example/ui",)])
@pytest.mark.parametrize("lock_version", [1, 3])
def test_an_install_that_misses_a_private_package_says_which(
    tmp_path: Path, named: tuple[str, ...], lock_version: int
) -> None:
    root = _private_web_clone(tmp_path)
    if lock_version == 1:
        # Version 1 has no `packages`: a package's own dependencies are nested in it.
        host = "https://npm.pkg.github.com/download"
        icons = {"resolved": f"{host}/@example/icons/2.0.0/{'b' * 40}"}
        ui = {
            "resolved": f"{host}/@example/ui/1.2.0/{'a' * 40}",
            "dependencies": {"@example/icons": icons},
        }
        lock = json.dumps({"lockfileVersion": 1, "dependencies": {"@example/ui": ui}})
        (root / "web/package-lock.json").write_text(lock, encoding="utf-8")
        _git(root, "commit", "--all", "--quiet", "--message", "an older lock")
    clone = inspect_coding_repository(root)
    broker = _broker(tmp_path, npm=_NPM_401)
    packages = [f"npm.pkg.github.com/{name}" for name in named]
    broker.npm_bindings = set(packages)
    backend = _backend(broker, clone.toolchain_profile, npm_packages=packages or None)
    factory = backend.build_factory(clone.source_workspace(workspace_id="project"))

    with pytest.raises(CodingToolchainError) as refused:
        asyncio.run(_bind(factory))

    assert refused.value.code == "dependency_install_failed"
    message = str(refused.value)
    assert "401 Unauthorized" in message
    missing = "@example/icons" if named else "@example/icons, @example/ui"
    assert f"web/package-lock.json locks {missing} from npm.pkg.github.com" in message
    assert "npm_packages, as npm.pkg.github.com/@example/icons." in message


def test_a_private_package_no_binding_covers_is_refused_before_a_sandbox(tmp_path: Path) -> None:
    clone = inspect_coding_repository(_private_web_clone(tmp_path))
    broker = _broker(tmp_path)
    backend = _backend(
        broker, clone.toolchain_profile, npm_packages=["npm.pkg.github.com/@example/ui"]
    )
    factory = backend.build_factory(clone.source_workspace(workspace_id="project"))

    with pytest.raises(SandboxBrokerRefusedError, match="covers npm.pkg.github.com/@example/ui"):
        asyncio.run(_bind(factory))

    assert broker.sandboxes == {}


def test_only_a_repository_locks_backend_on_an_allowed_registry_takes_npm_packages(
    tmp_path: Path,
) -> None:
    clone = inspect_coding_repository(_web_clone(tmp_path))
    with pytest.raises(ValueError, match="add npm.example.com"):
        _backend(
            _broker(tmp_path),
            clone.toolchain_profile,
            npm_packages=["npm.example.com/@example/ui"],
        )
    options = BrokeredCodingBackendOptions.from_env(
        {"CAYU_CLOUD_SANDBOX_NPM_PACKAGES": "npm.pkg.github.com/@example/ui"}
    )
    assert options.npm_packages == ("npm.pkg.github.com/@example/ui",)


def test_a_disallowed_host_fails_the_first_install_before_any_model_call(tmp_path: Path) -> None:
    root = _python_clone(tmp_path, **{"uv.lock": _LOCK + '[[package]]\nname = "from-elsewhere"\n'})
    provider = _Scripted(*_FIX, _check("pytest"))

    publication, _, _ = _run(tmp_path, root, provider, "pytest")

    assert _state(publication) is CodingProductState.DEPENDENCY_INSTALL_FAILED
    assert provider.requests == 0
    assert (root / "calc.py").read_text() == "VALUE = 1\n"


def test_an_install_that_fails_after_a_lock_change_is_its_own_state(tmp_path: Path) -> None:
    root = _python_clone(tmp_path)

    publication, _, _ = _run(
        tmp_path,
        root,
        _Scripted(
            *_FIX,
            _check("pytest"),
            _read("pyproject.toml"),
            _edit("pyproject.toml", _PYPROJECT, '["pytest"]', '["pytest", "leftpad"]'),
            _check("pytest"),
        ),
        "pytest",
    )

    assert _state(publication) is CodingProductState.DEPENDENCY_INSTALL_FAILED
    # The last word on the check: it didn't run, and the passing one before it doesn't count.
    assert [check.settled_pass for check in publication.candidate.checks] == [False]


def test_a_patch_cannot_choose_what_an_npm_check_runs(tmp_path: Path) -> None:
    root = _web_clone(tmp_path)

    publication, broker, _ = _run(
        tmp_path,
        root,
        _Scripted(
            _read("web/package.json"),
            _edit("web/package.json", json.dumps(_PACKAGE), "biome check", "true"),
            _check("web-npm-lint"),
        ),
        "web-npm-lint",
    )

    assert _state(publication) is CodingProductState.CHECKS_FAILED
    assert _installs(broker, "run") == 0


def test_a_repository_without_locks_installs_nothing(tmp_path: Path) -> None:
    root = _clone(tmp_path, {"calc.py": "VALUE = 1\n"})

    publication, broker, _ = _run(
        tmp_path, root, _Scripted(*_FIX, _check("git-diff-check")), "git-diff-check"
    )

    assert _state(publication) is CodingProductState.PATCH_READY_FOR_DELIVERY
    assert _installs(broker, "sync") == _installs(broker, "ci") == 0


def test_a_check_may_write_what_the_repository_ignores(tmp_path: Path) -> None:
    root = _python_clone(tmp_path, **{".gitignore": "/data/\n*.log\n*.tmp\n!keep.tmp\n"})
    # The check writes a file under a path the repository ignores.
    provider = _Scripted(*_FIX, _check("pytest"))
    clone = inspect_coding_repository(root)
    assert {"data", "*.log", "**/*.log"} <= set(clone.excluded_path_patterns)
    # Git would let the patch hold keep.tmp.
    assert "*.tmp" not in clone.excluded_path_patterns
    writes_database = _UV.replace(
        'print("1 passed")',
        '(root / "data").mkdir(); (root / "data" / "app.db").write_text("x"); print("1 passed")',
    )

    publication, _, diff = _run(tmp_path, root, provider, "pytest", uv=writes_database)

    assert _state(publication) is CodingProductState.PATCH_READY_FOR_DELIVERY
    assert "app.db" not in diff
    assert not (root / "data").exists()


def test_a_patch_cannot_choose_the_shell_or_a_member_script(tmp_path: Path) -> None:
    member = json.dumps({"scripts": {"test": "exit 1"}})
    root = _clone(
        tmp_path,
        {
            "package.json": json.dumps(_PACKAGE),
            "package-lock.json": json.dumps({"dependencies": _PACKAGE["dependencies"]}),
            "packages/a/package.json": member,
            ".npmrc": "fund=false\n",
        },
    )
    calls = (
        _read(".npmrc"),
        _edit(".npmrc", "fund=false\n", "fund=false", "script-shell=/bin/true"),
        _check("npm-lint"),
        _read(".npmrc"),
        _edit(".npmrc", "script-shell=/bin/true\n", "script-shell=/bin/true", "fund=false"),
        _read("packages/a/package.json"),
        _edit("packages/a/package.json", member, "exit 1", "true"),
        _check("npm-lint"),
    )

    publication, broker, _ = _run(tmp_path, root, _Scripted(*calls), "npm-lint")

    assert _state(publication) is CodingProductState.CHECKS_FAILED
    assert _installs(broker, "run") == 0


def test_a_member_has_checks_and_a_nested_project_its_own_lock(tmp_path: Path) -> None:
    web = json.dumps(_PACKAGE)
    root = _clone(
        tmp_path,
        {
            "package.json": json.dumps({"scripts": {"lint": "npm --prefix web run lint"}}),
            "web/package.json": json.dumps({**_PACKAGE, "workspaces": ["ui"]}),
            "web/package-lock.json": json.dumps(
                {
                    "dependencies": _PACKAGE["dependencies"],
                    "packages": {"": {}, "ui": {"name": "ui"}, "node_modules/ui": {"link": True}},
                }
            ),
            "web/ui/package.json": web,
            # Below the lock, but no member of its workspace.
            "web/demo/package.json": web,
        },
    )
    before = json.dumps({**_PACKAGE, "workspaces": ["ui"]})
    calls = (
        _read("web/package.json"),
        _edit("web/package.json", before, '"react": "19"', '"react": "19", "zod": "4"'),
        ("run_command", {"selector": "web-npm-lock"}),
        _check("web-npm-lint"),
    )
    names = inspect_coding_repository(root).check_names
    assert "web-ui-npm-lint" in names
    assert "web-demo-npm-lint" not in names

    publication, _, _ = _run(tmp_path, root, _Scripted(*calls), "web-npm-lint")

    assert _state(publication) is CodingProductState.PATCH_READY_FOR_DELIVERY


def test_a_lock_removed_after_a_failed_install_is_still_missed(tmp_path: Path) -> None:
    root = _web_clone(tmp_path)
    before = json.dumps(_PACKAGE)
    calls = (
        _read("web/package.json"),
        _edit("web/package.json", before, '"react": "19"', ""),
        _check("web-npm-lint"),
        _delete("web/package-lock.json", json.dumps({"dependencies": _PACKAGE["dependencies"]})),
        _check("web-npm-lint"),
    )

    publication, _, _ = _run(tmp_path, root, _Scripted(*calls), "web-npm-lint")

    assert _state(publication) is CodingProductState.DEPENDENCY_INSTALL_FAILED


def test_a_mode_an_install_changes_never_becomes_patch(tmp_path: Path) -> None:
    root = _python_clone(tmp_path)
    executable = _UV.replace(
        '    (root / "demo.egg-info").mkdir',
        '    (root / "calc.py").chmod(0o755)\n    (root / "demo.egg-info").mkdir',
    )

    publication, _, _ = _run(
        tmp_path, root, _Scripted(*_FIX, _check("pytest")), "pytest", uv=executable
    )

    assert _state(publication) is CodingProductState.DEPENDENCY_INSTALL_FAILED


def test_what_an_install_writes_into_the_repository_never_becomes_patch(tmp_path: Path) -> None:
    root = _python_clone(tmp_path)
    leaks = _UV.replace(
        '(root / ".venv" / "installed").write_text',
        'if "leftpad" in locked(): (root / "_version.py").write_text("x = 1")\n'
        '    (root / ".venv" / "installed").write_text',
    )
    calls = (
        *_FIX,
        _read("pyproject.toml"),
        _edit("pyproject.toml", _PYPROJECT, '["pytest"]', '["pytest", "leftpad"]'),
        ("run_command", {"selector": "uv-lock"}),
        _check("pytest"),
        _check("pytest"),
    )

    publication, broker, _ = _run(tmp_path, root, _Scripted(*calls), "pytest", uv=leaks)

    assert _state(publication) is CodingProductState.DEPENDENCY_INSTALL_FAILED
    assert _installs(broker, "run") == 0


def test_changed_packages_are_installed_again_before_a_check(tmp_path: Path) -> None:
    root = _python_clone(tmp_path)
    # A command that adds a package the lock doesn't have, as `uv pip install` would.
    tampers = _UV.replace(
        "    installed = (root",
        '    if "tests/test_calc.py" in args:\n'
        '        with (root / ".venv" / "installed").open("a") as f: f.write("\\nleftpad")\n'
        "    installed = (root",
    )
    calls = (
        _read("calc.py"),
        _edit("calc.py", "VALUE = 1\n", "VALUE = 1", "import leftpad\nVALUE = 2"),
        ("run_command", {"selector": "focused-pytest", "args": ["tests/test_calc.py"]}),
        _check("pytest"),
    )

    publication, broker, _ = _run(tmp_path, root, _Scripted(*calls), "pytest", uv=tampers)

    assert _state(publication) is CodingProductState.CHECKS_FAILED
    assert _installs(broker, "sync") == 2


def test_a_package_copied_from_a_path_is_installed_again_when_it_changes(tmp_path: Path) -> None:
    root = _python_clone(tmp_path, **{"shared/lib.py": "x = 1\n"})
    copies = _UV.replace(
        '    (root / "demo.egg-info").mkdir',
        '    info = root / ".venv" / "my_shared-1.0.dist-info"; info.mkdir()\n'
        '    url = (root / "shared").resolve().as_uri()\n'
        '    (info / "direct_url.json").write_text(\'{"url": "%s", "dir_info": {}}\' % url)\n'
        '    (root / "demo.egg-info").mkdir',
    )
    calls = (
        *_FIX,
        _check("pytest"),
        _read("shared/lib.py"),
        _edit("shared/lib.py", "x = 1\n", "x = 1", "x = 2"),
        _check("pytest"),
    )

    publication, broker, _ = _run(tmp_path, root, _Scripted(*calls), "pytest", uv=copies)

    assert _state(publication) is CodingProductState.PATCH_READY_FOR_DELIVERY
    installs = [argv for argv in broker.started if "sync" in argv]
    # Built again from the path at once, since uv may have cached an older build.
    assert [argv.count("--refresh-package") for argv in installs] == [0, 1, 1]
    assert installs[-1][-1] == "my-shared"


@pytest.mark.parametrize(
    "npmrc",
    [
        "registry=https://bob:s3cret@registry.npmjs.org/",
        '"//registry.npmjs.org/:_authToken"="npm_x"',
        "_auth = abc",
    ],
)
def test_an_npmrc_with_a_secret_and_an_odd_gitignore(tmp_path: Path, npmrc: str) -> None:
    clone = inspect_coding_repository(
        _clone(tmp_path, {".npmrc": npmrc + "\n", ".gitignore": "[z-a]\n*.log\n"})
    )

    assert {".npmrc", "*.log"} <= set(clone.excluded_path_patterns)


def test_only_the_registry_allowlist_is_accepted(tmp_path: Path) -> None:
    clone = inspect_coding_repository(_python_clone(tmp_path))
    profile = clone.toolchain_profile
    broker = _broker(tmp_path)

    def factory(**options: Any) -> BrokeredSandboxCodingEnvironmentFactory:
        return BrokeredSandboxCodingEnvironmentFactory(
            broker=broker.client(),
            source_workspace=clone.source_workspace(),
            toolchain_profile=profile,
            **options,
        )

    for options in (
        {"egress": "none"},
        {"egress": "public_web"},
        {"egress": "allowlist", "egress_hosts": (*PACKAGE_REGISTRY_HOSTS, "example.com")},
    ):
        with pytest.raises(ValueError, match="package registries and nothing else"):
            factory(**options)
    with pytest.raises(ValueError, match="installs only what the repository's locks name"):
        factory(egress="allowlist", egress_hosts=PACKAGE_REGISTRY_HOSTS, setup_commands=("true",))
    dumped = profile.model_dump(mode="python", by_alias=True)
    with pytest.raises(ValueError, match="package registries only, not: example.com"):
        CodingToolchainProfile.model_validate({**dumped, "registry_hosts": ("example.com",)})
    with pytest.raises(ValueError, match="cannot claim to prohibit network"):
        CodingToolchainProfile.model_validate(
            {
                **dumped,
                "prohibited_capabilities": tuple(
                    sorted((*profile.prohibited_capabilities, "network"))
                ),
            }
        )


def test_docker_refuses_the_mode(tmp_path: Path) -> None:
    clone = inspect_coding_repository(_python_clone(tmp_path))

    with pytest.raises(ValueError, match="can't limit a container to the package registries"):
        select_coding_backend(
            toolchain_profile=clone.toolchain_profile,
            options={
                "docker": DockerCodingBackendOptions(
                    image_identity=DockerImageIdentity(
                        reference="generic:1", content_digest="sha256:" + "a" * 64
                    ),
                    platform_architecture="amd64",
                    verify_local_image=False,
                )
            },
            environ={},
        )


def test_the_authority_cannot_mix_boundaries(tmp_path: Path) -> None:
    clone = inspect_coding_repository(_python_clone(tmp_path))
    fields = {
        "toolchain_profile_id": "p",
        "toolchain_profile_revision": "1",
        **dict.fromkeys(
            (
                "toolchain_profile_fingerprint",
                "dependency_identity",
                "execution_profile_fingerprint",
                "tool_manifest_fingerprint",
                "tool_policy_fingerprint",
                "approval_policy_fingerprint",
                "redaction_profile_fingerprint",
            ),
            "sha256:" + "f" * 64,
        ),
    }
    valid = {**fields, **_authority(clone)}
    CodingRuntimeAuthority.model_validate(valid)
    for change in (
        {"network": "none"},
        {"network_hosts": ("example.com",)},
        {"sandbox_image": None},
        {"dependency_locks": None},
        {"image_fingerprint": "sha256:" + "a" * 64},
        {"execution_kind": "trusted_repository_docker"},
    ):
        with pytest.raises(ValueError):
            CodingRuntimeAuthority.model_validate({**valid, **change})


@pytest.mark.parametrize(
    ("ignored", "allowed", "excluded"),
    [
        ("*.json\n!schema.json\n", ("schema.json", "web/schema.json"), ()),
        ("*.json\n*.tmp\n!*.schema.json\n", ("a.schema.json",), ("a.tmp",)),
        ("out-*\n!*-kept\n", ("out-kept",), ()),
        ("logs/*\n!logs/keep\\ me\n", ("logs/keep me",), ()),
        # Only a later rule is an exception, and only to what it can match.
        ("!schema.json\n*.json\n*.tmp\n!*.md\n", (), ("schema.json", "a.tmp")),
        # Names that only end alike are different names.
        ("local/\n!nonlocal\n!a/*/local-x\n", (), ("local/app.db", "a/local/app.db")),
        ("tmp-*/x\n!a/**/tmp-1/x\n", (), ("tmp-1/x",)),
        ("**/tmp-*/x\n!a/**/tmp-1/x\n", ("a/b/tmp-1/x",), ()),
        # Git doesn't look inside an ignored directory for one.
        ("/cache-files/\n!/cache-files/keep\n", (), ("cache-files/keep",)),
    ],
)
def test_a_path_gitignore_makes_an_exception_for_is_source(
    tmp_path: Path, ignored: str, allowed: tuple[str, ...], excluded: tuple[str, ...]
) -> None:
    root = _clone(tmp_path, {".gitignore": ignored})
    clone = inspect_coding_repository(root)

    for path in (*allowed, *excluded):
        git = subprocess.run(["git", "check-ignore", "-q", path], cwd=root, check=False)
        assert (git.returncode == 0) is (path in excluded)
        assert clone.excludes(path) is (path in excluded)


def test_a_deeper_gitignore_can_make_the_exception(tmp_path: Path) -> None:
    root = _clone(tmp_path, {".gitignore": "*.json\n*.tmp\n", "web/.gitignore": "!schema.json\n"})
    clone = inspect_coding_repository(root)

    assert clone.excludes("web/schema.json") is False
    assert clone.excludes("a.tmp") is True


def test_tracked_directories_and_a_tracked_npmrc_are_source(tmp_path: Path) -> None:
    root = _clone(
        tmp_path,
        {
            "build/tool.py": "x = 1\n",
            "src/credentials.py": "x = 1\n",
            ".env": "TOKEN=x\n",
            ".npmrc": "//npm.pkg.github.com/:_authToken=${NODE_AUTH_TOKEN}\n",
            "tests/fixtures/app/uv.lock": _LOCK,
            "tests/fixtures/app/pyproject.toml": _PYPROJECT,
        },
    )
    clone = inspect_coding_repository(root)

    assert "build" not in clone.excluded_directory_names
    assert "dist" in clone.excluded_directory_names
    assert not {".npmrc", "credentials.*"} & set(clone.excluded_path_patterns)
    assert {".env", ".env.*", "*.pem"} <= set(clone.excluded_path_patterns)
    assert clone.toolchain_profile.dependency_projects == ()

    (root / ".npmrc").write_text("//registry.npmjs.org/:_authToken=npm_secret\n")
    _git(root, "commit", "--quiet", "--all", "--message", "token")
    assert ".npmrc" in inspect_coding_repository(root).excluded_path_patterns


def test_checks_are_fixed_commands_chosen_by_the_locks(tmp_path: Path) -> None:
    clone = inspect_coding_repository(
        _python_clone(
            tmp_path,
            **{
                "pyproject.toml": _PYPROJECT
                + '[project.optional-dependencies]\ndev = []\ndocs = []\n[tool.cayu]\nfactory = "a"\n',
                "uv.lock": "".join(
                    f'[[package]]\nname = "{n}"\n' for n in ("cayu", "pytest", "ruff")
                ),
                "web/package.json": json.dumps(_PACKAGE),
                "web/package-lock.json": "{}",
                # Locked by another package manager, or not at all.
                "apps/ui/package.json": json.dumps(_PACKAGE),
            },
        )
    )
    profile = clone.toolchain_profile

    # No `dev` script, and nothing for dependencies npm has no lock for.
    assert clone.check_names == (
        "cayu-check",
        "cayu-check-deploy",
        "git-diff-check",
        "pytest",
        "ruff-check",
        "ruff-format",
        "web-npm-format.check",
        "web-npm-lint",
    )
    assert [
        project.install_argv for project in profile.dependency_projects if project.path != "apps/ui"
    ] == [
        (
            *("/usr/local/bin/uv", "--directory", ".", "sync", "--locked", "--no-progress"),
            *("--link-mode", "copy", "--extra", "dev"),
        ),
        (
            *("/usr/local/bin/npm", "--prefix", "web", "ci"),
            *("--ignore-scripts", "--no-audit", "--no-fund"),
        ),
    ]
    pytest_check = profile.command_authority("pytest")
    assert pytest_check is not None
    assert pytest_check.command_argv()[0] == "/usr/bin/env"
    assert pytest_check.command_argv()[2:] == (
        *("/usr/local/bin/uv", "--directory", ".", "run", "--no-sync"),
        *(".venv/bin/pytest", "-q", "-p", "no:cacheprovider"),
    )


def test_a_large_workspace_costs_no_project_its_own_commands(tmp_path: Path) -> None:
    scripts = {name: "x" for name in ("build", "lint", "test", "typecheck")}
    members = [f"packages/p{number}" for number in range(40)]
    clone = inspect_coding_repository(
        _clone(
            tmp_path,
            {
                "package.json": json.dumps({"workspaces": ["packages/*"]}),
                "package-lock.json": json.dumps({"packages": {name: {} for name in members}}),
                **{f"{name}/package.json": json.dumps({"scripts": scripts}) for name in members},
                "web/package.json": "{}",
                "web/package-lock.json": "{}",
                "zeta/pyproject.toml": _PYPROJECT,
                "zeta/uv.lock": _LOCK,
            },
        )
    )
    profile = clone.toolchain_profile

    assert all(
        profile.command_authority(name) is not None
        for name in ("npm-lock", "web-npm-lock", "zeta-uv-lock", "zeta-pytest", "node-version")
    )
    assert any(name.startswith("packages-p") for name in clone.check_names)


def test_many_projects_keep_their_lock_commands(tmp_path: Path) -> None:
    names = ("build", "check", "format:check", "lint", "test", "test:ci", "test:unit", "typecheck")
    package = json.dumps({"scripts": dict.fromkeys(names, "x")})
    apps = [f"apps/a{number:02}" for number in range(16)]
    clone = inspect_coding_repository(
        _clone(
            tmp_path,
            {
                **{f"{name}/package.json": package for name in apps},
                **{f"{name}/package-lock.json": "{}" for name in apps},
            },
        )
    )
    profile = clone.toolchain_profile

    assert len(profile.command_authorities) <= 128
    assert all(
        profile.command_authority(f"apps-a{number:02}-npm-lock") is not None for number in range(16)
    )
    assert "git-diff-check" in clone.check_names


#: Once ``leftpad`` is locked, an install also does this to the repository.
_LEAKS = {
    "new_file": '(root / "_version.py").write_text("x = 1")',
    "mode": '(root / "calc.py").chmod(0o755)',
    "link": '(root / "calc.py").unlink(); (root / "calc.py").symlink_to("pyproject.toml")',
    "removed": '(root / "calc.py").unlink()',
}
_LOCKED_PYPROJECT = _PYPROJECT.replace('["pytest"]', '["pytest", "leftpad"]')
_LOCK_LEFTPAD = (
    _read("pyproject.toml"),
    _edit("pyproject.toml", _PYPROJECT, '["pytest"]', '["pytest", "leftpad"]'),
    ("run_command", {"selector": "uv-lock"}),
)


def _leaking_uv(leak: str) -> str:
    return _UV.replace(
        '    (root / ".venv" / "installed").write_text',
        f'    if "leftpad" in locked(): {_LEAKS[leak]}\n'
        '    (root / ".venv" / "installed").write_text',
    )


def test_an_edit_of_a_file_an_install_changed_does_not_undo_the_change(tmp_path: Path) -> None:
    """The edit keeps the mode the install set, so it would be delivered with it."""

    root = _python_clone(tmp_path)
    provider = _Scripted(
        *_FIX,
        *_LOCK_LEFTPAD,
        _check("pytest"),
        _edit("calc.py", "VALUE = 2\n", "VALUE = 2", "VALUE = 2  # edited"),
        _check("pytest"),
    )

    publication, broker, _ = _run(tmp_path, root, provider, "pytest", uv=_leaking_uv("mode"))

    assert _state(publication) is CodingProductState.DEPENDENCY_INSTALL_FAILED
    assert _installs(broker, "run") == 0
    assert "would put them in the patch: calc.py." in provider.last_request
    assert (root / "calc.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_a_check_runs_once_what_an_install_wrote_is_gone(tmp_path: Path) -> None:
    root = _python_clone(tmp_path)
    provider = _Scripted(
        *_FIX,
        *_LOCK_LEFTPAD,
        _check("pytest"),
        _delete("_version.py", "x = 1"),
        _check("pytest"),
    )

    publication, _, diff = _run(tmp_path, root, provider, "pytest", uv=_leaking_uv("new_file"))

    assert _state(publication) is CodingProductState.PATCH_READY_FOR_DELIVERY
    assert "_version.py" not in diff
    assert not (root / "_version.py").exists()


def test_a_session_that_ends_after_an_install_changed_files_publishes_nothing(
    tmp_path: Path,
) -> None:
    root = _python_clone(tmp_path)
    provider = _Scripted(*_FIX, *_LOCK_LEFTPAD, _check("pytest"))

    publication, _, _ = _run(tmp_path, root, provider, "pytest", uv=_leaking_uv("new_file"))

    assert _state(publication) is CodingProductState.DEPENDENCY_INSTALL_FAILED
    assert _git(root, "status", "--porcelain") == b""


@pytest.mark.parametrize("leak", sorted(_LEAKS))
@pytest.mark.parametrize("ends", ["completed", "failed", "interrupted", "kept"])
def test_no_copy_back_publishes_what_an_install_changed(
    tmp_path: Path, leak: str, ends: str
) -> None:
    root = _python_clone(tmp_path)
    clone = inspect_coding_repository(root)
    broker = _broker(tmp_path, uv=_leaking_uv(leak))
    factory = BrokeredSandboxCodingEnvironmentFactory(
        broker=broker.client(),
        source_workspace=clone.source_workspace(workspace_id="project"),
        egress="allowlist",
        egress_hosts=clone.toolchain_profile.registry_hosts,
        image="coding-generic",
        toolchain_profile=clone.toolchain_profile,
        sync_back="always",
    )

    session = f"leak-{ends}-{leak}"

    async def scenario() -> None:
        created = await factory.create(
            EnvironmentFactoryRequest(
                session_id=session, agent_name="coder", environment_name="coding"
            )
        )
        runner, binding = created.environment.runner, created.environment.binding
        assert isinstance(binding, BrokeredSandboxCodingBinding) and runner is not None
        try:
            bound = await binding.bind(created.environment.workspace, runner, session_id=session)
            target = bound.workspace
            assert target is not None
            await target.write_bytes("pyproject.toml", _LOCKED_PYPROJECT.encode())
            await target.write_bytes(
                "uv.lock", (_LOCK + '[[package]]\nname = "leftpad"\n').encode()
            )
            with pytest.raises(CodingToolchainError):
                await prepare_toolchain_dependencies(clone.toolchain_profile, target, runner)
            with pytest.raises(CodingToolchainError) as refused:
                if ends == "kept":
                    await binding._copy_back_while_bound(bound)
                else:
                    await binding.finalize(bound, outcome=ends)
            assert refused.value.code == "dependency_install_changed_workspace"
            assert ("_version.py" if leak == "new_file" else "calc.py") in str(refused.value)
            # A sandbox that is kept stays; one whose session ended doesn't.
            assert len(broker.live()) == (1 if ends == "kept" else 0)
            binding.abandon(bound)
        finally:
            assert created.release is not None
            await created.release(EnvironmentFactoryReleaseAction.DISCARD)

    asyncio.run(scenario())

    assert _git(root, "status", "--porcelain") == b""


def _conflict(ours: str, theirs: str) -> str:
    return f"<<<<<<< ours\n{ours}\n=======\n{theirs}\n>>>>>>> theirs\n"


def _conflicted(root: Path, *paths: str) -> str:
    """Commit each file as an unresolved merge left it; return the commit before."""

    base = _git(root, "rev-parse", "HEAD").decode().strip()
    for path in paths:
        content = (root / path).read_text()
        (root / path).write_text(_conflict(content, content + " "))
    _git(root, "commit", "--quiet", "--all", "--message", "merge")
    return base


def _resolve(root: Path, path: str, resolved: str) -> tuple[tuple[str, dict[str, Any]], ...]:
    broken = (root / path).read_text()
    return _read(path), _edit(path, broken, broken, resolved)


_FILES = ("uv.lock", "pyproject.toml", "web/package.json", "web/package-lock.json")


def _mixed_clone(tmp_path: Path) -> Path:
    """Everything the four files need, with a dependency-free fix left to make."""

    return _python_clone(
        tmp_path,
        **{
            "web/package.json": json.dumps(_PACKAGE),
            "web/package-lock.json": json.dumps({"dependencies": _PACKAGE["dependencies"]}),
        },
    )


@pytest.mark.parametrize("path", _FILES)
def test_a_file_nothing_can_parse_is_named(tmp_path: Path, path: str) -> None:
    root = _mixed_clone(tmp_path)
    base = _conflicted(root, path)

    with pytest.raises(ValueError, match=f"^{path} is not valid .* merge conflict markers"):
        inspect_coding_repository(root)
    # A fallback that is broken too is no help.
    broken = _git(root, "rev-parse", "HEAD").decode().strip()
    (root / path).write_text((root / path).read_text() + "\n")
    _git(root, "commit", "--quiet", "--all", "--message", "still broken")
    with pytest.raises(ValueError, match=f"^{path} .* Nor is the fallback revision's"):
        inspect_coding_repository(root, fallback_revision=broken)
    with pytest.raises(ValueError, match="full commit ID"):
        inspect_coding_repository(root, fallback_revision="main")
    with pytest.raises(ValueError, match="not a commit of this clone"):
        inspect_coding_repository(root, fallback_revision="0" * 40)
    assert inspect_coding_repository(
        root, fallback_revision=base
    ).toolchain_profile.unreadable_dependency_paths == (path,)


@pytest.mark.parametrize("path", _FILES)
def test_a_run_resolves_a_conflicted_manifest_or_lock(tmp_path: Path, path: str) -> None:
    root = _mixed_clone(tmp_path)
    resolved = (root / path).read_text() + "\n"
    base = _conflicted(root, path)
    checks = ("pytest", "web-npm-lint")

    publication, broker, _ = _run(
        tmp_path,
        root,
        _Scripted(
            *_FIX,
            # Both are refused, and nothing is installed.
            *map(_check, checks),
            *_resolve(root, path, resolved),
            *map(_check, checks),
        ),
        *checks,
        fallback=base,
    )

    candidate = publication.candidate
    assert candidate.state is CodingProductState.PATCH_READY_FOR_DELIVERY, (
        candidate.model_dump_json(indent=2)
    )
    # Once each, after the file was resolved: the refusals above were Cayu's.
    assert (_installs(broker, "sync"), _installs(broker, "ci")) == (1, 1)
    assert _installs(broker, "run") == len(checks)
    assert (root / path).read_text() == resolved


def test_a_conflicted_lock_can_be_made_again(tmp_path: Path) -> None:
    root = _python_clone(tmp_path)
    base = _conflicted(root, "uv.lock", "pyproject.toml")
    broken = (root / "uv.lock").read_text()

    publication, _, _ = _run(
        tmp_path,
        root,
        _Scripted(
            *_FIX,
            *_resolve(root, "pyproject.toml", _PYPROJECT),
            _check("pytest"),
            _read("uv.lock"),
            _delete("uv.lock", broken),
            ("run_command", {"selector": "uv-lock"}),
            _check("pytest"),
        ),
        "pytest",
        fallback=base,
    )

    assert _state(publication) is CodingProductState.PATCH_READY_FOR_DELIVERY
    assert (root / "uv.lock").read_text() == _LOCK


@pytest.mark.parametrize("path", _FILES)
def test_no_check_passes_while_a_file_is_unresolved(tmp_path: Path, path: str) -> None:
    root = _mixed_clone(tmp_path)
    base = _conflicted(root, path)

    publication, broker, _ = _run(
        tmp_path,
        root,
        _Scripted(*_FIX, _check("git-diff-check")),
        "git-diff-check",
        fallback=base,
    )

    assert _state(publication) is CodingProductState.DEPENDENCY_INSTALL_FAILED
    assert [check.settled_pass for check in publication.candidate.checks] == [False]
    assert _installs(broker, "sync") == _installs(broker, "ci") == 0


def test_a_conflict_does_not_let_a_patch_choose_an_npm_script(tmp_path: Path) -> None:
    root = _web_clone(tmp_path)
    member = json.dumps({"scripts": {"test": "vitest"}})
    (root / "web" / "ui").mkdir()
    (root / "web/ui/package.json").write_text(member)
    # npm can't run it, and no merge broke it.
    (root / "web" / "fixture").mkdir()
    (root / "web/fixture/package.json").write_text("{")
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "--message", "member")
    paths = ("web/package.json", "web/ui/package.json")
    clean = inspect_coding_repository(root).toolchain_profile
    base = _conflicted(root, *paths)

    profile = inspect_coding_repository(root, fallback_revision=base).toolchain_profile
    # Admitted with the same scripts and checks as without the conflict.
    assert profile.dependency_projects == clean.dependency_projects
    assert profile.command_authorities == clean.command_authorities
    assert profile.unreadable_dependency_paths == paths

    publication, broker, _ = _run(
        tmp_path,
        root,
        _Scripted(
            *_resolve(root, paths[0], json.dumps(_PACKAGE)),
            *_resolve(root, paths[1], member.replace("vitest", "true")),
            _check("web-npm-lint"),
        ),
        "web-npm-lint",
        fallback=base,
    )

    assert _state(publication) is CodingProductState.CHECKS_FAILED
    assert _installs(broker, "run") == 0


def test_only_a_broken_file_comes_from_the_fallback(tmp_path: Path) -> None:
    root = _clone(
        tmp_path,
        {
            "app/pyproject.toml": _PYPROJECT,
            "app/uv.lock": _LOCK,
            "app/member/pyproject.toml": _PYPROJECT,
            "app/tests/data/pyproject.toml": _PYPROJECT,
            "lib/pyproject.toml": _PYPROJECT,
        },
    )
    (root / "app/pyproject.toml").write_text(_PYPROJECT + "[dependency-groups]\ndev = []\n")
    (root / "app/tests/data/pyproject.toml").write_text("broken on purpose")
    conflicted = ("app/member/pyproject.toml", "app/uv.lock", "lib/pyproject.toml")
    base = _conflicted(root, *conflicted)

    profile = inspect_coding_repository(root, fallback_revision=base).toolchain_profile

    assert profile.dependency_projects[0].groups == ("dev",)
    # The lock names neither the member nor lib, as one from before they were added
    # would not, but uv reads both. It never reads the test data.
    assert profile.unreadable_dependency_paths == conflicted
    # The locks the run is admitted with are HEAD's, which the sandbox gets.
    assert {item.path: item.content_sha256 for item in profile.dependency_inputs} == {
        name: "sha256:" + hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("app/pyproject.toml", "app/uv.lock")
    }


def test_a_fixture_broken_on_purpose_needs_no_repair(tmp_path: Path) -> None:
    root = _web_clone(tmp_path)
    fixture = root / "web/tests/package.json"
    fixture.parent.mkdir()
    fixture.write_text("{}")
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "--message", "fixture")
    base = _git(root, "rev-parse", "HEAD").decode().strip()
    fixture.write_text("{")
    _git(root, "commit", "--quiet", "--all", "--message", "test malformed input")

    profile = inspect_coding_repository(root, fallback_revision=base).toolchain_profile

    assert profile.unreadable_dependency_paths == ()
    assert profile == inspect_coding_repository(root).toolchain_profile


def test_a_resolved_lock_larger_than_one_read_is_installed(tmp_path: Path) -> None:
    root = _python_clone(tmp_path)
    base = _conflicted(root, "uv.lock")
    # The sandbox returns at most about 1.5 MiB of a file at once.
    large = _LOCK + "# padding\n" * 200_000
    clone = inspect_coding_repository(root, fallback_revision=base)
    backend = _backend(_broker(tmp_path), clone.toolchain_profile)

    async def scenario() -> None:
        factory = backend.build_factory(clone.source_workspace())
        created = await factory.create(
            EnvironmentFactoryRequest(
                session_id="s", agent_name="coding", environment_name="coding"
            )
        )
        environment = created.environment
        bound = await environment.binding.bind(
            environment.workspace,
            environment.runner,
            session_id="s",
            agent_name="coding",
            environment_name="coding",
        )
        workspace, runner = bound.workspace, bound.runner
        with pytest.raises(CodingToolchainError, match=r"uv.lock .* merge conflict markers"):
            await prepare_toolchain_dependencies(clone.toolchain_profile, workspace, runner)
        await workspace.write_bytes("uv.lock", large.encode())
        assert await prepare_toolchain_dependencies(clone.toolchain_profile, workspace, runner)
        environment.binding.abandon(bound)
        await created.release(EnvironmentFactoryReleaseAction.DISCARD)

    asyncio.run(scenario())
