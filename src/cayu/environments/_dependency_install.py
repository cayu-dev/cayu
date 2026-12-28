"""Install a repository's locked dependencies in its sandbox, and again when a lock changes.

The coding binding installs once when a session starts, except what a manifest or
lock that can't be parsed decides (``unreadable_dependency_paths``). ``run_check`` and
``run_command`` then ask before each command that depends on the installed
packages, so a command never runs against another lock than the workspace holds.
What is installed is remembered here, in the application's process, for one
sandbox; the workspace's own files are the only thing read back from it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from cayu.environments._setup_commands import setup_command_failure_message
from cayu.environments.coding_toolchains import (
    _LOCK_NAMES,
    MAX_CODING_DEPENDENCY_INPUT_BYTES,
    CodingDependencyInput,
    CodingDependencyPackage,
    CodingDependencyProject,
    CodingToolchainError,
    CodingToolchainProfile,
    _fingerprint,
    _named_paths,
    verify_coding_toolchain_dependencies,
)
from cayu.runners.base import ExecCommand, Runner
from cayu.workspaces._whole_files import read_whole_file
from cayu.workspaces.base import Workspace
from cayu.workspaces.revisions import (
    WorkspaceRevisionObservation,
    WorkspaceRevisionObservationLimits,
    WorkspaceRevisionObservationStatus,
    observe_deterministic_workspace,
)

#: The status a check or command reports when its dependencies could not be
#: installed; the coding product turns it into its own non-success state.
DEPENDENCY_INSTALL_FAILED = "dependency_install_failed"
#: Every reason an install is refused or fails.
DEPENDENCY_INSTALL_ERROR_CODES = frozenset(
    {
        DEPENDENCY_INSTALL_FAILED,
        "dependency_install_changed_workspace",
        "dependency_lock_removed",
    }
)
_INSTALL_OUTPUT_LIMIT_BYTES = 64 * 1024
_MAX_PACKAGE_JSON_BYTES = 1024 * 1024
#: A Python the image lacks can't be downloaded: its host is no package registry.
#: npm's update notice would crowd the error out of a failure's last lines.
_INSTALL_ENVIRONMENT = {"NPM_CONFIG_UPDATE_NOTIFIER": "false", "UV_PYTHON_DOWNLOADS": "never"}
#: The one package registry that serves nothing without a token, public packages included.
_TOKEN_REGISTRY = "npm.pkg.github.com"
_TOKEN_REGISTRY_TARBALL = re.compile(
    rf"https://{re.escape(_TOKEN_REGISTRY)}/(?:download/)?(@[^/\s]+/[^/\s]+)/"
)


#: Reads, or removes, what an install wrote: the project's ``.venv`` or every
#: ``node_modules`` of it. The digest covers each file's name, mode, size and
#: modification time, but not bytecode or the caches tools keep under dotted
#: names in ``node_modules``. ``local`` names the packages uv copied from a
#: path rather than linked to it, so a change there needs another install.
_TREE_PROGRAM = r"""
import hashlib, json, os, shutil, sys
from urllib.parse import unquote, urlsplit

mode, project, name, nested = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
roots = []
if name == ".venv":
    roots.append(os.path.join(project, name))
else:
    for folder, names, _ in os.walk(project):
        if name in names:
            roots.append(os.path.join(folder, name))
        names[:] = sorted(
            item for item in names
            if item not in (name, ".git", ".venv")
            and os.path.normpath(os.path.join(folder, item)) not in nested
        )
if mode == "remove":
    for root in roots:
        if os.path.islink(root):
            os.unlink(root)
        elif os.path.isdir(root):
            shutil.rmtree(root)
    sys.exit()


def ignored(folder, item):
    return item == "__pycache__" or (
        os.path.basename(folder) == "node_modules"
        and item.startswith(".")
        and item not in (".bin", ".pnpm", ".package-lock.json")
    )


digest, local = hashlib.sha256(), {}
for root in roots:
    for folder, names, files in os.walk(root):
        names[:] = sorted(item for item in names if not ignored(folder, item))
        links = [item for item in names if os.path.islink(os.path.join(folder, item))]
        for item in sorted((*files, *links)):
            if ignored(folder, item):
                continue
            path = os.path.join(folder, item)
            info = os.lstat(path)
            target = os.readlink(path) if os.path.islink(path) else ""
            entry = (path, info.st_mode, info.st_size, info.st_mtime_ns, target)
            digest.update(repr(entry).encode("utf-8", "backslashreplace"))
            if item == "direct_url.json" and folder.endswith(".dist-info"):
                with open(path, encoding="utf-8") as handle:
                    source = json.load(handle)
                url = urlsplit(source.get("url", ""))
                if url.scheme == "file" and not source.get("dir_info", {}).get("editable"):
                    package = os.path.basename(folder).split("-")[0].replace("_", "-")
                    local[package] = os.path.relpath(
                        os.path.realpath(unquote(url.path)), os.path.realpath(".")
                    )
print(json.dumps({"digest": digest.hexdigest(), "local": local}))
"""


@dataclass(frozen=True)
class _Installed:
    """One project as its last install left it."""

    inputs: tuple[tuple[str, str], ...]
    tree: str
    #: Packages copied from a path of the repository, by name.
    local: Mapping[str, str]


def admitted_dependency_paths(profile: CodingToolchainProfile) -> frozenset[str]:
    """Every file the first install compares with the profile, so a sandbox must hold it."""

    return frozenset(
        item.path
        for items in (
            profile.dependency_inputs,
            *(_admitted_files(project) for project in profile.dependency_projects),
        )
        for item in items
    )


def _admitted_files(
    project: CodingDependencyProject,
) -> tuple[CodingDependencyPackage | CodingDependencyInput, ...]:
    """The files that decide what an npm project's scripts run."""

    return (*project.packages, *project.npmrcs)


class CodingDependencyInstaller:
    """What one sandbox has installed for a ``repository_locks`` profile."""

    def __init__(
        self,
        profile: CodingToolchainProfile,
        *,
        timeout_s: int,
        npm_packages: Sequence[str] = (),
    ) -> None:
        if profile.dependency_mode != "repository_locks":
            raise ValueError("Only a repository_locks profile installs dependencies.")
        self._profile = profile
        self._timeout_s = timeout_s
        #: The private packages (``host/@scope/name``) the sandbox can read without a token.
        self._npm_packages = frozenset(npm_packages)
        self._lock = asyncio.Lock()
        self._installed: dict[tuple[str, str], _Installed] = {}
        #: Each path of the repository an install changed, with its state before
        #: that install (None when it didn't exist). Nothing runs and nothing is
        #: published until each is in exactly that state again. A later edit of
        #: the path doesn't settle it: the edit may keep a part of the change.
        self._leaked: dict[str, _PathState | None] = {}
        #: The whole repository before an install that could not be observed
        #: afterwards; any path that differs from it then counts as changed.
        self._before_install: dict[str, _PathState] | None = None
        #: Every lock this session has seen: a project never stops needing its own.
        self._locked: set[str] = set()
        #: The digest at which each file the profile names as unreadable was parsed.
        self._parsed: dict[str, str] = {}

    async def ensure(
        self,
        workspace: Workspace,
        runner: Runner,
        *,
        require_admitted: bool = False,
        defer_unreadable: bool = False,
    ) -> str:
        """Install every project that isn't installed as its files say; return their identity.

        A project is installed again when a lock or manifest of it changed, and
        when something changed the installed packages themselves.
        ``require_admitted`` also requires the locks to be the profile's own
        ``dependency_inputs``, as they are before a session changed anything.
        While a file the profile names as unreadable still can't be parsed this
        raises; with ``defer_unreadable``, for a session's start, it installs
        nothing yet instead. Another project can build a package from the broken
        one's directory, and no check runs before a later call installs them all.
        """

        async with self._lock:
            before = await self._observe_restored(workspace)
            files = observed_files(before)
            self._locked.update(
                project.lock_path
                for project in self._profile.dependency_projects
                if project.lock_path in files
            )
            if require_admitted and any(
                files.get(item.path) != item.content_sha256
                for item in self._profile.dependency_inputs
            ):
                raise CodingToolchainError(
                    "dependency_inputs_changed",
                    "The repository's locks are not the ones the toolchain profile was made from.",
                )
            unreadable = await self._unreadable(workspace, files)
            if unreadable:
                if defer_unreadable:
                    return self.identity(files)
                raise CodingToolchainError(
                    DEPENDENCY_INSTALL_FAILED,
                    " ".join(unreadable.values())
                    + " Nothing can be installed from it, so no check runs until it is resolved.",
                    paths=tuple(unreadable),
                )
            for project in self._profile.dependency_projects:
                if project.manager == "npm":
                    await self._require_admitted_scripts(project, workspace, files)
            pending = [
                project
                for project in self._profile.dependency_projects
                if not await self._is_installed(project, files, runner)
            ]
            if pending:
                self._before_install = _states(before)
                try:
                    for project in pending:
                        await self._install(project, files, workspace, runner)
                finally:
                    # A failed install can have written into the repository too.
                    with contextlib.suppress(CodingToolchainError):
                        self._record_leaks(_states(await self._observe(workspace)))
                await self._require_no_leaks(workspace)
            return self.identity(files)

    async def _unreadable(self, workspace: Workspace, files: Mapping[str, str]) -> dict[str, str]:
        """Why each file that admission couldn't parse still can't be, by path.

        Cayu decides, not the install: ``npm ci`` accepts a lock with conflict
        markers in it and picks a side.
        """

        found: dict[str, str] = {}
        for path in self._profile.unreadable_dependency_paths:
            digest = files.get(path)
            if digest is None or self._parsed.get(path) == digest:
                continue  # What a removed file means is decided below, as for any other.
            try:
                # One read of a sandbox's file returns less than a large lock holds.
                whole = await read_whole_file(
                    workspace, path, max_bytes=MAX_CODING_DEPENDENCY_INPUT_BYTES
                )
                if whole is None:
                    raise ValueError(f"{path} is too large to read.")
                content, _ = whole
                if "sha256:" + sha256(content).hexdigest() != digest:
                    raise ValueError(f"{path} changed while it was read.")
                await asyncio.to_thread(parse_dependency_file, path, content)
            except ValueError as error:
                found[path] = str(error)
            except Exception as error:
                found[path] = f"{path} could not be read ({type(error).__name__})."
            else:
                self._parsed[path] = digest
        return found

    async def require_restored(self, workspace: Workspace) -> None:
        """Raise when the repository still holds what an install changed in it.

        For the binding, before it publishes the workspace.
        """

        async with self._lock:
            if self._leaked or self._before_install is not None:
                await self._observe_restored(workspace)

    async def _observe_restored(self, workspace: Workspace) -> WorkspaceRevisionObservation:
        try:
            observed = await self._observe(workspace)
        except CodingToolchainError:
            # What an install left, such as a link, can be why.
            await self._require_no_leaks(workspace)
            raise
        self._record_leaks(_states(observed))
        await self._require_no_leaks(workspace)
        return observed

    def _record_leaks(self, states: Mapping[str, _PathState]) -> None:
        before = self._leaked
        if (whole := self._before_install) is not None:
            before = {path: whole.get(path) for path in whole.keys() | states.keys()}
            self._before_install = None
        self._leaked = {path: state for path, state in before.items() if states.get(path) != state}

    async def _require_no_leaks(self, workspace: Workspace) -> None:
        if not self._leaked and self._before_install is None:
            return
        paths = sorted(self._leaked)
        if self._before_install is not None:
            paths = await self._unobservable_paths(workspace, self._before_install)
        raise CodingToolchainError(
            "dependency_install_changed_workspace",
            "Installing the locked dependencies changed files of the repository, which would "
            f"put them in the patch{_named_paths(paths)}. Nothing runs and nothing is published "
            "until each is exactly as it was before the install.",
            paths=tuple(paths),
        )

    @staticmethod
    async def _unobservable_paths(
        workspace: Workspace, before: Mapping[str, _PathState]
    ) -> list[str]:
        """The links, and the paths gone since ``before``, that an observation can't name."""

        try:
            listed = await workspace.list_git_entries(
                limit=WorkspaceRevisionObservationLimits().max_paths
            )
        except Exception:
            return []
        links = {entry.path for entry in listed.entries if entry.git_mode == "120000"}
        gone = set() if listed.truncated else before.keys() - {e.path for e in listed.entries}
        return sorted(links | gone)

    def identity(self, files: Mapping[str, str]) -> str:
        """One digest of every lock and manifest the installed dependencies came from."""

        return _fingerprint(
            [
                {
                    "path": project.path,
                    "manager": project.manager,
                    "inputs": [list(item) for item in self._inputs(project, files)],
                }
                for project in self._profile.dependency_projects
            ],
            "installed_dependencies",
        )

    def _inputs(
        self, project: CodingDependencyProject, files: Mapping[str, str]
    ) -> tuple[tuple[str, str], ...]:
        installed = self._installed.get((project.path, project.manager))
        return _inputs(project, files, {} if installed is None else installed.local)

    async def _is_installed(
        self, project: CodingDependencyProject, files: Mapping[str, str], runner: Runner
    ) -> bool:
        installed = self._installed.get((project.path, project.manager))
        if project.lock_path not in files:
            if project.manager == "npm" and project.lock_path not in self._locked:
                return True  # _require_admitted_scripts found that it needs nothing.
            raise CodingToolchainError(
                "dependency_lock_removed",
                f"{_LOCK_NAMES[project.manager]} was removed, so what the checks need is unknown.",
                paths=(project.lock_path,),
            )
        return (
            installed is not None
            and installed.inputs == self._inputs(project, files)
            and installed.tree == (await self._tree(project, runner))[0]
        )

    async def _install(
        self,
        project: CodingDependencyProject,
        files: Mapping[str, str],
        workspace: Workspace,
        runner: Runner,
    ) -> None:
        key = (project.path, project.manager)
        previous = self._installed.pop(key, None)
        # uv keeps a package it built from a path; these are built again.
        local: Mapping[str, str] = {} if previous is None else previous.local
        tree = ""
        for _ in range(2):
            await self._run_tree_program("remove", project, runner)
            refreshed = set(local)
            arguments = (
                argument
                for name in sorted(refreshed)
                for argument in ("--refresh-package", name, "--reinstall-package", name)
            )
            await self._run_install(project, (*project.install_argv, *arguments), workspace, runner)
            tree, local = await self._tree(project, runner)
            if set(local) <= refreshed:
                break
        if any(path.startswith("..") for path in local.values()):
            raise CodingToolchainError(
                DEPENDENCY_INSTALL_FAILED,
                f"{project.lock_path} locks a package from a path outside the repository.",
                paths=(project.lock_path,),
            )
        self._installed[key] = _Installed(_inputs(project, files, local), tree, local)

    async def _run_install(
        self,
        project: CodingDependencyProject,
        argv: tuple[str, ...],
        workspace: Workspace,
        runner: Runner,
    ) -> None:
        label = f"Installing the locked dependencies of {project.lock_path}"
        try:
            result = await runner.exec(
                ExecCommand.process(*argv),
                env=dict(_INSTALL_ENVIRONMENT),
                timeout_s=self._timeout_s,
                output_limit_bytes=_INSTALL_OUTPUT_LIMIT_BYTES,
            )
        except Exception as error:
            raise CodingToolchainError(
                DEPENDENCY_INSTALL_FAILED,
                f"{label} could not run ({type(error).__name__}).",
                paths=(project.lock_path,),
            ) from None
        if result.exit_code != 0 or result.timed_out or result.cancelled:
            message = setup_command_failure_message(label, result, timeout_s=self._timeout_s)
            message = message.replace("\0", "").strip()
            unnamed = await self._unnamed_npm_packages(project, workspace)
            if unnamed:
                message += (
                    f"\n{project.lock_path} locks {', '.join(unnamed[:5])}"
                    f"{f' and {len(unnamed) - 5} more' if len(unnamed) > 5 else ''} from "
                    f"{_TOKEN_REGISTRY}, which serves no package without a token. Bind a token "
                    "to each in Cayu Cloud and name each in npm_packages, as "
                    f"{_TOKEN_REGISTRY}/{unnamed[0]}."
                )
            raise CodingToolchainError(
                DEPENDENCY_INSTALL_FAILED,
                message,
                paths=(project.lock_path,),
            )

    async def _unnamed_npm_packages(
        self, project: CodingDependencyProject, workspace: Workspace
    ) -> list[str]:
        """The packages the lock takes from a registry that always wants a token, which this
        sandbox wasn't given: why npm's install failed, though it only says 401."""

        if project.manager != "npm":
            return []
        try:
            whole = await read_whole_file(
                workspace, project.lock_path, max_bytes=MAX_CODING_DEPENDENCY_INPUT_BYTES
            )
            lock = {} if whole is None else json.loads(whole[0])
            # A version 1 lock nests each package's own dependencies instead.
            pending = list((lock.get("packages") or lock.get("dependencies") or {}).values())
            found: set[str] = set()
            while pending:
                item = pending.pop()
                if "packages" not in lock:
                    pending.extend((item.get("dependencies") or {}).values())
                if match := _TOKEN_REGISTRY_TARBALL.match(str(item.get("resolved"))):
                    found.add(match[1])
        except Exception:
            return []  # Only a hint: what npm said is reported all the same.
        return sorted(
            name for name in found if f"{_TOKEN_REGISTRY}/{name}" not in self._npm_packages
        )

    async def _tree(
        self, project: CodingDependencyProject, runner: Runner
    ) -> tuple[str, dict[str, str]]:
        try:
            found = json.loads(await self._run_tree_program("read", project, runner))
            return str(found["digest"]), {
                str(name): str(path) for name, path in found["local"].items()
            }
        except (AttributeError, KeyError, TypeError, ValueError):
            raise self._tree_error(project) from None

    async def _run_tree_program(
        self, mode: str, project: CodingDependencyProject, runner: Runner
    ) -> str:
        nested = [
            item.path
            for item in self._profile.dependency_projects
            if item.manager == project.manager and item.path not in (".", project.path)
        ]
        try:
            result = await runner.exec(
                ExecCommand.process(
                    # Isolated, so nothing in the workspace shadows its imports.
                    *("python3", "-I", "-c", _TREE_PROGRAM, mode, project.path),
                    ".venv" if project.manager == "uv" else "node_modules",
                    json.dumps(nested),
                ),
                timeout_s=300,
                output_limit_bytes=_INSTALL_OUTPUT_LIMIT_BYTES,
            )
        except Exception:
            raise self._tree_error(project) from None
        if result.exit_code != 0 or result.timed_out or result.cancelled:
            raise self._tree_error(project)
        return result.stdout

    @staticmethod
    def _tree_error(project: CodingDependencyProject) -> CodingToolchainError:
        return CodingToolchainError(
            DEPENDENCY_INSTALL_FAILED,
            f"What is installed for {project.lock_path} could not be read.",
            paths=(project.lock_path,),
        )

    async def _require_admitted_scripts(
        self, project: CodingDependencyProject, workspace: Workspace, files: Mapping[str, str]
    ) -> None:
        """Refuse an npm project whose admitted scripts, or .npmrc, changed.

        ``npm run lint`` runs whatever the file says, and .npmrc can name the
        shell it runs in, so a patch that rewrites either would choose what a
        required check runs. New scripts are fine, except one npm would run
        around an admitted script. A project admitted without a lock because it
        needs nothing installed must not gain a dependency without one.
        """

        admitted_files = _admitted_files(project)
        changed = {
            path
            for path in files.keys() - {item.path for item in admitted_files}
            if path.rsplit("/", 1)[-1] == ".npmrc" and project.contains(path)
        }
        for package in admitted_files:
            if files.get(package.path) == package.content_sha256:
                continue
            if not isinstance(package, CodingDependencyPackage):
                changed.add(package.path)
                continue
            try:
                read = await workspace.read_bytes(package.path, max_bytes=_MAX_PACKAGE_JSON_BYTES)
                if read.truncated:
                    raise ValueError("package.json is too large.")
                scripts = package_scripts(read.content)
                needs_lock = package_has_dependencies(read.content)
            except Exception:
                changed.add(package.path)
                continue
            admitted = {item.name: item.command_sha256 for item in package.scripts}
            hooks = {prefix + name for name in admitted for prefix in ("pre", "post")}
            if any(scripts.get(name) != digest for name, digest in admitted.items()) or (
                hooks.intersection(scripts) - set(admitted)
            ):
                changed.add(package.path)
            elif (
                needs_lock
                # A nested project has a lock of its own.
                and package.path == project.file("package.json")
                and project.lock_path not in files
            ):
                raise CodingToolchainError(
                    DEPENDENCY_INSTALL_FAILED,
                    f"{package.path} names dependencies, but there is no {project.lock_path} "
                    "to install them from.",
                    paths=(package.path,),
                )
        if changed:
            raise CodingToolchainError(
                "check_definition_changed",
                "The npm scripts or .npmrc are not the ones this run was admitted with"
                f"{_named_paths(sorted(changed))}. They define its checks, so no check runs "
                "until they are restored.",
                paths=tuple(sorted(changed)),
            )

    async def _observe(self, workspace: Workspace) -> WorkspaceRevisionObservation:
        observed = await observe_deterministic_workspace(
            workspace,
            observer="cayu-coding-dependencies",
            limits=WorkspaceRevisionObservationLimits(),
        )
        if (
            observed.status is not WorkspaceRevisionObservationStatus.SUPPORTED
            or observed.path_scope != "complete"
        ):
            raise CodingToolchainError(
                "dependency_inputs_unavailable",
                "The workspace could not be observed completely, so its locks are unknown.",
            )
        return observed


#: A path's kind, content and Git mode: an install can change the mode alone.
_PathState = tuple[str, str | None, str | None]


def _states(observation: WorkspaceRevisionObservation) -> dict[str, _PathState]:
    return {
        entry.path: (entry.kind, entry.content_sha256, entry.worktree_mode)
        for entry in observation.paths
    }


def observed_files(observation: WorkspaceRevisionObservation) -> dict[str, str]:
    """Each regular file's digest, in the form dependency inputs record theirs."""

    return {
        entry.path: "sha256:" + entry.content_sha256.removeprefix("sha256:")
        for entry in observation.paths
        if entry.kind == "file" and entry.content_sha256 is not None
    }


def holds_conflict_markers(content: bytes) -> bool:
    return {line[:8] for line in content.splitlines()} >= {b"<<<<<<< ", b">>>>>>> "}


def parse_dependency_file(path: str, content: bytes) -> dict[str, Any]:
    """A manifest or lock as its document; the ValueError it raises names the file."""

    kind = "JSON" if path.endswith(".json") else "TOML"
    try:
        document = json.loads(content) if kind == "JSON" else tomllib.loads(content.decode("utf-8"))
    except (RecursionError, ValueError):
        reason = ": it holds merge conflict markers." if holds_conflict_markers(content) else "."
        raise ValueError(f"{path} is not valid {kind}{reason}") from None
    if not isinstance(document, dict):
        raise ValueError(f"{path} is not a JSON object.")
    return document


def package_scripts(content: bytes) -> dict[str, str]:
    """The digest of each script of a package.json; raises when it isn't one."""

    package = json.loads(content)
    scripts = package.get("scripts", {}) if isinstance(package, dict) else None
    if not isinstance(scripts, dict):
        raise ValueError("package.json has no usable scripts.")
    return {
        name: "sha256:" + sha256(command.encode("utf-8")).hexdigest()
        for name, command in scripts.items()
        if isinstance(command, str)
    }


def package_has_dependencies(content: bytes) -> bool:
    """Whether a package.json needs anything installed, its workspaces' members included."""

    package = json.loads(content)
    return isinstance(package, dict) and any(
        package.get(name)
        for name in (
            *("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"),
            "workspaces",
        )
    )


def _inputs(
    project: CodingDependencyProject, files: Mapping[str, str], local: Mapping[str, str]
) -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted(
            (path, digest)
            for path, digest in files.items()
            if project.is_input(path)
            or any(
                source == "." or path == source or path.startswith(source + "/")
                for source in local.values()
            )
        )
    )


def _installer(runner: object) -> CodingDependencyInstaller:
    installer = getattr(runner, "dependency_installer", None)
    if type(installer) is not CodingDependencyInstaller:
        raise CodingToolchainError(
            DEPENDENCY_INSTALL_FAILED,
            "This sandbox can't install the repository's locked dependencies.",
        )
    return installer


async def prepare_toolchain_dependencies(
    profile: CodingToolchainProfile, workspace: Workspace, runner: Runner
) -> str | None:
    """Make a command's dependencies the ones the workspace names, before it runs.

    An image profile verifies its recorded inputs and returns ``None``. A
    ``repository_locks`` profile installs what changed and returns the identity
    of what is installed.
    """

    if profile.dependency_mode == "image":
        await verify_coding_toolchain_dependencies(profile, workspace)
        return None
    return await _installer(runner).ensure(workspace, runner)


async def confirm_toolchain_dependencies(
    profile: CodingToolchainProfile,
    workspace: Workspace,
    runner: Runner,
    *,
    prepared: str | None,
    observation: WorkspaceRevisionObservation | None,
) -> None:
    """Raise when the command that just ran changed the dependencies it ran with."""

    if profile.dependency_mode == "image":
        await verify_coding_toolchain_dependencies(profile, workspace)
    elif (
        observation is None
        or observation.status is not WorkspaceRevisionObservationStatus.SUPPORTED
        or _installer(runner).identity(observed_files(observation)) != prepared
    ):
        raise CodingToolchainError(
            "dependency_inputs_changed_by_check",
            "The check changed a lock or manifest it ran with, so its result is not kept.",
        )


def dependency_failure_status(code: str) -> str:
    """The status a check or command result carries for a dependency failure."""

    if code in DEPENDENCY_INSTALL_ERROR_CODES:
        return DEPENDENCY_INSTALL_FAILED
    return "stale_toolchain" if code == "dependency_inputs_changed" else "toolchain_unavailable"
