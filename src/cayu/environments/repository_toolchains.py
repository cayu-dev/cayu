"""A coding toolchain for any cloned repository, read from its committed files.

:func:`inspect_coding_repository` looks at a clone's ``HEAD`` commit and returns
a ``dependency_mode="repository_locks"`` profile for it: which projects have
locked dependencies, the fixed command that installs each, and the named checks
the repository can run. Nothing is configured per repository, and no command
line comes from the repository or a model: every command is one this module
writes, chosen by what the lock or ``package.json`` names.

It reads the commit rather than the working tree, so the same clone gives the
same profile after a session published its changes there. That is what lets a
settled coding-product run be recovered.

A manifest or lock that can't be parsed, such as one with merge conflict markers,
is an error unless the application names a commit to read that file from instead.
The checks then come from there, and the session starts for the agent to resolve
the file.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from cayu._host_git import host_git_read_environment
from cayu.environments._dependency_install import (
    holds_conflict_markers,
    package_has_dependencies,
    package_scripts,
    parse_dependency_file,
)
from cayu.environments.coding_toolchains import (
    _REPOSITORY_LOCKS_CAPABILITIES,
    PACKAGE_REGISTRY_HOSTS,
    REQUIRED_PROHIBITED_CAPABILITIES,
    CodingAdmissionProbe,
    CodingCommandAuthority,
    CodingDependencyInput,
    CodingDependencyPackage,
    CodingDependencyProject,
    CodingDependencyScript,
    CodingToolchainProfile,
)
from cayu.workspaces.base import matches_list_pattern, validate_list_pattern
from cayu.workspaces.local import LocalWorkspace

__all__ = ["CodingRepository", "inspect_coding_repository"]

#: Where the generic sandbox image keeps its tools.
UV_EXECUTABLE = "/usr/local/bin/uv"
NPM_EXECUTABLE = "/usr/local/bin/npm"
NODE_EXECUTABLE = "/usr/local/bin/node"
GIT_EXECUTABLE = "/usr/bin/git"

ENV_EXECUTABLE = "/usr/bin/env"
#: A Cayu application with automatic memory doesn't start without this key, which
#: each checkout generates for itself outside Git. `cayu check` lends one from the
#: release that added that; the tests, and earlier releases, need it given.
_CHECK_ONLY_CAYU_ENVIRONMENT = (
    "CAYU_MEMORY_EVIDENCE_KEY=check-only-not-a-secret-check-only-not-a-secret-check-only-0000",
)

_GIT_TIMEOUT_SECONDS = 60
_MAX_LISTING_BYTES = 64 * 1024 * 1024
_MAX_FILE_BYTES = 16 * 1024 * 1024
#: A lock deeper than this, or under one of these directories, is usually a
#: fixture or a sample, not a project of the repository.
_MAX_PROJECT_DEPTH = 2
_MAX_PROJECTS = 16
_MAX_AUTHORITIES = 120
_SAMPLE_DIRECTORIES = frozenset(
    {"docs", "example", "examples", "fixture", "fixtures", "samples", "template", "templates"}
    | {"test", "testdata", "tests", "third_party", "vendor"}
)
_NESTED_MANIFESTS = frozenset({"package.json", "pyproject.toml", "uv.toml"})
_DEVELOPMENT_NAMES = frozenset({"dev", "lint", "test", "testing", "tests"})
#: The package.json scripts offered as checks, besides ``check:*``. Scripts that
#: serve, watch, publish or rewrite files are not.
_CHECK_SCRIPTS = frozenset(
    {"build", "check", "format-check", "format:check", "lint", "prettier:check", "test"}
    | {"test:ci", "test:run", "test:unit", "type-check", "typecheck"}
)

#: Never copied into the sandbox or back: Cayu's and Git's own, and what the
#: installs write.
_ALWAYS_EXCLUDED_DIRECTORIES = (".cayu", ".git", ".runtime", ".venv", "node_modules")
#: What builds and checks leave behind, excluded unless the repository tracks it.
_GENERATED_DIRECTORIES = (
    ".cache",
    ".gradle",
    ".m2",
    ".mypy_cache",
    ".next",
    ".nox",
    ".npm",
    ".pnpm-store",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".turbo",
    "__pycache__",
    "build",
    "coverage",
    "dist",
    "htmlcov",
    "target",
    "venv",
)
_GENERATED_FILES = (".DS_Store", ".coverage", "*.egg-info", "*.pyc", "*.tsbuildinfo")
#: Files that hold a person's or a machine's credentials: never copied, tracked or not.
_CREDENTIAL_FILES = (".env", ".netrc", ".npmrc", ".pypirc")
#: Names credentials often have, excluded unless the repository tracks one: a
#: committed ``credentials.py`` or test certificate is source like any other.
_CREDENTIAL_NAMES = (
    ".env.*",
    "*.key",
    "*.p12",
    "*.pem",
    "*.pfx",
    "credentials",
    "credentials.*",
)
_NPMRC_CREDENTIAL = re.compile(
    rb"(?:^|:)(?:_auth|_authToken|_password|certfile|keyfile|key|cert)$", re.IGNORECASE
)
_URL_CREDENTIAL = re.compile(rb"://[^/\s]*@")
_ENVIRONMENT_REFERENCE = re.compile(rb"[\"']?\$\{[A-Za-z_][A-Za-z0-9_]*\??\}[\"']?\s*\Z")


@dataclass(frozen=True, slots=True)
class CodingRepository:
    """One clone, and the toolchain its committed files ask for."""

    root: Path
    head_revision: str
    toolchain_profile: CodingToolchainProfile
    excluded_directory_names: tuple[str, ...]
    excluded_path_patterns: tuple[str, ...]

    @property
    def check_names(self) -> tuple[str, ...]:
        """The checks a run on this repository can require."""

        return tuple(item.selector for item in self.toolchain_profile.named_check_authorities)

    def excludes(self, path: str) -> bool:
        """Whether ``path``, or a directory it is in, is left out of the source workspace."""

        parts = tuple(part.rstrip(" .").casefold() for part in path.split("/") if part)
        names = {name.casefold() for name in self.excluded_directory_names}
        return any(part in names for part in parts) or any(
            matches_list_pattern("/".join(parts[:end]), pattern.casefold())
            for pattern in self.excluded_path_patterns
            for end in range(1, len(parts) + 1)
        )

    def source_workspace(self, *, workspace_id: str = "coding-source-workspace") -> LocalWorkspace:
        """The clone as a session's source, without credentials and generated files."""

        return LocalWorkspace(
            self.root,
            workspace_id=workspace_id,
            excluded_directory_names=self.excluded_directory_names,
            excluded_path_patterns=self.excluded_path_patterns,
        )


def inspect_coding_repository(
    root: str | os.PathLike[str],
    *,
    fallback_revision: str | None = None,
    uv_executable: str = UV_EXECUTABLE,
    npm_executable: str = NPM_EXECUTABLE,
    node_executable: str = NODE_EXECUTABLE,
    git_executable: str = GIT_EXECUTABLE,
) -> CodingRepository:
    """Read the clone at ``root`` and build its toolchain profile.

    Projects are the directories, up to two levels down, whose commit has a
    ``uv.lock`` or a ``package.json``; samples and test fixtures are left out.
    A repository with neither still gets a profile, with only Git's own check.

    A manifest or lock that can't be parsed raises a ``ValueError`` that names it.
    ``fallback_revision``, the full ID of a commit in the clone that the
    application trusts to define checks, such as the base of a merge, is read
    instead for each such file, and for no other. The file is then in the
    profile's ``unreadable_dependency_paths``: a session starts, and no check
    passes before the file is resolved and its dependencies are installed.

    The ``*_executable`` paths are where the sandbox image keeps its tools; the
    sandbox proves each one it needs before anything is copied in.
    """

    resolved = Path(root).resolve(strict=True)
    if Path(_git(resolved, "rev-parse", "--show-toplevel").decode().strip()).resolve() != resolved:
        raise ValueError("A coding repository must be the root of a Git checkout.")
    head = _git(resolved, "rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
    tracked = tuple(
        path.decode("utf-8", "surrogateescape")
        for path in _git(resolved, "ls-tree", "-r", "-z", "--name-only", "--full-tree", head).split(
            b"\0"
        )
        if path
    )
    files = frozenset(tracked)

    def read(path: str, revision: str = head) -> bytes:
        content = _git(resolved, "cat-file", "blob", f"{revision}:{path}")
        if len(content) > _MAX_FILE_BYTES:
            raise ValueError(f"{path} is larger than {_MAX_FILE_BYTES} bytes.")
        return content

    changed = (
        frozenset()
        if fallback_revision is None
        else _changed_since(resolved, fallback_revision, head)
    )
    unreadable: set[str] = set()

    def manifest(path: str) -> tuple[bytes, dict[str, Any]]:
        """A manifest or lock and its document, from the fallback when HEAD's can't be parsed."""

        content = read(path)
        try:
            return content, parse_dependency_file(path, content)
        except ValueError as error:
            if fallback_revision is None:
                raise _UnreadableFile(
                    f"{error} To start from this commit all the same, name one with a readable "
                    "version of it as fallback_revision."
                ) from None
            if path not in changed:
                raise _UnreadableFile(
                    f"{error} The fallback revision has no other version of it."
                ) from None
            content = read(path, fallback_revision)
            try:
                document = parse_dependency_file(path, content)
            except ValueError:
                raise _UnreadableFile(f"{error} Nor is the fallback revision's.") from None
        unreadable.add(path)
        return content, document

    authorities: list[CodingCommandAuthority] = _git_authorities(git_executable)
    probes = [
        CodingAdmissionProbe(probe_id="git-version", argv=(git_executable, "--version")),
    ]
    projects: list[CodingDependencyProject] = []
    inputs: dict[str, CodingDependencyInput] = {}
    names: set[str] = {item.selector for item in authorities}
    directories, patterns = _exclusions(tracked, read)
    member_checks: list[CodingCommandAuthority] = []

    def add(found: list[CodingCommandAuthority]) -> None:
        for authority in found:
            selector = _unused(authority.selector, names)
            names.add(selector)
            authorities.append(authority.model_copy(update={"selector": selector}))

    directories_with_projects = _project_directories(files)
    for directory in directories_with_projects:
        prefix = "" if directory == "." else directory + "/"
        label = _directory_label(directory)
        if prefix + "uv.lock" in files and prefix + "pyproject.toml" in files:
            lock, locked = manifest(prefix + "uv.lock")
            pyproject, project_table = manifest(prefix + "pyproject.toml")
            projects.append(_uv_project(directory, project_table, uv_executable))
            found = _uv_authorities(directory, label, locked, project_table, uv_executable)
            contents = {"uv.lock": lock, "pyproject.toml": pyproject}
        else:
            found, contents = [], {}
        package = manifest(prefix + "package.json")[0] if prefix + "package.json" in files else None
        if package is not None and (
            # Without npm's own lock, what it needs can't be installed as committed.
            prefix + "package-lock.json" in files or not package_has_dependencies(package)
        ):
            contents["package.json"] = package
            members: tuple[str, ...] = ()
            if prefix + "package-lock.json" in files:
                contents["package-lock.json"], locked = manifest(prefix + "package-lock.json")
                members = tuple(prefix + member for member in _lock_members(locked))
            npmrc = ".npmrc" not in patterns
            project = _npm_project(
                directory, tracked, read, manifest, members, npm_executable, npmrc=npmrc
            )
            projects.append(project)
            found.extend(
                _npm_authorities(directory, label, package_scripts(package), npm_executable)
            )
            # Workspace members' scripts run on what this lock installs for them.
            for member in members:
                if (
                    f"{member}/package.json" in files
                    and member not in directories_with_projects
                    and len(PurePosixPath(member).parts) <= _MAX_PROJECT_DEPTH
                ):
                    member_checks.extend(
                        _npm_authorities(
                            member,
                            _directory_label(member),
                            package_scripts(manifest(f"{member}/package.json")[0]),
                            npm_executable,
                            member=True,
                        )
                    )
        add(found)
        for name, content in contents.items():
            path = prefix + name
            # The sandbox gets HEAD's file, so that is the one an install compares.
            admitted = read(path) if path in unreadable else content
            inputs[path] = CodingDependencyInput.from_content(path, admitted)
    # An install can read any other manifest: a workspace member's, or one of a
    # package built from its directory. One a merge broke makes it wait, wherever
    # it is; one broken in another way, such as a test's, does not.
    for path in sorted(changed & files) if projects else ():
        if PurePosixPath(path).name in _NESTED_MANIFESTS and holds_conflict_markers(read(path)):
            with contextlib.suppress(_UnreadableFile):
                manifest(path)
    # Very many projects keep every structured command, such as each lock's, and
    # the first of their checks. Workspace members' checks take what is left.
    if len(authorities) > _MAX_AUTHORITIES:
        authorities.sort(key=lambda item: item.exposure == "named_check")
        del authorities[_MAX_AUTHORITIES:]
    add(member_checks[: max(0, _MAX_AUTHORITIES - len(authorities))])
    if len(projects) > 2 * _MAX_PROJECTS or len(inputs) > 4 * _MAX_PROJECTS:
        raise ValueError(
            f"The repository has {len(projects)} projects with their own dependencies; about "
            f"{_MAX_PROJECTS} are supported."
        )
    managers = {project.manager for project in projects}
    if "uv" in managers:
        probes.append(
            CodingAdmissionProbe(probe_id="uv-version", argv=(uv_executable, "--version"))
        )
    if "npm" in managers:
        # npm is a Node program: its version proves both.
        probes.append(
            CodingAdmissionProbe(
                probe_id="npm-version", argv=(npm_executable, "--version"), timeout_seconds=30
            )
        )
        authorities.append(
            CodingCommandAuthority(
                selector=_unused("node-version", names),
                revision="1",
                description="Report the sandbox's Node version.",
                exposure="structured_command",
                executable=node_executable,
                fixed_arguments=("--version",),
                max_arguments=0,
                timeout_seconds=30,
                max_output_bytes=4096,
                dependency_sensitive=False,
            )
        )
    profile = CodingToolchainProfile(
        profile_id="cayu-repository",
        revision="1",
        command_authorities=tuple(sorted(authorities, key=lambda item: item.selector)),
        dependency_inputs=tuple(inputs[path] for path in sorted(inputs)),
        dependency_mode="repository_locks",
        registry_hosts=PACKAGE_REGISTRY_HOSTS,
        dependency_projects=tuple(sorted(projects, key=lambda item: (item.path, item.manager))),
        unreadable_dependency_paths=tuple(sorted(unreadable)),
        admission_probes=tuple(sorted(probes, key=lambda item: item.probe_id)),
        prohibited_capabilities=tuple(
            sorted(REQUIRED_PROHIBITED_CAPABILITIES - _REPOSITORY_LOCKS_CAPABILITIES)
        ),
    )
    return CodingRepository(
        root=resolved,
        head_revision=head,
        toolchain_profile=profile,
        excluded_directory_names=directories,
        excluded_path_patterns=patterns,
    )


def generated_path_ignores(
    directories: tuple[str, ...], patterns: tuple[str, ...]
) -> tuple[str, ...]:
    """Git ignore lines for the generated paths of a workspace's exclusions.

    They keep what an install or a check writes out of the sandbox's Git status
    in a repository whose own ``.gitignore`` doesn't. Credential files are not
    among them: one a session creates must show, since it isn't published.
    """

    return (
        *(f"{name}/" for name in directories if name in _GENERATED_OR_INSTALLED),
        *(pattern for pattern in patterns if pattern in _GENERATED_FILES),
    )


_GENERATED_OR_INSTALLED = frozenset((*_ALWAYS_EXCLUDED_DIRECTORIES, *_GENERATED_DIRECTORIES))


def _git(root: Path, *arguments: str) -> bytes:
    try:
        completed = subprocess.run(
            ["git", "--no-pager", "-c", "core.fsmonitor=false", *arguments],
            cwd=root,
            env=host_git_read_environment(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"git {arguments[0]} could not run ({type(error).__name__}).") from None
    if completed.returncode != 0 or len(completed.stdout) > _MAX_LISTING_BYTES:
        raise RuntimeError(
            f"git {arguments[0]} could not read the repository; it needs a checkout with at "
            "least one commit."
        )
    return completed.stdout


class _UnreadableFile(ValueError):
    """A manifest or lock that can't be parsed, with no readable version to use instead."""


def _changed_since(root: Path, revision: str, head: str) -> frozenset[str]:
    """The files of ``revision`` that ``head`` has another version of."""

    if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision) is None:
        raise ValueError("fallback_revision must be a full commit ID.")
    try:
        _git(root, "cat-file", "-e", f"{revision}^{{commit}}")
    except RuntimeError:
        raise ValueError("fallback_revision is not a commit of this clone.") from None
    listed = _git(
        root,
        *("diff-tree", "-r", "-z", "--name-only", "--no-renames", "--diff-filter=M"),
        *(revision, head),
    )
    return frozenset(
        path.decode("utf-8", "surrogateescape") for path in listed.split(b"\0") if path
    )


def _project_directories(files: frozenset[str]) -> tuple[str, ...]:
    found: set[str] = set()
    for path in files:
        parsed = PurePosixPath(path)
        parents = parsed.parts[:-1]
        if (
            parsed.name in {"uv.lock", "package.json"}
            and len(parents) <= _MAX_PROJECT_DEPTH
            and not any(
                part.casefold() in _SAMPLE_DIRECTORIES or part in _GENERATED_OR_INSTALLED
                for part in parents
            )
            # A package.json below a locked one is a member of its workspace.
            and (
                parsed.name == "uv.lock"
                or str(parsed.with_name("package-lock.json")) in files
                or not any(
                    str(PurePosixPath(*parents[:depth], "package-lock.json")) in files
                    for depth in range(len(parents))
                )
            )
        ):
            found.add(str(PurePosixPath(*parents)))
    return tuple(sorted(found))


def _table(document: Mapping[str, Any], *names: str) -> Mapping[str, Any]:
    for name in names:
        value = document.get(name)
        document = value if isinstance(value, dict) else {}
    return document


def _uv_project(
    directory: str, parsed: Mapping[str, Any], executable: str
) -> CodingDependencyProject:
    return CodingDependencyProject(
        path=directory,
        manager="uv",
        executable=executable,
        extras=tuple(
            sorted(
                _DEVELOPMENT_NAMES.intersection(_table(parsed, "project", "optional-dependencies"))
            )
        ),
        groups=tuple(sorted(_DEVELOPMENT_NAMES.intersection(_table(parsed, "dependency-groups")))),
        all_packages=bool(_table(parsed, "tool", "uv", "workspace")),
    )


def _uv_authorities(
    directory: str,
    label: str,
    lock: Mapping[str, Any],
    pyproject: Mapping[str, Any],
    executable: str,
) -> list[CodingCommandAuthority]:
    packages = lock.get("package")
    locked = {
        item.get("name")
        for item in (packages if isinstance(packages, list) else [])
        if isinstance(item, Mapping)
    }
    where = "the repository" if directory == "." else directory
    # Never syncs: what is installed is decided before the command, from the lock. The
    # tools are named in the environment, so an image's own never stands in for one.
    run = ("--directory", directory, "run", "--no-sync")
    cayu_application = "cayu" in locked and bool(_table(pyproject, "tool", "cayu"))
    command = executable
    if cayu_application:
        command, run = ENV_EXECUTABLE, (*_CHECK_ONLY_CAYU_ENVIRONMENT, executable, *run)
    found: list[CodingCommandAuthority] = []

    def check(name: str, description: str, *arguments: str, timeout: int = 600) -> None:
        found.append(
            _check(label + name, description, command, (*run, *arguments), timeout=timeout)
        )

    if "pytest" in locked:
        pytest = (".venv/bin/pytest", "-q", "-p", "no:cacheprovider")
        check("pytest", f"Run the Python tests of {where}.", *pytest, timeout=1800)
        found.append(
            CodingCommandAuthority(
                selector=label + "focused-pytest",
                revision="1",
                description=f"Run chosen Python test files or tests, relative to {where}.",
                exposure="structured_command",
                executable=command,
                fixed_arguments=(*run, *pytest),
                allow_positional_arguments=True,
                positional_arguments_are_paths=True,
                allow_pytest_node_ids=True,
                min_arguments=1,
                max_arguments=8,
                timeout_seconds=600,
                max_output_bytes=100_000,
                allowed_exit_codes=(0, 1, 2, 3, 4, 5),
            )
        )
    if "ruff" in locked:
        check(
            "ruff-check",
            f"Lint the Python code of {where} with ruff.",
            ".venv/bin/ruff",
            "check",
            ".",
        )
        check(
            "ruff-format",
            f"Check that ruff would not reformat the Python code of {where}.",
            *(".venv/bin/ruff", "format", "--check", "."),
        )
    if cayu_application:
        cayu = (".venv/bin/cayu", "check")
        check(
            "cayu-check",
            f"Check the Cayu application of {where} and fail on warnings.",
            *(*cayu, "--fail-on", "warning", "--json"),
        )
        check(
            "cayu-check-deploy",
            f"Check that the Cayu application of {where} can be deployed.",
            *(*cayu, "--deploy", "--json"),
        )
    found.append(
        _lock_command(
            label + "uv-lock",
            f"Update uv.lock of {where} after its pyproject.toml changed.",
            executable,
            ("--directory", directory, "lock", "--no-progress"),
            changes=("uv.lock" if directory == "." else f"{directory}/uv.lock",),
        )
    )
    return found


def _npm_project(
    directory: str,
    tracked: tuple[str, ...],
    read: Any,
    manifest: Any,
    members: tuple[str, ...],
    executable: str,
    *,
    npmrc: bool,
) -> CodingDependencyProject:
    """The project with every file that decides what its scripts run, members' included."""

    prefix = "" if directory == "." else directory + "/"
    packages: list[CodingDependencyPackage] = []
    npmrcs: list[CodingDependencyInput] = []
    for path in sorted(tracked):
        parsed = PurePosixPath(path)
        if not path.startswith(prefix) or any(
            part in _ALWAYS_EXCLUDED_DIRECTORIES for part in parsed.parts
        ):
            continue
        if parsed.name == ".npmrc" and npmrc:
            npmrcs.append(CodingDependencyInput.from_content(path, read(path)))
        elif parsed.name == "package.json":
            required = path == prefix + "package.json" or str(parsed.parent) in members
            content = manifest(path)[0] if required else read(path)
            if not required and holds_conflict_markers(content):
                # An admitted script can run its scripts, so they are admitted too.
                with contextlib.suppress(_UnreadableFile):
                    content = manifest(path)[0]
            try:
                scripts = package_scripts(content)
            except ValueError:
                if required:
                    raise ValueError(f"{path} has no usable scripts.") from None
                continue  # A fixture; npm can't run it either.
            packages.append(
                CodingDependencyPackage(
                    path=path,
                    content_sha256=CodingDependencyInput.from_content(path, content).content_sha256,
                    scripts=tuple(
                        CodingDependencyScript(name=name, command_sha256=digest)
                        for name, digest in sorted(scripts.items())
                    ),
                )
            )
    return CodingDependencyProject(
        path=directory,
        manager="npm",
        executable=executable,
        packages=tuple(packages),
        npmrcs=tuple(npmrcs),
    )


def _lock_members(lock: Mapping[str, Any]) -> tuple[str, ...]:
    """The directories of the local packages a package-lock.json installs for."""

    packages = lock.get("packages")
    return tuple(
        path
        for path in sorted(packages if isinstance(packages, dict) else ())
        if path and "node_modules" not in path.split("/") and not path.startswith("..")
    )


def _npm_authorities(
    directory: str, label: str, scripts: Mapping[str, str], executable: str, *, member: bool = False
) -> list[CodingCommandAuthority]:
    where = "the repository" if directory == "." else directory
    found = [
        _check(
            f"{label}npm-{script.replace(':', '.')}",
            f"Run the package.json script {script!r} of {where}.",
            executable,
            # Offline, so a script's npx runs what the lock installed or nothing.
            ("--prefix", directory, "run", script, "--offline"),
            timeout=1800 if script.startswith("test") else 900,
        )
        for script in sorted(scripts)
        if (script in _CHECK_SCRIPTS or script.startswith("check:"))
        and re.fullmatch(r"[a-z0-9][a-z0-9:._-]{0,63}", script) is not None
    ]
    if member:
        return found
    found.append(
        _lock_command(
            f"{label}npm-lock",
            f"Update package-lock.json of {where} after its package.json changed.",
            executable,
            (
                *("--prefix", directory, "install", "--package-lock-only"),
                *("--ignore-scripts", "--no-audit", "--no-fund"),
            ),
            changes=tuple(
                sorted(
                    name if directory == "." else f"{directory}/{name}"
                    for name in ("package-lock.json", "package.json")
                )
            ),
        )
    )
    return found


def _git_authorities(executable: str) -> list[CodingCommandAuthority]:
    return [
        _check(
            "git-diff-check",
            "Check the changed tracked files for conflict markers and whitespace errors.",
            executable,
            ("--no-pager", "diff", "--check"),
            timeout=60,
        ),
        CodingCommandAuthority(
            selector="git-diff-stat",
            revision="1",
            description="List the changed tracked files with their line counts.",
            exposure="structured_command",
            executable=executable,
            fixed_arguments=("--no-pager", "diff", "--stat"),
            max_arguments=0,
            timeout_seconds=60,
            max_output_bytes=50_000,
            dependency_sensitive=False,
        ),
    ]


def _check(
    selector: str, description: str, executable: str, arguments: tuple[str, ...], *, timeout: int
) -> CodingCommandAuthority:
    return CodingCommandAuthority(
        selector=selector,
        revision="1",
        description=description,
        exposure="named_check",
        executable=executable,
        fixed_arguments=arguments,
        max_arguments=0,
        timeout_seconds=timeout,
        max_output_bytes=100_000,
    )


def _lock_command(
    selector: str,
    description: str,
    executable: str,
    arguments: tuple[str, ...],
    *,
    changes: tuple[str, ...],
) -> CodingCommandAuthority:
    return CodingCommandAuthority(
        selector=selector,
        revision="1",
        description=description + " The next check installs what it locks.",
        exposure="structured_command",
        executable=executable,
        fixed_arguments=arguments,
        max_arguments=0,
        timeout_seconds=600,
        max_output_bytes=50_000,
        allowed_exit_codes=(0, 1, 2),
        effect="workspace_mutating",
        mutation_path_prefixes=changes,
        # It runs before the lock it writes can be installed.
        dependency_sensitive=False,
    )


def _directory_label(directory: str) -> str:
    if directory == ".":
        return ""
    label = re.sub(r"[^a-z0-9._-]+", "-", directory.casefold()).strip("-._")[:48]
    return f"{label or 'project'}-"


def _unused(selector: str, taken: set[str]) -> str:
    candidate, number = selector, 2
    while candidate in taken:
        candidate, number = f"{selector}-{number}", number + 1
    return candidate


def _exclusions(tracked: tuple[str, ...], read: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """What the source leaves out: nothing the repository tracks, but credentials."""

    parts = {part.rstrip(" .").casefold() for path in tracked for part in PurePosixPath(path).parts}
    directories = (
        *_ALWAYS_EXCLUDED_DIRECTORIES,
        *(name for name in _GENERATED_DIRECTORIES if name.casefold() not in parts),
    )
    untracked = tuple(
        pattern
        for pattern in (*_GENERATED_FILES, *_CREDENTIAL_NAMES)
        if not any(matches_list_pattern(part, pattern.casefold()) for part in parts)
    )
    credentials = _CREDENTIAL_FILES
    npmrcs = [path for path in tracked if PurePosixPath(path).name.casefold() == ".npmrc"]
    if npmrcs and not any(_holds_npm_credential(read(path)) for path in npmrcs):
        # It says how `npm ci` resolves and names registries; a ${VARIABLE} in it is no secret.
        credentials = tuple(pattern for pattern in credentials if pattern != ".npmrc")
    patterns: dict[str, str] = {}
    for variant in (
        *(form for item in (*untracked, *credentials) for form in (item, f"**/{item}")),
        *_gitignore_patterns(tracked, read),
    ):
        patterns.setdefault(variant.casefold(), variant)
    return tuple(sorted(directories)), tuple(patterns.values())


def _gitignore_patterns(tracked: tuple[str, ...], read: Any) -> tuple[str, ...]:
    """The committed .gitignore files as workspace patterns, where one says the same.

    A check may write what the repository ignores, such as a local database. Git
    would leave that out of the patch, so the workspace does too. A rule that
    covers a tracked path, has a later ``!`` exception, or has no equal here, is
    left out; a path only it ignores then blocks publication instead of
    disappearing.
    """

    paths = {
        "/".join(parts[:end]).casefold()
        for parts in (path.split("/") for path in tracked)
        for end in range(1, len(parts) + 1)
    }
    # Shallower files first: a rule in a deeper one overrides theirs.
    rules: list[tuple[str, tuple[str, ...]]] = []
    exceptions: list[tuple[int, str, tuple[str, ...]]] = []
    for source in sorted(tracked, key=lambda path: (path.count("/"), path)):
        parsed = PurePosixPath(source)
        if parsed.name != ".gitignore" or len(parsed.parts) > _MAX_PROJECT_DEPTH + 1:
            continue
        base = "" if len(parsed.parts) == 1 else f"{parsed.parent}/"
        for line in read(source).decode("utf-8", "replace").splitlines():
            rule = line.strip()
            if rule.startswith("!"):
                # An escaped character counts as any: at worst a rule too many is left out.
                forms = _rule_forms(base, re.sub(r"\\.", "?", rule[1:]).casefold())
                exceptions.append((len(rules), base, forms))
                continue
            if not rule or rule[0] == "#" or "\\" in rule or "\ufffd" in rule:
                continue
            forms = _rule_forms(base, rule)
            try:
                forms = tuple(validate_list_pattern(form) for form in forms)
                for form in forms:
                    matches_list_pattern("", form.casefold())
            except (ValueError, re.error):
                continue  # Git accepts more than a workspace pattern does.
            if not any(
                matches_list_pattern(path, form.casefold()) for form in forms for path in paths
            ):
                rules.append((base, forms))
    return tuple(
        form
        for index, (base, forms) in enumerate(rules)
        if not any(
            after > index and below.startswith(base) and _globs_overlap(form.casefold(), exception)
            for after, below, excepted in exceptions
            for form in forms
            for exception in excepted
        )
        for form in forms
    )


def _rule_forms(base: str, rule: str) -> tuple[str, ...]:
    """A .gitignore rule as workspace patterns from the repository's root."""

    rule = rule.rstrip("/")
    anchored = "/" in rule
    rule = rule.removeprefix("/")
    return (base + rule,) if anchored else (base + rule, f"{base}**/{rule}")


def _globs_overlap(left: str, right: str) -> bool:
    """Whether some path can match both patterns; a character class counts as any character."""

    def names_overlap(a: str, b: str) -> bool:
        token = re.compile(r"\*+|\[[^\]]*\]|.", re.DOTALL)
        return _sequences_overlap(
            token.findall(a),
            token.findall(b),
            any_number=lambda item: item[0] == "*",
            same=lambda x, y: x == y or x[0] in "?[" or y[0] in "?[",
        )

    return _sequences_overlap(
        left.split("/"),
        right.split("/"),
        any_number=lambda item: item == "**",
        same=names_overlap,
    )


def _sequences_overlap(
    a: Sequence[str],
    b: Sequence[str],
    *,
    any_number: Callable[[str], bool],
    same: Callable[[str, str], bool],
) -> bool:
    """Whether one sequence can match both; an ``any_number`` item matches any run of items."""

    # reach[j]: whether a[i:] and b[j:] can match one sequence, from the end back.
    reach = [False] * len(b) + [True]
    for j in range(len(b) - 1, -1, -1):
        reach[j] = any_number(b[j]) and reach[j + 1]
    for item in reversed(a):
        below, reach = reach, [False] * (len(b) + 1)
        reach[-1] = any_number(item) and below[-1]
        for j in range(len(b) - 1, -1, -1):
            if any_number(item) or any_number(b[j]):
                reach[j] = below[j] or reach[j + 1]
            else:
                reach[j] = same(item, b[j]) and below[j + 1]
    return reach[0]


def _holds_npm_credential(content: bytes) -> bool:
    for line in content.splitlines():
        rule = line.strip()
        if not rule or rule[:1] in b"#;":
            continue
        if _URL_CREDENTIAL.search(rule):
            return True
        name, _, value = rule.partition(b"=")
        if (
            _NPMRC_CREDENTIAL.search(name.strip().strip(b"\"'").removesuffix(b"[]"))
            and _ENVIRONMENT_REFERENCE.match(value.strip()) is None
        ):
            return True
    return False
